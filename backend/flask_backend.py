import json
import logging
import os
import tempfile
import threading
import time
import uuid
from collections import OrderedDict, deque
from functools import wraps
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from flask import Flask, Response, g, jsonify, request, send_file
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from auth import (
    LoginAttemptTracker,
    SecurityAuditLog,
    TokenError,
    TokenManager,
    UserExistsError,
    UserStore,
)
from train import Encoder, get_device


logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("geosat.backend")

app = Flask(__name__)

PROJECT_DIR = Path(__file__).resolve().parent
BASE_DIR = PROJECT_DIR / "data"
SAR_DIR = BASE_DIR / "SAR"
OPTICAL_DIR = BASE_DIR / "Optical"
PAIRED_DIR = BASE_DIR / "Paired_SAR_Optical_images"

SAVE_DIR = PROJECT_DIR / "saved_model"
SAR_MODEL = SAVE_DIR / "sar_encoder.pth"
OPTICAL_MODEL = SAVE_DIR / "optical_encoder.pth"
EMBEDDING_CACHE_PATH = SAVE_DIR / "optical_embeddings.pt"
EMBEDDING_FILES_LIST = SAVE_DIR / "optical_files.txt"
CACHE_METADATA_PATH = SAVE_DIR / "optical_cache.json"
SAR_EMBEDDING_CACHE_PATH = SAVE_DIR / "sar_embeddings.pt"
SAR_EMBEDDING_FILES_LIST = SAVE_DIR / "sar_files.txt"
SAR_CACHE_METADATA_PATH = SAVE_DIR / "sar_cache.json"
EVALUATION_REPORT_PATH = SAVE_DIR / "evaluation_report.json"

EMBEDDING_DIM = 256
DEFAULT_TOP_K = 6
MAX_TOP_K = 100
MAX_BATCH_QUERIES = 50
DEFAULT_LIMIT = 2000
VALID_DIRECTIONS = frozenset({"sar_to_optical", "optical_to_sar"})
VALID_IMAGE_EXTENSIONS = frozenset({
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff",
})

MAX_UPLOAD_MB = max(1, int(os.environ.get("GEOSAT_MAX_UPLOAD_MB", 25)))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
CORS_ALLOW_ORIGINS_RAW = os.environ.get("GEOSAT_CORS_ORIGINS", "*").strip()
ALLOWED_CORS_ORIGINS = {
    origin.strip()
    for origin in CORS_ALLOW_ORIGINS_RAW.split(",")
    if origin.strip()
}

app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

DEVICE = get_device()
BATCH_SIZE = 64 if DEVICE.type == "cuda" else 32

_MODEL_LOCK = threading.Lock()
_CACHE_LOCK = threading.Lock()
_METRICS_LOCK = threading.Lock()

SAR_ENCODER: Encoder | None = None
OPTICAL_ENCODER: Encoder | None = None
_OPTICAL_CACHE: dict[str, Any] = {
    "optical_dir": None,
    "files": None,
    "embeddings": None,
    "model_signature": None,
}
_SAR_CACHE: dict[str, Any] = {
    "sar_dir": None,
    "files": None,
    "embeddings": None,
    "model_signature": None,
}
_INDEX_CACHES: dict[str, dict[str, Any]] = {
    "optical": _OPTICAL_CACHE,
    "sar": _SAR_CACHE,
}

QUERY_METRICS: dict[str, Any] = {
    "total_queries": 0,
    "successful_queries": 0,
    "failed_queries": 0,
    "rate_limited_queries": 0,
    "batch_queries": 0,
    "batch_items_processed": 0,
    "recent_latency_ms": deque(maxlen=50),
}
SERVER_STARTED_AT = time.monotonic()


QUERY_CACHE_SIZE = max(0, int(os.environ.get("GEOSAT_QUERY_CACHE_SIZE", 128)))


class LRUQueryCache:
    """Thread-safe LRU cache for retrieval query responses."""

    def __init__(self, max_entries: int = 128):
        self.max_entries = max(0, int(max_entries))
        self._store: OrderedDict[tuple[Any, ...], tuple[str, list[dict[str, Any]]]] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._lock = threading.Lock()

    def get(self, key: tuple[Any, ...]) -> tuple[str, list[dict[str, Any]]] | None:
        if self.max_entries == 0:
            return None
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return None
            self._store.move_to_end(key)
            self._hits += 1
            query_name, results = entry
            return query_name, [dict(item) for item in results]

    def put(self, key: tuple[Any, ...], value: tuple[str, list[dict[str, Any]]]) -> None:
        if self.max_entries == 0:
            return
        query_name, results = value
        cloned = (query_name, [dict(item) for item in results])
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = cloned
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            hit_rate = round((self._hits / total) * 100.0, 2) if total > 0 else 0.0
            return {
                "size": len(self._store),
                "max_entries": self.max_entries,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate_percent": hit_rate,
            }


QUERY_CACHE = LRUQueryCache(max_entries=QUERY_CACHE_SIZE)


class SlidingWindowRateLimiter:
    """Thread-safe sliding-window in-memory rate limiter per client IP."""

    def __init__(self, requests_per_minute: int = 60, window_seconds: float = 60.0):
        self.requests_per_minute = requests_per_minute
        self.window_seconds = window_seconds
        self._clients: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def get_client_ip() -> str:
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            client_ip = forwarded.split(",")[0].strip()
            if client_ip:
                return client_ip
        return request.remote_addr or "127.0.0.1"

    def is_allowed(self, client_ip: str | None = None) -> tuple[bool, int]:
        if self.requests_per_minute <= 0:
            return True, 0

        ip = client_ip or self.get_client_ip()
        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            q = self._clients.setdefault(ip, deque())
            while q and q[0] <= cutoff:
                q.popleft()

            if len(q) >= self.requests_per_minute:
                oldest = q[0]
                retry_after = max(1, int(oldest + self.window_seconds - now + 0.5))
                return False, retry_after

            q.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._clients.clear()


RATE_LIMIT_PER_MINUTE = max(0, int(os.environ.get("GEOSAT_RATE_LIMIT_PER_MINUTE", 60)))
RATE_LIMITER = SlidingWindowRateLimiter(requests_per_minute=RATE_LIMIT_PER_MINUTE)

AUTH_DB_PATH = Path(os.environ.get("GEOSAT_AUTH_DB", str(BASE_DIR / "geosat_auth.db")))
AUTH_TOKEN_TTL = max(60, int(os.environ.get("GEOSAT_AUTH_TTL_SECONDS", 3600)))
AUTH_REFRESH_TTL = max(300, int(os.environ.get("GEOSAT_REFRESH_TTL_SECONDS", 86400 * 7)))
USER_STORE = UserStore(AUTH_DB_PATH)
TOKEN_MANAGER = TokenManager(
    ttl_seconds=AUTH_TOKEN_TTL,
    refresh_ttl_seconds=AUTH_REFRESH_TTL,
    revocation_store=USER_STORE,
)
LOGIN_TRACKER = LoginAttemptTracker(max_attempts=5, window_seconds=300.0, lockout_seconds=300.0)
SECURITY_AUDIT = SecurityAuditLog()


def _extract_bearer_token() -> str | None:
    auth_header = request.headers.get("Authorization", "")
    if not auth_header:
        return None
    parts = auth_header.split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise TokenError("Authorization header must use Bearer scheme.")
    return parts[1].strip()


def _authenticate_request() -> dict[str, Any]:
    token = _extract_bearer_token()
    if token:
        claims = TOKEN_MANAGER.verify_token(token, expected_use="access")
        user = USER_STORE.get_user(claims.get("sub", ""))
        if user is None:
            raise TokenError("Account is inactive or no longer exists.")
        if int(claims.get("ver", 1)) != int(user.get("token_version", 1)):
            raise TokenError("Token version has been invalidated.")
        claims.setdefault("auth_method", "bearer")
        return claims

    api_key = request.headers.get("X-API-Key", "").strip()
    if api_key:
        return USER_STORE.verify_api_key(api_key)

    raise TokenError("Authentication required.")


def require_auth(roles: tuple[str, ...] | None = None):
    """Decorator enforcing bearer-token authentication and optional role-based access control."""

    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            client_ip = SlidingWindowRateLimiter.get_client_ip()
            req_id = getattr(request, "request_id", None)
            try:
                claims = _authenticate_request()
            except TokenError as exc:
                SECURITY_AUDIT.record(
                    "AUTH_DENIED",
                    client_ip=client_ip,
                    request_id=req_id,
                    detail=f"path={request.path};reason={exc}",
                )
                resp = problem_response(401, "Unauthorized", str(exc))
                resp.headers["WWW-Authenticate"] = 'Bearer realm="GeoSat"'
                return resp

            if roles is not None and claims.get("role") not in roles:
                SECURITY_AUDIT.record(
                    "AUTH_FORBIDDEN",
                    username=claims.get("sub"),
                    client_ip=client_ip,
                    request_id=req_id,
                    detail=f"path={request.path};role={claims.get('role')}",
                )
                return problem_response(403, "Forbidden", "Insufficient permissions for this resource.")

            g.current_user = claims
            return fn(*args, **kwargs)

        return wrapper

    return decorator


TRANSFORM_SAR = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])

TRANSFORM_OPTICAL = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])


@app.route("/")
def home():
    return jsonify({
        "status": "running",
        "message": "GeoSat Backend API is Live",
        "health": "/api/health",
        "status_api": "/api/status",
    })


@app.before_request
def set_request_context() -> None:
    request_id = request.headers.get("X-Request-ID")
    if not request_id or len(request_id) > 128:
        request_id = str(uuid.uuid4())
    setattr(request, "request_id", request_id)
    setattr(request, "started_at", time.perf_counter())


def problem_response(
    status: int,
    title: str,
    detail: str,
    type_uri: str = "about:blank",
    **extra: Any,
):
    """RFC 9457 Problem Details response builder with backward-compatible 'error' key."""
    payload = {
        "type": type_uri,
        "title": title,
        "status": status,
        "detail": detail,
        "instance": request.path,
        "request_id": getattr(request, "request_id", None),
        "error": detail,
        **extra,
    }
    resp = jsonify(payload)
    resp.status_code = status
    resp.headers["Content-Type"] = "application/problem+json"
    return resp


@app.after_request
def apply_security_and_cors_headers(response):
    req_id = getattr(request, "request_id", None)
    if req_id:
        response.headers["X-Request-ID"] = req_id

    # Strict Security Headers
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "img-src 'self' data: blob:; "
        "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
        "font-src 'self' https://cdn.jsdelivr.net; "
        "script-src 'self' 'unsafe-inline'; "
        "connect-src 'self' http://127.0.0.1:* http://localhost:*;"
    )
    response.headers["Permissions-Policy"] = (
        "accelerometer=(), camera=(), geolocation=(), gyroscope=(), "
        "magnetometer=(), microphone=(), payment=(), usb=()"
    )
    response.headers["X-Permitted-Cross-Domain-Policies"] = "none"
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"

    if request.path.startswith("/api/auth/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, private"
        response.headers["Pragma"] = "no-cache"

    # CORS Origin Validation
    origin = request.headers.get("Origin")
    if "*" in ALLOWED_CORS_ORIGINS or CORS_ALLOW_ORIGINS_RAW == "*":
        response.headers["Access-Control-Allow-Origin"] = "*"
    elif origin and origin in ALLOWED_CORS_ORIGINS:
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Vary"] = "Origin"
    elif not origin:
        response.headers["Access-Control-Allow-Origin"] = "*"

    response.headers["Access-Control-Allow-Headers"] = (
        "Content-Type, X-Request-ID, Authorization, X-API-Key"
    )
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, PATCH, DELETE, OPTIONS"

    started_at = getattr(request, "started_at", None)
    if started_at is not None and request.path.startswith("/api/"):
        elapsed_ms = round((time.perf_counter() - started_at) * 1000, 2)
        logger.info(
            "api_request method=%s path=%s status=%s latency_ms=%.2f request_id=%s",
            request.method,
            request.path,
            response.status_code,
            elapsed_ms,
            req_id or "-",
        )

    return response


@app.errorhandler(404)
def handle_not_found(_exc):
    return problem_response(404, "Not Found", "Endpoint not found.")


@app.errorhandler(405)
def handle_method_not_allowed(_exc):
    return problem_response(405, "Method Not Allowed", "Method not allowed.")


@app.errorhandler(413)
def handle_payload_too_large(_exc):
    return problem_response(
        413,
        "Payload Too Large",
        f"Uploaded file exceeds maximum allowed size of {MAX_UPLOAD_MB} MB.",
    )


def _record_query_result(
    success: bool,
    latency_ms: float | None = None,
    rate_limited: bool = False,
    batch_count: int = 1,
) -> None:
    with _METRICS_LOCK:
        QUERY_METRICS["total_queries"] += 1
        if rate_limited:
            QUERY_METRICS["rate_limited_queries"] += 1
            QUERY_METRICS["failed_queries"] += 1
        elif success:
            QUERY_METRICS["successful_queries"] += 1
            if batch_count > 1:
                QUERY_METRICS["batch_queries"] += 1
                QUERY_METRICS["batch_items_processed"] += batch_count
            if latency_ms is not None:
                QUERY_METRICS["recent_latency_ms"].append(latency_ms)
        else:
            QUERY_METRICS["failed_queries"] += 1


def _percentile(sorted_values: list[float], pct: float) -> float | None:
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return round(sorted_values[0], 2)
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    frac = rank - low
    val = sorted_values[low] + frac * (sorted_values[high] - sorted_values[low])
    return round(val, 2)


def metrics_snapshot() -> dict[str, Any]:
    with _METRICS_LOCK:
        latencies = list(QUERY_METRICS["recent_latency_ms"])
        total = QUERY_METRICS["total_queries"]
        successful = QUERY_METRICS["successful_queries"]
        failed = QUERY_METRICS["failed_queries"]
        rate_limited = QUERY_METRICS["rate_limited_queries"]
        batch_queries = QUERY_METRICS["batch_queries"]
        batch_items = QUERY_METRICS["batch_items_processed"]

    sorted_latencies = sorted(latencies)
    return {
        "total_queries": total,
        "successful_queries": successful,
        "failed_queries": failed,
        "rate_limited_queries": rate_limited,
        "batch_queries": batch_queries,
        "batch_items_processed": batch_items,
        "average_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
        "last_latency_ms": latencies[-1] if latencies else None,
        "p50_latency_ms": _percentile(sorted_latencies, 50.0),
        "p95_latency_ms": _percentile(sorted_latencies, 95.0),
        "p99_latency_ms": _percentile(sorted_latencies, 99.0),
        "uptime_seconds": round(time.monotonic() - SERVER_STARTED_AT, 2),
        "query_cache": QUERY_CACHE.stats(),
    }


def _file_signature(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
        return stat.st_mtime_ns, stat.st_size
    except OSError:
        return None


def _parse_int(value: Any, name: str, min_value: int | None = None, max_value: int | None = None) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer.")
    if isinstance(value, str):
        value = value.strip()
        if not value:
            raise ValueError(f"{name} must be an integer.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer.") from exc

    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"{name} must be an integer.")
    if min_value is not None and parsed < min_value:
        if max_value is not None:
            raise ValueError(f"{name} must be between {min_value} and {max_value}.")
        raise ValueError(f"{name} must be at least {min_value}.")
    if max_value is not None and parsed > max_value:
        if min_value is not None:
            raise ValueError(f"{name} must be between {min_value} and {max_value}.")
        raise ValueError(f"{name} must be at most {max_value}.")
    return parsed


def _parse_float(
    value: Any,
    name: str,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a float.")
    if isinstance(value, str):
        value = value.strip()
        if not value:
            raise ValueError(f"{name} must be a float.")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a float.") from exc

    if min_value is not None and parsed < min_value:
        if max_value is not None:
            raise ValueError(f"{name} must be between {min_value} and {max_value}.")
        raise ValueError(f"{name} must be at least {min_value}.")
    if max_value is not None and parsed > max_value:
        if min_value is not None:
            raise ValueError(f"{name} must be between {min_value} and {max_value}.")
        raise ValueError(f"{name} must be at most {max_value}.")
    return parsed


def _parse_limit(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in {"none", "all"}:
            return None
        if not cleaned:
            raise ValueError("limit must be at least 1, 'none', or 'all'.")
    return _parse_int(value, "limit", min_value=1)


def _parse_bool(value: Any, name: str = "refresh_cache") -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in {"true", "1", "yes"}:
            return True
        if cleaned in {"false", "0", "no"}:
            return False
    raise ValueError(f"{name} must be a boolean ('true' or 'false').")


def _parse_direction(value: Any) -> str:
    if value is None:
        return "sar_to_optical"
    if not isinstance(value, str):
        raise ValueError("direction must be 'sar_to_optical' or 'optical_to_sar'.")
    cleaned = value.strip().lower()
    if cleaned not in VALID_DIRECTIONS:
        raise ValueError("direction must be 'sar_to_optical' or 'optical_to_sar'.")
    return cleaned


def get_data_dirs() -> tuple[Path | None, Path | None]:
    if SAR_DIR.is_dir() and OPTICAL_DIR.is_dir():
        return SAR_DIR, OPTICAL_DIR
    if PAIRED_DIR.is_dir():
        return PAIRED_DIR, PAIRED_DIR
    return None, None


def list_images(directory: Path | None) -> list[str]:
    if directory is None or not directory.is_dir():
        return []

    return sorted(
        p.name
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTENSIONS
    )


# Security: Defend against PIL decompression bombs (max 25 Megapixels, approx 5000x5000)
Image.MAX_IMAGE_PIXELS = 25_000_000

# Magic bytes signatures for supported image types
MAGIC_BYTES_SIGNATURES: tuple[bytes, ...] = (
    b"\x89PNG\r\n\x1a\n",             # PNG
    b"\xff\xd8\xff",                   # JPEG
    b"BM",                             # BMP
    b"II*\x00",                        # TIFF (little endian)
    b"MM\x00*",                        # TIFF (big endian)
    b"RIFF",                           # WebP header prefix
)


def validate_image_magic_bytes(header: bytes) -> bool:
    """Validate raw binary stream header against known legitimate image signatures."""
    if not header or len(header) < 2:
        return False
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return True
    if header.startswith(b"\xff\xd8\xff"):
        return True
    if header.startswith(b"BM"):
        return True
    if header.startswith(b"II*\x00") or header.startswith(b"MM\x00*"):
        return True
    if header.startswith(b"RIFF") and len(header) >= 12 and header[8:12] == b"WEBP":
        return True
    return False


def resolve_safe_image_path(directory: Path | None, filename: str | None) -> Path | None:
    if directory is None or not filename or not isinstance(filename, str):
        return None
    # Defense against null bytes and control characters
    if "\x00" in filename or "\r" in filename or "\n" in filename:
        return None
    if Path(filename).name != filename:
        return None

    resolved_dir = directory.resolve()
    image_path = (resolved_dir / filename).resolve()

    try:
        # Commonpath verification prevents directory traversal via symlinks or Windows junctions
        if os.path.commonpath([str(image_path), str(resolved_dir)]) != str(resolved_dir):
            return None
    except ValueError:
        # Raised on Windows when paths are on different drive letters
        return None

    if (
        image_path.parent != resolved_dir
        or not image_path.is_file()
        or image_path.suffix.lower() not in VALID_IMAGE_EXTENSIONS
    ):
        return None
    return image_path


def load_checkpoint(path: Path, map_location: Any = None):
    target_device = DEVICE if map_location is None else map_location
    try:
        return torch.load(path, map_location=target_device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=target_device)


def load_models() -> tuple[Encoder, Encoder]:
    global SAR_ENCODER, OPTICAL_ENCODER

    if SAR_ENCODER is not None and OPTICAL_ENCODER is not None:
        return SAR_ENCODER, OPTICAL_ENCODER

    with _MODEL_LOCK:
        if SAR_ENCODER is not None and OPTICAL_ENCODER is not None:
            return SAR_ENCODER, OPTICAL_ENCODER

        if not SAR_MODEL.exists():
            raise FileNotFoundError(f"SAR model not found: {SAR_MODEL}")
        if not OPTICAL_MODEL.exists():
            raise FileNotFoundError(f"Optical model not found: {OPTICAL_MODEL}")

        started_at = time.perf_counter()
        sar_encoder = Encoder(embedding_dim=EMBEDDING_DIM).to(DEVICE)
        optical_encoder = Encoder(embedding_dim=EMBEDDING_DIM).to(DEVICE)

        sar_encoder.load_state_dict(load_checkpoint(SAR_MODEL))
        optical_encoder.load_state_dict(load_checkpoint(OPTICAL_MODEL))

        sar_encoder.eval()
        optical_encoder.eval()

        SAR_ENCODER = sar_encoder
        OPTICAL_ENCODER = optical_encoder

        elapsed_ms = round((time.perf_counter() - started_at) * 1000, 2)
        logger.info("Loaded SAR and optical encoders on %s in %.2f ms", DEVICE.type, elapsed_ms)
        return SAR_ENCODER, OPTICAL_ENCODER


def _read_disk_cache_manifest(
    files: list[str],
    target_dir: Path,
    kind: str = "optical",
) -> list[str] | None:
    spec = _index_spec(kind)
    cache_path: Path = spec["cache_path"]
    files_path: Path = spec["files_path"]
    meta_path: Path = spec["meta_path"]
    if (
        not cache_path.exists()
        or not files_path.exists()
        or not meta_path.exists()
    ):
        return None

    try:
        cached_files = [
            line for line in files_path.read_text(encoding="utf-8").splitlines()
            if line
        ]
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(metadata, dict) or metadata.get("count") != len(cached_files):
        return None
    if metadata.get(spec["dir_key"]) != str(target_dir.resolve()):
        return None
    if metadata.get("embedding_dimension") != EMBEDDING_DIM:
        return None

    file_signatures = metadata.get(spec["sigs_key"])
    if not isinstance(file_signatures, list) or len(file_signatures) != len(cached_files):
        return None
    for filename, recorded in zip(cached_files, file_signatures):
        if not isinstance(recorded, dict) or recorded.get("filename") != filename:
            return None
        signature = _file_signature(target_dir / filename)
        if (
            signature is None
            or recorded.get("mtime_ns") != signature[0]
            or recorded.get("size") != signature[1]
        ):
            return None

    model_sig = _file_signature(spec["model_path"])
    recorded_mtime = metadata.get(spec["mtime_key"])
    recorded_size = metadata.get(spec["size_key"])
    if model_sig is not None and recorded_mtime is not None and recorded_mtime != model_sig[0]:
        return None
    if model_sig is not None and recorded_size is not None and recorded_size != model_sig[1]:
        return None

    if len(cached_files) >= len(files) and cached_files[:len(files)] == files:
        return cached_files
    return None


def cache_is_valid(files: list[str], target_dir: Path, kind: str = "optical") -> bool:
    return _read_disk_cache_manifest(files, target_dir, kind=kind) is not None


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_save_tensor(path: Path, tensor: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(tensor, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _index_spec(kind: str) -> dict[str, Any]:
    if kind == "optical":
        return {
            "dir_key": "optical_dir",
            "sigs_key": "optical_file_signatures",
            "mtime_key": "optical_model_mtime_ns",
            "size_key": "optical_model_size",
            "model_path": OPTICAL_MODEL,
            "cache_path": EMBEDDING_CACHE_PATH,
            "files_path": EMBEDDING_FILES_LIST,
            "meta_path": CACHE_METADATA_PATH,
            "pil_mode": "RGB",
            "transform": TRANSFORM_OPTICAL,
        }
    if kind == "sar":
        return {
            "dir_key": "sar_dir",
            "sigs_key": "sar_file_signatures",
            "mtime_key": "sar_model_mtime_ns",
            "size_key": "sar_model_size",
            "model_path": SAR_MODEL,
            "cache_path": SAR_EMBEDDING_CACHE_PATH,
            "files_path": SAR_EMBEDDING_FILES_LIST,
            "meta_path": SAR_CACHE_METADATA_PATH,
            "pil_mode": "L",
            "transform": TRANSFORM_SAR,
        }
    raise ValueError(f"Unsupported index kind: {kind}")


def _set_memory_cache(
    target_dir: Path,
    files: list[str],
    embeddings: torch.Tensor,
    model_sig: tuple[int, int] | None,
    kind: str = "optical",
) -> torch.Tensor:
    spec = _index_spec(kind)
    cache_slot = _INDEX_CACHES[kind]
    device_embeddings = F.normalize(embeddings.to(device=DEVICE, dtype=torch.float32), dim=1)
    cache_slot[spec["dir_key"]] = str(target_dir.resolve())
    cache_slot["files"] = list(files)
    cache_slot["embeddings"] = device_embeddings
    cache_slot["model_signature"] = model_sig
    return device_embeddings


def _get_memory_cache(
    target_dir: Path,
    selected_files: list[str],
    model_sig: tuple[int, int] | None,
    kind: str = "optical",
) -> tuple[list[str], torch.Tensor] | None:
    spec = _index_spec(kind)
    cache_slot = _INDEX_CACHES[kind]
    cached_files = cache_slot["files"]
    cached_embeddings = cache_slot["embeddings"]
    if (
        cached_files is None
        or cached_embeddings is None
        or cache_slot[spec["dir_key"]] != str(target_dir.resolve())
        or cache_slot["model_signature"] != model_sig
    ):
        return None
    if len(cached_files) >= len(selected_files) and cached_files[:len(selected_files)] == selected_files:
        return selected_files, cached_embeddings[:len(selected_files)]
    return None


def _is_memory_cache_loaded() -> bool:
    return _OPTICAL_CACHE["embeddings"] is not None


def clear_memory_cache(kind: str = "all") -> None:
    target = (kind or "all").strip().lower()
    if target not in {"all", "optical", "sar"}:
        raise ValueError("kind must be 'optical', 'sar', or 'all'.")
    with _CACHE_LOCK:
        for slot_kind, cache_slot in _INDEX_CACHES.items():
            if target != "all" and slot_kind != target:
                continue
            spec = _index_spec(slot_kind)
            cache_slot[spec["dir_key"]] = None
            cache_slot["files"] = None
            cache_slot["embeddings"] = None
            cache_slot["model_signature"] = None
    QUERY_CACHE.clear()


def _load_reusable_disk_rows(
    kind: str,
    target_dir: Path,
    model_sig: tuple[int, int] | None,
) -> dict[str, tuple[int, int, torch.Tensor]]:
    """Return {filename: (mtime_ns, size, cpu_embedding_row)} for incremental cache sync."""
    spec = _index_spec(kind)
    cache_path: Path = spec["cache_path"]
    files_path: Path = spec["files_path"]
    meta_path: Path = spec["meta_path"]
    if not (cache_path.exists() and files_path.exists() and meta_path.exists()):
        return {}

    try:
        cached_files = [line for line in files_path.read_text(encoding="utf-8").splitlines() if line]
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or metadata.get(spec["dir_key"]) != str(target_dir.resolve()):
            return {}
        if metadata.get("embedding_dimension") != EMBEDDING_DIM:
            return {}
        if model_sig is not None:
            if metadata.get(spec["mtime_key"]) != model_sig[0] or metadata.get(spec["size_key"]) != model_sig[1]:
                return {}
        sigs = metadata.get(spec["sigs_key"])
        if not isinstance(sigs, list) or len(sigs) != len(cached_files):
            return {}
        disk_tensor = load_checkpoint(cache_path, map_location="cpu")
        if (
            not isinstance(disk_tensor, torch.Tensor)
            or disk_tensor.ndim != 2
            or disk_tensor.shape[0] != len(cached_files)
            or disk_tensor.shape[1] != EMBEDDING_DIM
        ):
            return {}
    except Exception:
        return {}

    reusable: dict[str, tuple[int, int, torch.Tensor]] = {}
    for idx, (fname, rec) in enumerate(zip(cached_files, sigs)):
        if isinstance(rec, dict) and rec.get("filename") == fname:
            reusable[fname] = (int(rec.get("mtime_ns", -1)), int(rec.get("size", -1)), disk_tensor[idx])
    return reusable


def build_embedding_database(
    kind: str,
    encoder: Encoder,
    target_dir: Path,
    files: list[str],
    limit: int | None = None,
    refresh_cache: bool = False,
) -> tuple[list[str], torch.Tensor]:
    """Build or incrementally sync embeddings for either 'optical' or 'sar' archives."""
    spec = _index_spec(kind)
    selected_files = files[:limit] if limit is not None else list(files)
    if not selected_files:
        raise RuntimeError(f"No {kind} images available to index in {target_dir}")

    model_sig = _file_signature(spec["model_path"])

    with _CACHE_LOCK:
        if not refresh_cache:
            memory_hit = _get_memory_cache(target_dir, selected_files, model_sig, kind=kind)
            if memory_hit is not None:
                return memory_hit

            cached_files = _read_disk_cache_manifest(selected_files, target_dir, kind=kind)
            if cached_files is not None:
                try:
                    disk_embeddings = load_checkpoint(spec["cache_path"], map_location="cpu")
                except Exception:
                    logger.warning("Failed to load cached %s embeddings from disk; rebuilding cache.", kind)
                    disk_embeddings = None
                if (
                    isinstance(disk_embeddings, torch.Tensor)
                    and disk_embeddings.ndim == 2
                    and disk_embeddings.shape[0] == len(cached_files)
                    and disk_embeddings.shape[1] == EMBEDDING_DIM
                ):
                    device_embeddings = _set_memory_cache(
                        target_dir, cached_files, disk_embeddings, model_sig, kind=kind
                    )
                    return selected_files, device_embeddings[:len(selected_files)]

        started_at = time.perf_counter()
        reusable_rows = {} if refresh_cache else _load_reusable_disk_rows(kind, target_dir, model_sig)

        # Stat current files and determine which need encoding
        current_sigs: list[tuple[str, int, int]] = []
        missing_indices: list[int] = []
        ordered_rows: list[torch.Tensor | None] = [None] * len(selected_files)

        for idx, filename in enumerate(selected_files):
            sig = _file_signature(target_dir / filename)
            if sig is None:
                raise RuntimeError(f"Failed to stat indexed {kind} image '{filename}'.")
            current_sigs.append((filename, sig[0], sig[1]))
            cached_entry = reusable_rows.get(filename)
            if cached_entry is not None and cached_entry[0] == sig[0] and cached_entry[1] == sig[1]:
                ordered_rows[idx] = cached_entry[2]
            else:
                missing_indices.append(idx)

        if missing_indices:
            logger.info(
                "Encoding %d/%d %s images (reused %d cached embeddings)...",
                len(missing_indices),
                len(selected_files),
                kind,
                len(selected_files) - len(missing_indices),
            )
            with torch.inference_mode():
                for start in range(0, len(missing_indices), BATCH_SIZE):
                    batch_idxs = missing_indices[start:start + BATCH_SIZE]
                    batch_images = []
                    for pos in batch_idxs:
                        filename = selected_files[pos]
                        try:
                            with Image.open(target_dir / filename) as img:
                                batch_images.append(spec["transform"](img.convert(spec["pil_mode"])))
                        except (OSError, UnidentifiedImageError) as exc:
                            raise RuntimeError(f"Failed to read {kind} image '{filename}': {exc}") from exc

                    batch_tensor = torch.stack(batch_images).to(DEVICE)
                    encoded_batch = encoder(batch_tensor).cpu()
                    for pos, row_emb in zip(batch_idxs, encoded_batch):
                        ordered_rows[pos] = row_emb

        cpu_embeddings = torch.stack([row for row in ordered_rows if row is not None], dim=0)

        file_signatures_meta = [
            {"filename": fname, "mtime_ns": mtime_ns, "size": fsize}
            for fname, mtime_ns, fsize in current_sigs
        ]
        metadata = {
            spec["dir_key"]: str(target_dir.resolve()),
            "embedding_dimension": int(cpu_embeddings.shape[1]),
            "count": len(selected_files),
            spec["sigs_key"]: file_signatures_meta,
            spec["mtime_key"]: model_sig[0] if model_sig is not None else None,
            spec["size_key"]: model_sig[1] if model_sig is not None else None,
        }

        _atomic_save_tensor(spec["cache_path"], cpu_embeddings)
        _atomic_write_text(spec["files_path"], "\n".join(selected_files) + "\n")
        _atomic_write_text(spec["meta_path"], json.dumps(metadata, indent=2) + "\n")

        device_embeddings = _set_memory_cache(target_dir, selected_files, cpu_embeddings, model_sig, kind=kind)
        elapsed_ms = round((time.perf_counter() - started_at) * 1000, 2)
        logger.info("Synced %d %s embeddings in %.2f ms", len(selected_files), kind, elapsed_ms)

        return selected_files, device_embeddings


def build_optical_database(
    optical_encoder: Encoder,
    optical_dir: Path,
    files: list[str],
    limit: int | None = None,
    refresh_cache: bool = False,
) -> tuple[list[str], torch.Tensor]:
    return build_embedding_database(
        kind="optical",
        encoder=optical_encoder,
        target_dir=optical_dir,
        files=files,
        limit=limit,
        refresh_cache=refresh_cache,
    )


def score_to_percent(score: float | torch.Tensor) -> int:
    return max(0, min(100, round(float(score) * 100)))


def _encode_sar_batch(
    sar_encoder: Encoder,
    tensor: torch.Tensor,
    tta: bool = False,
) -> torch.Tensor:
    """Encode SAR tensor(s) with optional horizontal-flip Test-Time Augmentation."""
    with torch.inference_mode():
        emb = sar_encoder(tensor).to(dtype=torch.float32)
        if tta:
            flipped = torch.flip(tensor, dims=[3])
            emb_flip = sar_encoder(flipped).to(dtype=torch.float32)
            emb = emb + emb_flip
        return F.normalize(emb, dim=1)


def encode_query_image(
    encoder: Encoder,
    query_dir: Path,
    query_file: str | None = None,
    uploaded_file: Any = None,
    tta: bool = False,
    pil_mode: str = "L",
    transform: Any = TRANSFORM_SAR,
) -> tuple[str, torch.Tensor]:
    if uploaded_file is not None:
        raw_name = getattr(uploaded_file, "filename", None) or "uploaded_query"
        query_name = Path(raw_name.replace("\\", "/")).name or "uploaded_query"
        if "\x00" in query_name:
            raise ValueError("Uploaded filename contains illegal null byte characters.")

        stream = getattr(uploaded_file, "stream", uploaded_file)
        if hasattr(stream, "seek") and hasattr(stream, "read"):
            header = stream.read(16)
            stream.seek(0)
            if not validate_image_magic_bytes(header):
                raise ValueError("Uploaded file does not match a valid image magic byte signature.")

        try:
            with Image.open(uploaded_file) as img:
                tensor = transform(img.convert(pil_mode)).unsqueeze(0).to(DEVICE)
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
            raise ValueError("Uploaded file is not a valid or readable image.") from exc
    else:
        if not query_file:
            raise ValueError("Provide query_file or upload an image file.")

        image_path = resolve_safe_image_path(query_dir, query_file)
        if image_path is None:
            raise FileNotFoundError(f"Query image not found: {query_file}")

        try:
            with Image.open(image_path) as img:
                tensor = transform(img.convert(pil_mode)).unsqueeze(0).to(DEVICE)
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
            raise ValueError(f"Query image '{query_file}' could not be decoded.") from exc
        query_name = query_file

    embedding = _encode_sar_batch(encoder, tensor, tta=tta)
    return query_name, embedding


def _score_and_rerank_queries(
    query_embeddings: torch.Tensor,
    target_embeddings: torch.Tensor,
    k: int,
    rerank: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute vectorized top-k cosine similarities with optional softmax neighbor expansion."""
    with torch.inference_mode():
        target_device_embs = target_embeddings.to(device=DEVICE, dtype=query_embeddings.dtype)
        sim_matrix = torch.matmul(query_embeddings, target_device_embs.T)
        num_targets = target_device_embs.size(0)
        if rerank and num_targets >= 3:
            top_m = min(3, num_targets)
            init_scores, init_indices = torch.topk(sim_matrix, top_m, dim=1)
            weights = F.softmax(init_scores * 10.0, dim=1)  # (Q, top_m)
            neighbors = target_device_embs[init_indices]  # (Q, top_m, D)
            neighbor_vec = torch.bmm(weights.unsqueeze(1), neighbors).squeeze(1)
            expanded_queries = F.normalize(0.7 * query_embeddings + 0.3 * neighbor_vec, dim=1)
            sim_matrix = torch.matmul(expanded_queries, target_device_embs.T)
        top_k = min(k, num_targets)
        return torch.topk(sim_matrix, top_k, dim=1)


def _format_match_rows(
    scores: list[float],
    indices: list[int],
    indexed_files: list[str],
    target_kind: str,
    min_score: float | None = None,
) -> list[dict[str, Any]]:
    rows = []
    for rank, (score, idx) in enumerate(zip(scores, indices), start=1):
        score_val = float(score)
        if min_score is not None and score_val < min_score:
            continue
        filename = indexed_files[idx]
        rows.append({
            "rank": rank,
            "filename": filename,
            "score": round(score_val, 6),
            "match_percent": score_to_percent(score_val),
            "image_url": f"/api/image/{target_kind}/{filename}",
        })
    return rows


def retrieve_matches(
    query_file: str | None = None,
    uploaded_file: Any = None,
    k: int = DEFAULT_TOP_K,
    limit: int | None = DEFAULT_LIMIT,
    refresh_cache: bool = False,
    min_score: float | None = None,
    tta: bool = False,
    direction: str = "sar_to_optical",
    rerank: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    k = _parse_int(k, "k", min_value=1, max_value=MAX_TOP_K)
    limit = _parse_limit(limit)
    direction = _parse_direction(direction)

    sar_dir, optical_dir = get_data_dirs()
    if sar_dir is None or optical_dir is None:
        raise FileNotFoundError(
            "Dataset not found. Add data/SAR + data/Optical or data/Paired_SAR_Optical_images."
        )

    sar_encoder, optical_encoder = load_models()

    if direction == "sar_to_optical":
        query_dir, target_dir = sar_dir, optical_dir
        query_encoder, target_encoder = sar_encoder, optical_encoder
        query_mode, query_transform = "L", TRANSFORM_SAR
        target_kind = "optical"
    else:
        query_dir, target_dir = optical_dir, sar_dir
        query_encoder, target_encoder = optical_encoder, sar_encoder
        query_mode, query_transform = "RGB", TRANSFORM_OPTICAL
        target_kind = "sar"

    target_files = list_images(target_dir)
    if not target_files:
        raise RuntimeError(f"No {target_kind} images found in {target_dir}")

    query_name, query_embedding = encode_query_image(
        query_encoder,
        query_dir,
        query_file=query_file,
        uploaded_file=uploaded_file,
        tta=tta,
        pil_mode=query_mode,
        transform=query_transform,
    )

    indexed_files, target_embeddings = build_embedding_database(
        kind=target_kind,
        encoder=target_encoder,
        target_dir=target_dir,
        files=target_files,
        limit=limit,
        refresh_cache=refresh_cache,
    )

    top_scores, top_indices = _score_and_rerank_queries(
        query_embedding,
        target_embeddings,
        k=k,
        rerank=rerank,
    )
    results = _format_match_rows(
        top_scores[0].tolist(),
        top_indices[0].tolist(),
        indexed_files,
        target_kind,
        min_score=min_score,
    )
    return query_name, results


def retrieve_matches_batch(
    query_files: list[str],
    k: int = DEFAULT_TOP_K,
    limit: int | None = DEFAULT_LIMIT,
    refresh_cache: bool = False,
    min_score: float | None = None,
    tta: bool = False,
    direction: str = "sar_to_optical",
    rerank: bool = False,
) -> list[dict[str, Any]]:
    """Execute parallel batch cross-modal retrieval across multiple query images."""
    if not query_files:
        raise ValueError("queries must contain at least one query filename.")
    if len(query_files) > MAX_BATCH_QUERIES:
        raise ValueError(f"Batch queries exceed maximum limit of {MAX_BATCH_QUERIES}.")

    k = _parse_int(k, "k", min_value=1, max_value=MAX_TOP_K)
    limit = _parse_limit(limit)
    direction = _parse_direction(direction)

    sar_dir, optical_dir = get_data_dirs()
    if sar_dir is None or optical_dir is None:
        raise FileNotFoundError(
            "Dataset not found. Add data/SAR + data/Optical or data/Paired_SAR_Optical_images."
        )

    sar_encoder, optical_encoder = load_models()

    if direction == "sar_to_optical":
        query_dir, target_dir = sar_dir, optical_dir
        query_encoder, target_encoder = sar_encoder, optical_encoder
        query_mode, query_transform = "L", TRANSFORM_SAR
        target_kind = "optical"
    else:
        query_dir, target_dir = optical_dir, sar_dir
        query_encoder, target_encoder = optical_encoder, sar_encoder
        query_mode, query_transform = "RGB", TRANSFORM_OPTICAL
        target_kind = "sar"

    target_files = list_images(target_dir)
    if not target_files:
        raise RuntimeError(f"No {target_kind} images found in {target_dir}")

    indexed_files, target_embeddings = build_embedding_database(
        kind=target_kind,
        encoder=target_encoder,
        target_dir=target_dir,
        files=target_files,
        limit=limit,
        refresh_cache=refresh_cache,
    )

    query_tensors = []
    valid_names = []
    for q_file in query_files:
        if not isinstance(q_file, str) or not q_file.strip():
            raise ValueError(f"Invalid query filename: '{q_file}'.")
        clean_name = q_file.strip()
        image_path = resolve_safe_image_path(query_dir, clean_name)
        if image_path is None:
            raise FileNotFoundError(f"Query image not found: {clean_name}")

        try:
            with Image.open(image_path) as img:
                query_tensors.append(query_transform(img.convert(query_mode)))
                valid_names.append(clean_name)
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
            raise ValueError(f"Query image '{clean_name}' could not be decoded.") from exc

    batch_tensor = torch.stack(query_tensors).to(DEVICE)
    query_embeddings = _encode_sar_batch(query_encoder, batch_tensor, tta=tta)
    top_scores, top_indices = _score_and_rerank_queries(
        query_embeddings,
        target_embeddings,
        k=k,
        rerank=rerank,
    )

    batch_output = []
    for row_idx, q_name in enumerate(valid_names):
        row_results = _format_match_rows(
            top_scores[row_idx].tolist(),
            top_indices[row_idx].tolist(),
            indexed_files,
            target_kind,
            min_score=min_score,
        )
        batch_output.append({
            "query": q_name,
            "count": len(row_results),
            "results": row_results,
        })

    return batch_output


def warmup_models_and_cache(
    direction: str = "optical",
    limit: int | None = None,
) -> dict[str, Any]:
    """Pre-load encoders and optical/SAR embedding caches to eliminate cold-start latency."""
    target = (direction or "optical").strip().lower()
    if target not in {"optical", "sar", "both"}:
        raise ValueError("direction must be 'optical', 'sar', or 'both'.")

    started_at = time.perf_counter()
    sar_encoder, optical_encoder = load_models()
    sar_dir, optical_dir = get_data_dirs()
    effective_limit = DEFAULT_LIMIT if limit is None else _parse_limit(limit)

    optical_cached = 0
    sar_cached = 0
    if target in {"optical", "both"} and optical_dir is not None:
        optical_files = list_images(optical_dir)
        if optical_files:
            indexed_opt, _ = build_embedding_database(
                kind="optical",
                encoder=optical_encoder,
                target_dir=optical_dir,
                files=optical_files,
                limit=effective_limit,
            )
            optical_cached = len(indexed_opt)

    if target in {"sar", "both"} and sar_dir is not None:
        sar_files = list_images(sar_dir)
        if sar_files:
            indexed_sar, _ = build_embedding_database(
                kind="sar",
                encoder=sar_encoder,
                target_dir=sar_dir,
                files=sar_files,
                limit=effective_limit,
            )
            sar_cached = len(indexed_sar)

    # 1-sample warmup inference pass
    with torch.inference_mode():
        dummy_input = torch.zeros((1, 3, 224, 224), device=DEVICE)
        _ = sar_encoder(dummy_input)
        _ = optical_encoder(dummy_input)

    elapsed_ms = round((time.perf_counter() - started_at) * 1000, 2)
    logger.info(
        "Server warmup completed in %.2f ms (optical=%d, sar=%d)",
        elapsed_ms,
        optical_cached,
        sar_cached,
    )
    return {
        "status": "warm",
        "device": DEVICE.type,
        "direction": target,
        "elapsed_ms": elapsed_ms,
        "cached_images": optical_cached + sar_cached,
        "optical_cached": optical_cached,
        "sar_cached": sar_cached,
        "models_ready": True,
    }


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "device": DEVICE.type,
        "models_loaded": SAR_ENCODER is not None and OPTICAL_ENCODER is not None,
        "cache_loaded_in_memory": _is_memory_cache_loaded(),
        "metrics": metrics_snapshot(),
    })


@app.route("/api/ready", methods=["GET"])
def ready():
    strict_arg = request.args.get("strict", "false")
    try:
        strict = _parse_bool(strict_arg, "strict")
    except ValueError as exc:
        return problem_response(400, "Bad Request", str(exc))

    sar_dir, optical_dir = get_data_dirs()
    checks = {
        "dataset_found": sar_dir is not None and optical_dir is not None,
        "models_checkpoints_present": SAR_MODEL.exists() and OPTICAL_MODEL.exists(),
        "models_loaded": SAR_ENCODER is not None and OPTICAL_ENCODER is not None,
        "cache_loaded_in_memory": _is_memory_cache_loaded(),
    }
    is_ready = checks["dataset_found"] and checks["models_checkpoints_present"]
    if strict:
        is_ready = is_ready and checks["models_loaded"] and checks["cache_loaded_in_memory"]

    if not is_ready:
        return problem_response(
            503,
            "Service Unavailable",
            "GeoSat backend is not ready to serve traffic.",
            ready=False,
            strict=strict,
            checks=checks,
        )

    return jsonify({
        "status": "ready",
        "ready": True,
        "strict": strict,
        "device": DEVICE.type,
        "checks": checks,
    })


@app.route("/api/metrics", methods=["GET"])
def metrics():
    return jsonify(metrics_snapshot())


@app.route("/api/metrics/prometheus", methods=["GET"])
def metrics_prometheus():
    snap = metrics_snapshot()
    cache_snap = cache_status_snapshot()
    qcache = snap["query_cache"]

    lines = [
        "# HELP geosat_queries_total Total retrieval queries handled by the API.",
        "# TYPE geosat_queries_total counter",
        f"geosat_queries_total {snap['total_queries']}",
        "# HELP geosat_queries_failed_total Total failed or rejected retrieval queries.",
        "# TYPE geosat_queries_failed_total counter",
        f"geosat_queries_failed_total {snap['failed_queries']}",
        "# HELP geosat_rate_limited_queries_total Total retrieval queries blocked by rate limiter.",
        "# TYPE geosat_rate_limited_queries_total counter",
        f"geosat_rate_limited_queries_total {snap['rate_limited_queries']}",
        "# HELP geosat_batch_queries_total Total batch retrieval requests executed.",
        "# TYPE geosat_batch_queries_total counter",
        f"geosat_batch_queries_total {snap['batch_queries']}",
        "# HELP geosat_query_cache_hits_total Total LRU query cache hits.",
        "# TYPE geosat_query_cache_hits_total counter",
        f"geosat_query_cache_hits_total {qcache['hits']}",
        "# HELP geosat_query_cache_misses_total Total LRU query cache misses.",
        "# TYPE geosat_query_cache_misses_total counter",
        f"geosat_query_cache_misses_total {qcache['misses']}",
        "# HELP geosat_query_cache_hit_ratio LRU query cache hit percentage (0-100).",
        "# TYPE geosat_query_cache_hit_ratio gauge",
        f"geosat_query_cache_hit_ratio {qcache['hit_rate_percent']}",
        "# HELP geosat_latency_ms Recent retrieval request latency quantiles in milliseconds.",
        "# TYPE geosat_latency_ms gauge",
        f'geosat_latency_ms{{quantile="0.5"}} {snap["p50_latency_ms"] or 0.0}',
        f'geosat_latency_ms{{quantile="0.95"}} {snap["p95_latency_ms"] or 0.0}',
        f'geosat_latency_ms{{quantile="0.99"}} {snap["p99_latency_ms"] or 0.0}',
        "# HELP geosat_cached_embeddings Number of cached archive embeddings by modality and tier.",
        "# TYPE geosat_cached_embeddings gauge",
    ]
    for kind in ("optical", "sar"):
        info = cache_snap["indexes"][kind]
        lines.append(f'geosat_cached_embeddings{{kind="{kind}",tier="memory"}} {info["memory_count"] or 0}')
        lines.append(f'geosat_cached_embeddings{{kind="{kind}",tier="disk"}} {info["disk_count"] or 0}')
    lines.extend([
        "# HELP geosat_uptime_seconds Process uptime in seconds.",
        "# TYPE geosat_uptime_seconds gauge",
        f"geosat_uptime_seconds {snap['uptime_seconds']}",
    ])
    return Response("\n".join(lines) + "\n", mimetype="text/plain; version=0.0.4; charset=utf-8")


@app.route("/api/auth/register", methods=["POST", "OPTIONS"])
def auth_register():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})

    allowed, retry_after = RATE_LIMITER.is_allowed()
    if not allowed:
        resp = problem_response(
            429,
            "Too Many Requests",
            "Too many requests. Please slow down.",
            retry_after=retry_after,
        )
        resp.headers["Retry-After"] = str(retry_after)
        return resp

    if not request.is_json:
        return problem_response(400, "Bad Request", "Request body must be JSON.")
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return problem_response(400, "Bad Request", "Request JSON body must be an object.")

    username = payload.get("username")
    password = payload.get("password")
    client_ip = SlidingWindowRateLimiter.get_client_ip()
    req_id = getattr(request, "request_id", None)

    try:
        user = USER_STORE.register_user(username=username, password=password, role="analyst")
    except UserExistsError as exc:
        return problem_response(409, "Conflict", str(exc))
    except ValueError as exc:
        return problem_response(400, "Bad Request", str(exc))

    token_pair = TOKEN_MANAGER.issue_token_pair(
        user["username"],
        role=user["role"],
        token_version=user["token_version"],
    )
    SECURITY_AUDIT.record(
        "REGISTER",
        username=user["username"],
        client_ip=client_ip,
        request_id=req_id,
        detail="role=analyst",
    )

    return jsonify({
        **token_pair,
        "token_type": "Bearer",
        "user": {
            "username": user["username"],
            "role": user["role"],
        },
    }), 201


@app.route("/api/auth/login", methods=["POST", "OPTIONS"])
def auth_login():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})

    if not request.is_json:
        return problem_response(400, "Bad Request", "Request body must be JSON.")
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return problem_response(400, "Bad Request", "Request JSON body must be an object.")

    raw_username = payload.get("username")
    raw_password = payload.get("password")
    if not isinstance(raw_username, str) or not isinstance(raw_password, str):
        return problem_response(400, "Bad Request", "username and password must be strings.")

    username_clean = raw_username.strip()
    if not username_clean or not raw_password:
        return problem_response(400, "Bad Request", "username and password are required.")

    client_ip = SlidingWindowRateLimiter.get_client_ip()
    req_id = getattr(request, "request_id", None)

    allowed, retry_after = LOGIN_TRACKER.check_allowed(username_clean, client_ip)
    if not allowed:
        SECURITY_AUDIT.record(
            "LOGIN_LOCKED",
            username=username_clean,
            client_ip=client_ip,
            request_id=req_id,
            detail=f"retry_after={retry_after}s",
        )
        resp = problem_response(
            429,
            "Too Many Requests",
            "Account temporarily locked due to repeated failed login attempts.",
            retry_after=retry_after,
        )
        resp.headers["Retry-After"] = str(retry_after)
        return resp

    user = USER_STORE.authenticate_user(username_clean, raw_password)
    if user is None:
        now_locked, lock_retry = LOGIN_TRACKER.record_failure(username_clean, client_ip)
        SECURITY_AUDIT.record(
            "LOGIN_FAILED",
            username=username_clean,
            client_ip=client_ip,
            request_id=req_id,
            detail="invalid_credentials" + (";locked" if now_locked else ""),
        )
        if now_locked:
            resp = problem_response(
                429,
                "Too Many Requests",
                "Too many failed login attempts. Account temporarily locked.",
                retry_after=lock_retry,
            )
            resp.headers["Retry-After"] = str(lock_retry)
            return resp
        return problem_response(401, "Unauthorized", "Invalid username or password.")

    LOGIN_TRACKER.record_success(user["username"], client_ip)
    token_pair = TOKEN_MANAGER.issue_token_pair(
        user["username"],
        role=user["role"],
        token_version=user["token_version"],
    )
    SECURITY_AUDIT.record(
        "LOGIN_SUCCESS",
        username=user["username"],
        client_ip=client_ip,
        request_id=req_id,
    )

    return jsonify({
        **token_pair,
        "token_type": "Bearer",
        "user": {
            "username": user["username"],
            "role": user["role"],
        },
    })


@app.route("/api/auth/refresh", methods=["POST", "OPTIONS"])
def auth_refresh():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})

    if not request.is_json:
        return problem_response(400, "Bad Request", "Request body must be JSON.")
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return problem_response(400, "Bad Request", "Request JSON body must be an object.")

    raw_refresh = payload.get("refresh_token")
    client_ip = SlidingWindowRateLimiter.get_client_ip()
    req_id = getattr(request, "request_id", None)

    try:
        claims = TOKEN_MANAGER.verify_token(raw_refresh, expected_use="refresh")
        user = USER_STORE.get_user(claims.get("sub", ""))
        if user is None or int(claims.get("ver", 1)) != int(user["token_version"]):
            raise TokenError("Refresh token is no longer valid for this account.")
    except TokenError as exc:
        SECURITY_AUDIT.record(
            "TOKEN_REFRESH_DENIED",
            client_ip=client_ip,
            request_id=req_id,
            detail=str(exc),
        )
        return problem_response(401, "Unauthorized", str(exc))

    # Single-use rotation: revoke the consumed refresh token JTI before issuing a fresh pair
    TOKEN_MANAGER.revoke_token(claims["jti"], int(claims["exp"]))
    new_pair = TOKEN_MANAGER.issue_token_pair(
        user["username"],
        role=user["role"],
        token_version=user["token_version"],
    )
    SECURITY_AUDIT.record(
        "TOKEN_REFRESH",
        username=user["username"],
        client_ip=client_ip,
        request_id=req_id,
    )
    return jsonify({
        **new_pair,
        "token_type": "Bearer",
        "user": {
            "username": user["username"],
            "role": user["role"],
        },
    })


@app.route("/api/auth/logout", methods=["POST", "OPTIONS"])
def auth_logout():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})

    try:
        claims = _authenticate_request()
    except TokenError as exc:
        return problem_response(401, "Unauthorized", str(exc))

    if claims.get("auth_method") == "api_key" or "jti" not in claims:
        return problem_response(
            400,
            "Bad Request",
            "Logout only applies to bearer tokens; revoke API keys via DELETE /api/auth/keys/<id>.",
        )

    TOKEN_MANAGER.revoke_token(claims["jti"], int(claims["exp"]))
    SECURITY_AUDIT.record(
        "LOGOUT",
        username=claims.get("sub"),
        client_ip=SlidingWindowRateLimiter.get_client_ip(),
        request_id=getattr(request, "request_id", None),
    )
    return jsonify({"status": "logged_out"})


@app.route("/api/auth/me", methods=["GET"])
def auth_me():
    try:
        claims = _authenticate_request()
    except TokenError as exc:
        return problem_response(401, "Unauthorized", str(exc))

    payload: dict[str, Any] = {
        "username": claims.get("sub"),
        "role": claims.get("role"),
        "auth_method": claims.get("auth_method", "bearer"),
        "expires_at": claims.get("exp"),
    }
    if "key_prefix" in claims:
        payload["key_prefix"] = claims["key_prefix"]
    if "scopes" in claims:
        payload["scopes"] = list(claims["scopes"])
    return jsonify(payload)


@app.route("/api/auth/password", methods=["POST"])
@require_auth()
def auth_change_password():
    if g.current_user.get("auth_method") == "api_key":
        return problem_response(
            403,
            "Forbidden",
            "Password rotation requires bearer token authentication.",
        )

    payload = request.get_json(silent=True) or {}
    current_password = str(payload.get("current_password", ""))
    new_password = str(payload.get("new_password", ""))
    username = str(g.current_user.get("sub", ""))
    client_ip = SlidingWindowRateLimiter.get_client_ip()
    req_id = getattr(request, "request_id", None)

    try:
        new_version = USER_STORE.change_password(username, current_password, new_password)
    except TokenError as exc:
        SECURITY_AUDIT.record(
            "PASSWORD_CHANGE_FAILED",
            username=username,
            client_ip=client_ip,
            request_id=req_id,
            detail=str(exc),
        )
        return problem_response(401, "Unauthorized", str(exc))
    except ValueError as exc:
        return problem_response(400, "Bad Request", str(exc))

    SECURITY_AUDIT.record(
        "PASSWORD_CHANGED",
        username=username,
        client_ip=client_ip,
        request_id=req_id,
        detail=f"token_version={new_version}",
    )
    return jsonify({"status": "password_updated", "token_version": new_version})


@app.route("/api/auth/keys", methods=["GET", "POST"])
@require_auth()
def auth_api_keys():
    username = str(g.current_user.get("sub", ""))
    if request.method == "GET":
        keys = USER_STORE.list_api_keys(username)
        return jsonify({"count": len(keys), "keys": keys})

    payload = request.get_json(silent=True) or {}
    label = str(payload.get("label", "default")).strip() or "default"
    raw_scopes = payload.get("scopes", ["read", "retrieve"])
    if not isinstance(raw_scopes, list) or not all(isinstance(s, str) and s.strip() for s in raw_scopes):
        return problem_response(400, "Bad Request", "scopes must be a list of non-empty strings.")
    scopes = tuple(s.strip() for s in raw_scopes)

    try:
        raw_key, key_meta = USER_STORE.create_api_key(username, label=label, scopes=scopes)
    except ValueError as exc:
        return problem_response(400, "Bad Request", str(exc))

    SECURITY_AUDIT.record(
        "API_KEY_CREATED",
        username=username,
        client_ip=SlidingWindowRateLimiter.get_client_ip(),
        request_id=getattr(request, "request_id", None),
        detail=f"prefix={key_meta['key_prefix']}",
    )
    return jsonify({"api_key": raw_key, "key": key_meta}), 201


@app.route("/api/auth/keys/<int:key_id>", methods=["DELETE"])
@require_auth()
def auth_revoke_api_key(key_id: int):
    username = str(g.current_user.get("sub", ""))
    revoked = USER_STORE.revoke_api_key(username, key_id)
    if not revoked:
        return problem_response(404, "Not Found", "API key not found or already revoked.")

    SECURITY_AUDIT.record(
        "API_KEY_REVOKED",
        username=username,
        client_ip=SlidingWindowRateLimiter.get_client_ip(),
        request_id=getattr(request, "request_id", None),
        detail=f"key_id={key_id}",
    )
    return jsonify({"status": "revoked", "key_id": key_id})


@app.route("/api/auth/users", methods=["GET"])
@require_auth(roles=("admin",))
def auth_list_users():
    users = USER_STORE.list_users()
    return jsonify({"count": len(users), "users": users})


@app.route("/api/auth/users/<username>", methods=["PATCH"])
@require_auth(roles=("admin",))
def auth_update_user(username: str):
    payload = request.get_json(silent=True) or {}
    role = payload.get("role")
    is_active = payload.get("is_active")

    if role is None and is_active is None:
        return problem_response(400, "Bad Request", "Provide at least one of 'role' or 'is_active'.")
    if role is not None and not isinstance(role, str):
        return problem_response(400, "Bad Request", "role must be a string.")
    if is_active is not None and not isinstance(is_active, bool):
        return problem_response(400, "Bad Request", "is_active must be a boolean.")
    if username == g.current_user.get("sub") and is_active is False:
        return problem_response(400, "Bad Request", "Cannot deactivate your own active admin account.")

    try:
        updated = USER_STORE.update_user(username, role=role, is_active=is_active)
    except ValueError as exc:
        return problem_response(400, "Bad Request", str(exc))

    if updated is None:
        return problem_response(404, "Not Found", f"User '{username}' not found.")

    SECURITY_AUDIT.record(
        "USER_UPDATED",
        username=g.current_user.get("sub"),
        client_ip=SlidingWindowRateLimiter.get_client_ip(),
        request_id=getattr(request, "request_id", None),
        detail=f"target={username};role={updated['role']};active={updated['is_active']}",
    )
    return jsonify({"user": updated})


@app.route("/api/auth/audit", methods=["GET"])
@require_auth(roles=("admin",))
def auth_audit():
    try:
        limit_arg = request.args.get("limit")
        limit = _parse_int(limit_arg, "limit", min_value=1, max_value=200) if limit_arg else 50
    except ValueError as exc:
        return problem_response(400, "Bad Request", str(exc))

    event_filter = request.args.get("event", "").strip() or None
    username_filter = request.args.get("username", "").strip() or None
    events = SECURITY_AUDIT.recent(limit=limit, event=event_filter, username=username_filter)
    return jsonify({"count": len(events), "events": events})


@app.route("/api/models/info", methods=["GET"])
def models_info():
    def _ckpt_summary(path: Path, encoder: Encoder | None) -> dict[str, Any]:
        sig = _file_signature(path)
        total_params = sum(p.numel() for p in encoder.parameters()) if encoder is not None else None
        trainable_params = (
            sum(p.numel() for p in encoder.parameters() if p.requires_grad)
            if encoder is not None
            else None
        )
        return {
            "checkpoint": path.name,
            "exists": path.exists(),
            "size_bytes": sig[1] if sig is not None else None,
            "loaded": encoder is not None,
            "total_params": total_params,
            "trainable_params": trainable_params,
        }

    return jsonify({
        "backbone": "ResNet18",
        "embedding_dimension": EMBEDDING_DIM,
        "device": DEVICE.type,
        "models_loaded": SAR_ENCODER is not None and OPTICAL_ENCODER is not None,
        "tta_supported": True,
        "sar_encoder": _ckpt_summary(SAR_MODEL, SAR_ENCODER),
        "optical_encoder": _ckpt_summary(OPTICAL_MODEL, OPTICAL_ENCODER),
    })


@app.route("/api/status", methods=["GET"])
def status():
    sar_dir, optical_dir = get_data_dirs()
    sar_files = list_images(sar_dir)
    optical_files = list_images(optical_dir)
    cache_in_memory = _is_memory_cache_loaded()

    eval_benchmark = None
    eval_diagnostics = None
    if EVALUATION_REPORT_PATH.exists():
        try:
            report_data = json.loads(EVALUATION_REPORT_PATH.read_text(encoding="utf-8"))
            eval_benchmark = report_data.get("mean_bidirectional")
            eval_diagnostics = report_data.get("embedding_diagnostics")
        except Exception:
            eval_benchmark = None
            eval_diagnostics = None

    return jsonify({
        "device": DEVICE.type,
        "dataset_found": sar_dir is not None and optical_dir is not None,
        "sar_images": len(sar_files),
        "optical_images": len(optical_files),
        "sar_model_found": SAR_MODEL.exists(),
        "optical_model_found": OPTICAL_MODEL.exists(),
        "models_loaded": SAR_ENCODER is not None and OPTICAL_ENCODER is not None,
        "embedding_cache_found": EMBEDDING_CACHE_PATH.exists(),
        "embedding_cache_metadata_found": CACHE_METADATA_PATH.exists(),
        "cache_loaded_in_memory": cache_in_memory,
        "database_connected": bool(optical_files and (EMBEDDING_CACHE_PATH.exists() or cache_in_memory)),
        "embedding_dimension": EMBEDDING_DIM,
        "batch_size": BATCH_SIZE,
        "framework": "PyTorch",
        "rate_limit_per_minute": RATE_LIMITER.requests_per_minute,
        "rate_limited_queries": QUERY_METRICS["rate_limited_queries"],
        "batch_retrieval_supported": True,
        "max_batch_queries": MAX_BATCH_QUERIES,
        "evaluation_benchmark": eval_benchmark,
        "embedding_diagnostics": eval_diagnostics,
    })


def cache_status_snapshot() -> dict[str, Any]:
    """Return structured in-memory and on-disk telemetry for embedding and LRU caches."""
    indexes: dict[str, dict[str, Any]] = {}
    with _CACHE_LOCK:
        for slot_kind in ("optical", "sar"):
            spec = _index_spec(slot_kind)
            slot = _INDEX_CACHES[slot_kind]
            mem_files = slot.get("files")
            mem_embs = slot.get("embeddings")
            cache_path: Path = spec["cache_path"]
            meta_path: Path = spec["meta_path"]
            disk_exists = cache_path.is_file() and spec["files_path"].is_file() and meta_path.is_file()
            disk_count = None
            disk_bytes = cache_path.stat().st_size if cache_path.is_file() else 0
            if meta_path.is_file():
                try:
                    meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
                    if isinstance(meta_obj, dict):
                        disk_count = meta_obj.get("count")
                except (OSError, json.JSONDecodeError):
                    disk_count = None
            indexes[slot_kind] = {
                "memory_loaded": mem_embs is not None,
                "memory_count": len(mem_files) if mem_files is not None else 0,
                "disk_exists": disk_exists,
                "disk_count": disk_count,
                "disk_size_bytes": disk_bytes,
                "dir": slot.get(spec["dir_key"]),
            }
    return {
        "device": DEVICE.type,
        "embedding_dimension": EMBEDDING_DIM,
        "indexes": indexes,
        "query_cache": QUERY_CACHE.stats(),
    }


@app.route("/api/cache/status", methods=["GET"])
def cache_status():
    return jsonify(cache_status_snapshot())


@app.route("/api/cache/warmup", methods=["GET", "POST"])
def cache_warmup():
    try:
        payload = request.get_json(silent=True) if request.is_json else {}
        if payload is None:
            payload = {}
        direction = payload.get("direction", request.args.get("direction", "optical"))
        limit = payload.get("limit", request.args.get("limit"))
        result = warmup_models_and_cache(direction=direction, limit=limit)
        return jsonify(result)
    except ValueError as exc:
        return problem_response(400, "Bad Request", str(exc))
    except Exception as exc:
        logger.exception("Cache warmup failed")
        return problem_response(500, "Internal Server Error", str(exc))


@app.route("/api/cache/invalidate", methods=["POST"])
@require_auth()
def cache_invalidate():
    payload = request.get_json(silent=True) if request.is_json else {}
    if payload is None:
        payload = {}
    clear_disk = False
    kind = "all"
    if isinstance(payload, dict):
        if "disk" in payload:
            try:
                clear_disk = _parse_bool(payload["disk"], "disk")
            except ValueError as exc:
                return problem_response(400, "Bad Request", str(exc))
        if "kind" in payload and payload["kind"] is not None:
            kind = str(payload["kind"]).strip().lower()
            if kind not in {"all", "optical", "sar"}:
                return problem_response(400, "Bad Request", "kind must be 'optical', 'sar', or 'all'.")

    clear_memory_cache(kind=kind)
    disk_removed = False
    if clear_disk:
        target_kinds = ("optical", "sar") if kind == "all" else (kind,)
        with _CACHE_LOCK:
            for k_name in target_kinds:
                spec = _index_spec(k_name)
                for artifact in (spec["cache_path"], spec["files_path"], spec["meta_path"]):
                    if artifact.exists():
                        artifact.unlink()
                        disk_removed = True

    return jsonify({
        "status": "invalidated",
        "kind": kind,
        "memory_cleared": True,
        "disk_cleared": disk_removed,
        "cache_loaded_in_memory": _is_memory_cache_loaded(),
    })


@app.route("/api/images/<kind>", methods=["GET"])
def images(kind: str):
    sar_dir, optical_dir = get_data_dirs()

    if kind == "sar":
        all_files = list_images(sar_dir)
    elif kind == "optical":
        all_files = list_images(optical_dir)
    else:
        return problem_response(400, "Bad Request", "kind must be 'sar' or 'optical'")

    try:
        offset_arg = request.args.get("offset")
        limit_arg = request.args.get("limit")
        search_q = request.args.get("q", "").strip()
        if len(search_q) > 128 or "\x00" in search_q:
            raise ValueError("q must be at most 128 printable characters.")
        offset = _parse_int(offset_arg, "offset", min_value=0) if offset_arg is not None else 0
        limit = _parse_int(limit_arg, "limit", min_value=1) if limit_arg is not None else None
    except ValueError as exc:
        return problem_response(400, "Bad Request", str(exc))

    filtered = (
        [fname for fname in all_files if search_q.lower() in fname.lower()]
        if search_q
        else all_files
    )
    sliced = filtered[offset:offset + limit] if limit is not None else filtered[offset:]
    return jsonify({
        "kind": kind,
        "total": len(all_files),
        "filtered_total": len(filtered),
        "query": search_q or None,
        "files": sliced,
    })


@app.route("/api/image/<kind>/<filename>", methods=["GET"])
def image(kind: str, filename: str):
    sar_dir, optical_dir = get_data_dirs()

    if kind == "sar":
        directory = sar_dir
    elif kind == "optical":
        directory = optical_dir
    else:
        return problem_response(400, "Bad Request", "kind must be 'sar' or 'optical'")

    image_path = resolve_safe_image_path(directory, filename)
    if image_path is None:
        return problem_response(404, "Not Found", "image not found")

    return send_file(image_path, conditional=True, max_age=3600)


@app.route("/api/retrieve", methods=["POST", "OPTIONS"])
def retrieve():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})

    # Resource exhaustion defense: sliding window rate limiter
    allowed, retry_after = RATE_LIMITER.is_allowed()
    if not allowed:
        _record_query_result(success=False, rate_limited=True)
        resp = problem_response(
            429,
            "Too Many Requests",
            "Too many requests. Please slow down.",
            retry_after=retry_after,
        )
        resp.headers["Retry-After"] = str(retry_after)
        return resp

    # Parse and validate inputs before starting query execution/metrics.
    try:
        uploaded_file = request.files.get("file")

        if uploaded_file is not None:
            payload: dict[str, Any] = request.form.to_dict()
        else:
            if request.is_json:
                parsed_json = request.get_json(silent=True)
                if parsed_json is None:
                    raise ValueError("Invalid JSON request body.")
                if not isinstance(parsed_json, dict):
                    raise ValueError("JSON request body must be an object.")
                payload = parsed_json
            else:
                payload = request.form.to_dict()

        query_file = payload.get("query_file")
        if uploaded_file is not None and not uploaded_file.filename:
            raise ValueError("Uploaded file must have a filename.")
        if uploaded_file is None and not query_file:
            raise ValueError("Provide query_file or upload an image file.")
        if query_file is not None and not isinstance(query_file, str):
            raise ValueError("query_file must be a string.")

        k = _parse_int(payload.get("k", DEFAULT_TOP_K), "k", min_value=1, max_value=MAX_TOP_K)
        limit = _parse_limit(payload.get("limit", DEFAULT_LIMIT))
        refresh_cache = _parse_bool(payload.get("refresh_cache", False), "refresh_cache")
        tta = _parse_bool(payload.get("tta", False), "tta")
        rerank = _parse_bool(payload.get("rerank", False), "rerank")
        direction = _parse_direction(payload.get("direction"))
        min_score_val = payload.get("min_score")
        min_score = (
            _parse_float(min_score_val, "min_score", min_value=-1.0, max_value=1.0)
            if min_score_val is not None
            else None
        )
    except (TypeError, ValueError) as exc:
        return problem_response(400, "Bad Request", str(exc))

    started_at = time.perf_counter()
    cache_hit = False
    cache_key: tuple[Any, ...] | None = None

    if refresh_cache:
        QUERY_CACHE.clear()
    elif uploaded_file is None and query_file:
        sar_dir, optical_dir = get_data_dirs()
        q_dir = sar_dir if direction == "sar_to_optical" else optical_dir
        t_dir = optical_dir if direction == "sar_to_optical" else sar_dir
        q_path = resolve_safe_image_path(q_dir, query_file)
        q_sig = _file_signature(q_path) if q_path is not None else None
        t_kind = "optical" if direction == "sar_to_optical" else "sar"
        m_sig = _file_signature(_index_spec(t_kind)["model_path"])
        t_count = len(list_images(t_dir))
        if q_sig is not None:
            cache_key = (
                direction,
                query_file,
                q_sig,
                k,
                limit,
                min_score,
                tta,
                rerank,
                t_count,
                m_sig,
            )

    try:
        cached_hit = QUERY_CACHE.get(cache_key) if cache_key is not None else None
        if cached_hit is not None:
            query_name, results = cached_hit
            cache_hit = True
        else:
            query_name, results = retrieve_matches(
                query_file=query_file,
                uploaded_file=uploaded_file,
                k=k,
                limit=limit,
                refresh_cache=refresh_cache,
                min_score=min_score,
                tta=tta,
                direction=direction,
                rerank=rerank,
            )
            if cache_key is not None:
                QUERY_CACHE.put(cache_key, (query_name, results))
    except (TypeError, ValueError) as exc:
        _record_query_result(success=False)
        return problem_response(400, "Bad Request", str(exc))
    except FileNotFoundError as exc:
        _record_query_result(success=False)
        return problem_response(404, "Not Found", str(exc))
    except RuntimeError as exc:
        _record_query_result(success=False)
        logger.warning("Retrieval runtime error: %s", exc)
        return problem_response(500, "Internal Server Error", str(exc))
    except Exception:
        _record_query_result(success=False)
        logger.exception("Unexpected retrieval failure")
        return problem_response(500, "Internal Server Error", "Internal server error during retrieval.")

    latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
    _record_query_result(success=True, latency_ms=latency_ms)

    return jsonify({
        "query": query_name,
        "direction": direction,
        "count": len(results),
        "results": results,
        "tta": tta,
        "rerank": rerank,
        "cache_hit": cache_hit,
        "database_connected": True,
        "latency_ms": latency_ms,
    })


def _resolve_encoder_bundle(kind: str) -> tuple[Encoder, Path, str, Any]:
    clean_kind = str(kind or "").strip().lower()
    if clean_kind not in {"sar", "optical"}:
        raise ValueError("kind must be 'sar' or 'optical'.")
    sar_dir, optical_dir = get_data_dirs()
    if sar_dir is None or optical_dir is None:
        raise FileNotFoundError("Dataset directories not found.")
    sar_encoder, optical_encoder = load_models()
    if clean_kind == "sar":
        return sar_encoder, sar_dir, "L", TRANSFORM_SAR
    return optical_encoder, optical_dir, "RGB", TRANSFORM_OPTICAL


@app.route("/api/embeddings/encode", methods=["POST", "OPTIONS"])
def encode_embedding_endpoint():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})

    allowed, retry_after = RATE_LIMITER.is_allowed()
    if not allowed:
        resp = problem_response(
            429,
            "Too Many Requests",
            "Too many requests. Please slow down.",
            retry_after=retry_after,
        )
        resp.headers["Retry-After"] = str(retry_after)
        return resp

    try:
        uploaded_file = request.files.get("file")
        if uploaded_file is not None:
            payload: dict[str, Any] = request.form.to_dict()
        elif request.is_json:
            parsed_json = request.get_json(silent=True)
            if not isinstance(parsed_json, dict):
                raise ValueError("JSON request body must be an object.")
            payload = parsed_json
        else:
            payload = request.form.to_dict()

        kind = str(payload.get("kind", "sar")).strip().lower()
        if kind not in {"sar", "optical"}:
            raise ValueError("kind must be 'sar' or 'optical'.")
        tta = _parse_bool(payload.get("tta", False), "tta")
        filename = payload.get("filename") or payload.get("query_file")
        if uploaded_file is None and not filename:
            raise ValueError("Provide filename or upload an image file.")
        if uploaded_file is not None and not uploaded_file.filename:
            raise ValueError("Uploaded file must have a filename.")
    except (TypeError, ValueError) as exc:
        return problem_response(400, "Bad Request", str(exc))

    started_at = time.perf_counter()
    try:
        encoder, q_dir, mode, transform = _resolve_encoder_bundle(kind)
        query_name, emb = encode_query_image(
            encoder,
            q_dir,
            query_file=filename,
            uploaded_file=uploaded_file,
            tta=tta,
            pil_mode=mode,
            transform=transform,
        )
    except (TypeError, ValueError) as exc:
        return problem_response(400, "Bad Request", str(exc))
    except FileNotFoundError as exc:
        return problem_response(404, "Not Found", str(exc))
    except Exception:
        logger.exception("Embedding encode failed")
        return problem_response(500, "Internal Server Error", "Internal server error during encoding.")

    vec = emb.squeeze(0).detach().cpu()
    latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
    return jsonify({
        "kind": kind,
        "query": query_name,
        "embedding_dimension": int(vec.numel()),
        "l2_norm": round(float(torch.norm(vec).item()), 6),
        "tta": tta,
        "embedding": [round(float(v), 6) for v in vec.tolist()],
        "latency_ms": latency_ms,
    })


@app.route("/api/embeddings/similarity", methods=["POST", "OPTIONS"])
def embedding_similarity_endpoint():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})

    allowed, retry_after = RATE_LIMITER.is_allowed()
    if not allowed:
        resp = problem_response(
            429,
            "Too Many Requests",
            "Too many requests. Please slow down.",
            retry_after=retry_after,
        )
        resp.headers["Retry-After"] = str(retry_after)
        return resp

    try:
        if not request.is_json:
            raise ValueError("Request body must be JSON.")
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            raise ValueError("JSON request body must be an object.")

        source_kind = str(payload.get("source_kind", "sar")).strip().lower()
        target_kind = str(payload.get("target_kind", "optical")).strip().lower()
        source_file = payload.get("source_file") or payload.get("sar_file")
        target_file = payload.get("target_file") or payload.get("optical_file")
        if not isinstance(source_file, str) or not source_file.strip():
            raise ValueError("Provide source_file (or sar_file).")
        if not isinstance(target_file, str) or not target_file.strip():
            raise ValueError("Provide target_file (or optical_file).")
        tta = _parse_bool(payload.get("tta", False), "tta")
    except (TypeError, ValueError) as exc:
        return problem_response(400, "Bad Request", str(exc))

    started_at = time.perf_counter()
    try:
        enc_a, dir_a, mode_a, tfm_a = _resolve_encoder_bundle(source_kind)
        enc_b, dir_b, mode_b, tfm_b = _resolve_encoder_bundle(target_kind)
        name_a, emb_a = encode_query_image(
            enc_a, dir_a, query_file=source_file.strip(), tta=tta, pil_mode=mode_a, transform=tfm_a
        )
        name_b, emb_b = encode_query_image(
            enc_b, dir_b, query_file=target_file.strip(), tta=tta, pil_mode=mode_b, transform=tfm_b
        )
        with torch.inference_mode():
            cosine_sim = float(torch.matmul(emb_a, emb_b.T).item())
            l2_dist = float(torch.norm(emb_a - emb_b, p=2).item())
    except (TypeError, ValueError) as exc:
        return problem_response(400, "Bad Request", str(exc))
    except FileNotFoundError as exc:
        return problem_response(404, "Not Found", str(exc))
    except Exception:
        logger.exception("Pairwise similarity computation failed")
        return problem_response(500, "Internal Server Error", "Internal server error during similarity comparison.")

    latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
    return jsonify({
        "source": {"kind": source_kind, "filename": name_a},
        "target": {"kind": target_kind, "filename": name_b},
        "cosine_similarity": round(cosine_sim, 6),
        "l2_distance": round(l2_dist, 6),
        "match_percent": score_to_percent(cosine_sim),
        "tta": tta,
        "latency_ms": latency_ms,
    })


@app.route("/api/retrieve/batch", methods=["POST", "OPTIONS"])
def retrieve_batch():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})

    allowed, retry_after = RATE_LIMITER.is_allowed()
    if not allowed:
        _record_query_result(success=False, rate_limited=True)
        resp = problem_response(
            429,
            "Too Many Requests",
            "Too many requests. Please slow down.",
            retry_after=retry_after,
        )
        resp.headers["Retry-After"] = str(retry_after)
        return resp

    try:
        if not request.is_json:
            raise ValueError("Request body must be JSON.")
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            raise ValueError("Request JSON body must be an object.")

        queries = payload.get("queries")
        if not isinstance(queries, list) or not queries:
            raise ValueError("queries must be a non-empty list of query image filenames.")

        k = _parse_int(payload.get("k", DEFAULT_TOP_K), "k", min_value=1, max_value=MAX_TOP_K)
        limit = _parse_limit(payload.get("limit", DEFAULT_LIMIT))
        refresh_cache = _parse_bool(payload.get("refresh_cache", False), "refresh_cache")
        tta = _parse_bool(payload.get("tta", False), "tta")
        rerank = _parse_bool(payload.get("rerank", False), "rerank")
        direction = _parse_direction(payload.get("direction"))

        min_score_val = payload.get("min_score")
        min_score = (
            _parse_float(min_score_val, "min_score", min_value=-1.0, max_value=1.0)
            if min_score_val is not None
            else None
        )
    except (TypeError, ValueError) as exc:
        return problem_response(400, "Bad Request", str(exc))

    started_at = time.perf_counter()
    try:
        batch_results = retrieve_matches_batch(
            query_files=queries,
            k=k,
            limit=limit,
            refresh_cache=refresh_cache,
            min_score=min_score,
            tta=tta,
            direction=direction,
            rerank=rerank,
        )
    except (TypeError, ValueError) as exc:
        _record_query_result(success=False)
        return problem_response(400, "Bad Request", str(exc))
    except FileNotFoundError as exc:
        _record_query_result(success=False)
        return problem_response(404, "Not Found", str(exc))
    except Exception as exc:
        _record_query_result(success=False)
        logger.exception("Batch retrieval failed")
        return problem_response(500, "Internal Server Error", str(exc))

    latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
    _record_query_result(success=True, latency_ms=latency_ms, batch_count=len(queries))

    return jsonify({
        "total_queries": len(batch_results),
        "direction": direction,
        "results": batch_results,
        "tta": tta,
        "rerank": rerank,
        "database_connected": True,
        "latency_ms": latency_ms,
    })


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "").strip().lower() in {"1", "true", "yes"}
    app.run(host=host, port=port, debug=debug)
