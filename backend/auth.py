from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import sqlite3
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

logger = logging.getLogger("geosat.auth")

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_AUTH_DB_PATH = PROJECT_DIR / "data" / "geosat_auth.db"

USERNAME_PATTERN = re.compile(r"^[a-zA-Z0-9_.-]{3,32}$")
VALID_ROLES = frozenset({"analyst", "admin"})

SCRYPT_N = 16384
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32


class UserExistsError(ValueError):
    """Raised when attempting to register a username that already exists."""


class TokenError(ValueError):
    """Raised when a bearer token is invalid, expired, or revoked."""


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + padding)


def validate_username(username: Any) -> str:
    if not isinstance(username, str):
        raise ValueError("Username must be a string.")
    cleaned = username.strip()
    if not USERNAME_PATTERN.fullmatch(cleaned):
        raise ValueError(
            "Username must be 3-32 characters using letters, numbers, '.', '_', or '-'."
        )
    return cleaned


def validate_password_strength(password: Any) -> str:
    if not isinstance(password, str):
        raise ValueError("Password must be a string.")
    if len(password) < 8 or len(password) > 128:
        raise ValueError("Password must be between 8 and 128 characters.")
    has_letter = any(ch.isalpha() for ch in password)
    has_digit = any(ch.isdigit() for ch in password)
    if not (has_letter and has_digit):
        raise ValueError("Password must contain at least one letter and one digit.")
    return password


def hash_password(password: str) -> str:
    """Hash password using memory-hard scrypt with a 16-byte CSPRNG salt."""
    salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=SCRYPT_DKLEN,
    )
    return (
        f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}$"
        f"{_b64url_encode(salt)}${_b64url_encode(derived)}"
    )


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify password against stored scrypt hash in constant time."""
    if not password or not stored_hash:
        return False
    try:
        parts = stored_hash.split("$")
        if len(parts) != 6 or parts[0] != "scrypt":
            return False
        n_val, r_val, p_val = int(parts[1]), int(parts[2]), int(parts[3])
        salt = _b64url_decode(parts[4])
        expected = _b64url_decode(parts[5])
        candidate = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n_val,
            r=r_val,
            p=p_val,
            dklen=len(expected),
        )
        return hmac.compare_digest(candidate, expected)
    except Exception:
        return False


class TokenManager:
    """Stateless HMAC-SHA256 signed bearer token manager with server-side revocation."""

    def __init__(self, secret: str | None = None, ttl_seconds: int = 3600):
        raw_secret = secret or os.environ.get("GEOSAT_AUTH_SECRET") or secrets.token_urlsafe(32)
        self._secret = raw_secret.encode("utf-8")
        self.ttl_seconds = max(60, int(ttl_seconds))
        self._revoked: dict[str, int] = {}
        self._lock = threading.Lock()

    def issue_token(self, username: str, role: str = "analyst") -> tuple[str, int]:
        now = int(time.time())
        exp = now + self.ttl_seconds
        jti = secrets.token_urlsafe(16)

        header = {"alg": "HS256", "typ": "JWT"}
        payload = {
            "sub": username,
            "role": role,
            "jti": jti,
            "iat": now,
            "exp": exp,
        }
        header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
        payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        sig = hmac.new(self._secret, signing_input, hashlib.sha256).digest()
        token = f"{header_b64}.{payload_b64}.{_b64url_encode(sig)}"
        return token, exp

    def verify_token(self, token: str) -> dict[str, Any]:
        if not token or not isinstance(token, str):
            raise TokenError("Missing bearer token.")

        parts = token.split(".")
        if len(parts) != 3:
            raise TokenError("Malformed bearer token.")

        header_b64, payload_b64, sig_b64 = parts
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = hmac.new(self._secret, signing_input, hashlib.sha256).digest()

        try:
            provided_sig = _b64url_decode(sig_b64)
        except Exception as exc:
            raise TokenError("Invalid token signature encoding.") from exc

        if not hmac.compare_digest(provided_sig, expected_sig):
            raise TokenError("Invalid token signature.")

        try:
            payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        except Exception as exc:
            raise TokenError("Invalid token payload.") from exc

        now = int(time.time())
        exp = int(payload.get("exp", 0))
        if exp <= now:
            raise TokenError("Token has expired.")

        jti = payload.get("jti")
        if not jti or self.is_revoked(jti):
            raise TokenError("Token has been revoked.")

        return payload

    def revoke_token(self, jti: str, exp: int) -> None:
        now = int(time.time())
        with self._lock:
            self._prune_expired_locked(now)
            self._revoked[jti] = exp

    def is_revoked(self, jti: str) -> bool:
        now = int(time.time())
        with self._lock:
            self._prune_expired_locked(now)
            return jti in self._revoked

    def _prune_expired_locked(self, now: int) -> None:
        expired = [key for key, exp in self._revoked.items() if exp <= now]
        for key in expired:
            del self._revoked[key]


class LoginAttemptTracker:
    """Tracks failed login attempts per (username, ip) and enforces temporary lockouts."""

    def __init__(
        self,
        max_attempts: int = 5,
        window_seconds: float = 300.0,
        lockout_seconds: float = 300.0,
    ):
        self.max_attempts = max(1, int(max_attempts))
        self.window_seconds = float(window_seconds)
        self.lockout_seconds = float(lockout_seconds)
        self._failures: dict[str, deque[float]] = {}
        self._locked_until: dict[str, float] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _key(username: str, client_ip: str) -> str:
        return f"{username.lower()}@{client_ip}"

    def check_allowed(self, username: str, client_ip: str) -> tuple[bool, int]:
        key = self._key(username, client_ip)
        now = time.monotonic()
        with self._lock:
            locked_until = self._locked_until.get(key)
            if locked_until is not None:
                if now < locked_until:
                    return False, max(1, int(locked_until - now + 0.5))
                del self._locked_until[key]
                self._failures.pop(key, None)
            return True, 0

    def record_failure(self, username: str, client_ip: str) -> tuple[bool, int]:
        """Record a failed attempt; returns (is_now_locked, retry_after_seconds)."""
        key = self._key(username, client_ip)
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._failures.setdefault(key, deque())
            while q and q[0] <= cutoff:
                q.popleft()
            q.append(now)
            if len(q) >= self.max_attempts:
                self._locked_until[key] = now + self.lockout_seconds
                return True, max(1, int(self.lockout_seconds))
            return False, 0

    def record_success(self, username: str, client_ip: str) -> None:
        key = self._key(username, client_ip)
        with self._lock:
            self._failures.pop(key, None)
            self._locked_until.pop(key, None)

    def reset(self) -> None:
        with self._lock:
            self._failures.clear()
            self._locked_until.clear()


class UserStore:
    """Thread-safe SQLite-backed user store with parameterized queries."""

    def __init__(self, db_path: Path | str = DEFAULT_AUTH_DB_PATH):
        self.db_path = Path(db_path)
        self._lock = threading.Lock()
        self._initialized = False

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def ensure_initialized(self) -> None:
        if self._initialized:
            return
        with self._lock:
            if self._initialized:
                return
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                        password_hash TEXT NOT NULL,
                        role TEXT NOT NULL DEFAULT 'analyst',
                        is_active INTEGER NOT NULL DEFAULT 1,
                        created_at REAL NOT NULL
                    )
                    """
                )
                conn.commit()
            self._initialized = True

    def register_user(
        self,
        username: str,
        password: str,
        role: str = "analyst",
    ) -> dict[str, Any]:
        clean_user = validate_username(username)
        validate_password_strength(password)
        if role not in VALID_ROLES:
            raise ValueError(f"Role must be one of {sorted(VALID_ROLES)}.")

        self.ensure_initialized()
        pw_hash = hash_password(password)
        created_at = time.time()

        with self._lock:
            with self._connect() as conn:
                try:
                    cursor = conn.execute(
                        """
                        INSERT INTO users (username, password_hash, role, is_active, created_at)
                        VALUES (?, ?, ?, 1, ?)
                        """,
                        (clean_user, pw_hash, role, created_at),
                    )
                    conn.commit()
                    user_id = cursor.lastrowid
                except sqlite3.IntegrityError as exc:
                    raise UserExistsError(f"Username '{clean_user}' is already registered.") from exc

        return {
            "id": user_id,
            "username": clean_user,
            "role": role,
            "created_at": created_at,
        }

    def authenticate_user(self, username: str, password: str) -> dict[str, Any] | None:
        if not isinstance(username, str) or not isinstance(password, str):
            return None
        clean_user = username.strip()
        if not clean_user or not password:
            return None

        self.ensure_initialized()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, username, password_hash, role, is_active, created_at
                FROM users
                WHERE username = ? COLLATE NOCASE
                """,
                (clean_user,),
            ).fetchone()

        if row is None or not row["is_active"]:
            # Mitigate user-enumeration timing side-channel by running dummy scrypt verify
            verify_password(password, hash_password("DummyTimingGuard123"))
            return None

        if not verify_password(password, row["password_hash"]):
            return None

        return {
            "id": row["id"],
            "username": row["username"],
            "role": row["role"],
            "created_at": row["created_at"],
        }

    def get_user(self, username: str) -> dict[str, Any] | None:
        self.ensure_initialized()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, username, role, is_active, created_at
                FROM users
                WHERE username = ? COLLATE NOCASE
                """,
                (username,),
            ).fetchone()
        if row is None or not row["is_active"]:
            return None
        return {
            "id": row["id"],
            "username": row["username"],
            "role": row["role"],
            "created_at": row["created_at"],
        }


class SecurityAuditLog:
    """In-memory ring buffer + structured logger for authentication & security events."""

    def __init__(self, maxlen: int = 200):
        self._events: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def record(
        self,
        event: str,
        username: str | None = None,
        client_ip: str | None = None,
        request_id: str | None = None,
        detail: str | None = None,
    ) -> None:
        entry = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "event": event,
            "username": username or "-",
            "client_ip": client_ip or "-",
            "request_id": request_id or "-",
            "detail": detail or "",
        }
        with self._lock:
            self._events.append(entry)
        logger.info(
            "security_audit event=%s user=%s ip=%s request_id=%s detail=%s",
            entry["event"],
            entry["username"],
            entry["client_ip"],
            entry["request_id"],
            entry["detail"],
        )

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._events)
        return items[-max(1, limit) :][::-1]
