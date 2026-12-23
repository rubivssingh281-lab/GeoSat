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
    """Stateless HMAC-SHA256 signed bearer token manager with persistent revocation & refresh rotation."""

    def __init__(
        self,
        secret: str | None = None,
        ttl_seconds: int = 3600,
        refresh_ttl_seconds: int = 86400 * 7,
        revocation_store: Any = None,
    ):
        raw_secret = secret or os.environ.get("GEOSAT_AUTH_SECRET") or secrets.token_urlsafe(32)
        self._secret = raw_secret.encode("utf-8")
        self.ttl_seconds = max(60, int(ttl_seconds))
        self.refresh_ttl_seconds = max(300, int(refresh_ttl_seconds))
        self._revocation_store = revocation_store
        self._revoked: dict[str, int] = {}
        self._lock = threading.Lock()

    def issue_token(
        self,
        username: str,
        role: str = "analyst",
        token_version: int = 1,
        token_use: str = "access",
        ttl_override: int | None = None,
    ) -> tuple[str, int]:
        now = int(time.time())
        ttl = self.ttl_seconds if ttl_override is None else max(60, int(ttl_override))
        exp = now + ttl
        jti = secrets.token_urlsafe(16)

        header = {"alg": "HS256", "typ": "JWT"}
        payload = {
            "sub": username,
            "role": role,
            "ver": int(token_version),
            "use": token_use,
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

    def issue_token_pair(
        self,
        username: str,
        role: str = "analyst",
        token_version: int = 1,
    ) -> dict[str, Any]:
        access_token, access_exp = self.issue_token(
            username,
            role=role,
            token_version=token_version,
            token_use="access",
            ttl_override=self.ttl_seconds,
        )
        refresh_token, refresh_exp = self.issue_token(
            username,
            role=role,
            token_version=token_version,
            token_use="refresh",
            ttl_override=self.refresh_ttl_seconds,
        )
        return {
            "access_token": access_token,
            "expires_in": self.ttl_seconds,
            "expires_at": access_exp,
            "refresh_token": refresh_token,
            "refresh_expires_in": self.refresh_ttl_seconds,
            "refresh_expires_at": refresh_exp,
        }

    def verify_token(self, token: str, expected_use: str = "access") -> dict[str, Any]:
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

        token_use = payload.get("use", "access")
        if expected_use and token_use != expected_use:
            raise TokenError(f"Expected {expected_use} token.")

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
        if self._revocation_store is not None:
            self._revocation_store.revoke_jti(jti, exp)

    def is_revoked(self, jti: str) -> bool:
        now = int(time.time())
        with self._lock:
            self._prune_expired_locked(now)
            if jti in self._revoked:
                return True
        if self._revocation_store is not None:
            return bool(self._revocation_store.is_jti_revoked(jti))
        return False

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
                        token_version INTEGER NOT NULL DEFAULT 1,
                        created_at REAL NOT NULL
                    )
                    """
                )
                cols = {
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(users)").fetchall()
                }
                if "token_version" not in cols:
                    conn.execute(
                        "ALTER TABLE users ADD COLUMN token_version INTEGER NOT NULL DEFAULT 1"
                    )

                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS revoked_tokens (
                        jti TEXT PRIMARY KEY,
                        exp INTEGER NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS api_keys (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id INTEGER NOT NULL,
                        key_prefix TEXT NOT NULL UNIQUE,
                        key_hash TEXT NOT NULL,
                        label TEXT NOT NULL DEFAULT 'default',
                        scopes TEXT NOT NULL DEFAULT 'read,retrieve',
                        is_revoked INTEGER NOT NULL DEFAULT 0,
                        created_at REAL NOT NULL,
                        last_used_at REAL,
                        FOREIGN KEY (user_id) REFERENCES users(id)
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
                        INSERT INTO users (username, password_hash, role, is_active, token_version, created_at)
                        VALUES (?, ?, ?, 1, 1, ?)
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
            "token_version": 1,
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
                SELECT id, username, password_hash, role, is_active, token_version, created_at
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
            "token_version": int(row["token_version"]),
            "created_at": row["created_at"],
        }

    def get_user(self, username: str) -> dict[str, Any] | None:
        self.ensure_initialized()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, username, role, is_active, token_version, created_at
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
            "token_version": int(row["token_version"]),
            "created_at": row["created_at"],
        }

    def change_password(self, username: str, current_password: str, new_password: str) -> int:
        """Rotate password and increment token_version to invalidate all prior sessions."""
        if not isinstance(current_password, str) or not current_password:
            raise ValueError("Current password is required.")
        validate_password_strength(new_password)
        if hmac.compare_digest(current_password.encode("utf-8"), new_password.encode("utf-8")):
            raise ValueError("New password must differ from the current password.")

        user = self.authenticate_user(username, current_password)
        if user is None:
            raise TokenError("Current password is incorrect.")

        new_hash = hash_password(new_password)
        new_version = int(user["token_version"]) + 1
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    UPDATE users
                    SET password_hash = ?, token_version = ?
                    WHERE id = ?
                    """,
                    (new_hash, new_version, user["id"]),
                )
                conn.commit()
        return new_version

    def list_users(self) -> list[dict[str, Any]]:
        self.ensure_initialized()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, username, role, is_active, token_version, created_at
                FROM users
                ORDER BY id ASC
                """
            ).fetchall()
        return [
            {
                "id": row["id"],
                "username": row["username"],
                "role": row["role"],
                "is_active": bool(row["is_active"]),
                "token_version": int(row["token_version"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def update_user(
        self,
        username: str,
        *,
        role: str | None = None,
        is_active: bool | None = None,
    ) -> dict[str, Any] | None:
        if role is not None and role not in VALID_ROLES:
            raise ValueError(f"Role must be one of {sorted(VALID_ROLES)}.")

        self.ensure_initialized()
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    """
                    SELECT id, username, role, is_active, token_version, created_at
                    FROM users
                    WHERE username = ? COLLATE NOCASE
                    """,
                    (username,),
                ).fetchone()
                if row is None:
                    return None

                next_role = role if role is not None else row["role"]
                next_active = int(is_active) if is_active is not None else int(row["is_active"])
                next_version = int(row["token_version"]) + 1

                conn.execute(
                    """
                    UPDATE users
                    SET role = ?, is_active = ?, token_version = ?
                    WHERE id = ?
                    """,
                    (next_role, next_active, next_version, row["id"]),
                )
                conn.commit()

        return {
            "id": row["id"],
            "username": row["username"],
            "role": next_role,
            "is_active": bool(next_active),
            "token_version": next_version,
            "created_at": row["created_at"],
        }

    def revoke_jti(self, jti: str, exp: int) -> None:
        self.ensure_initialized()
        now = int(time.time())
        with self._lock:
            with self._connect() as conn:
                conn.execute("DELETE FROM revoked_tokens WHERE exp <= ?", (now,))
                conn.execute(
                    "INSERT OR REPLACE INTO revoked_tokens (jti, exp) VALUES (?, ?)",
                    (jti, int(exp)),
                )
                conn.commit()

    def is_jti_revoked(self, jti: str) -> bool:
        self.ensure_initialized()
        now = int(time.time())
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT exp FROM revoked_tokens WHERE jti = ?",
                    (jti,),
                ).fetchone()
        if row is None:
            return False
        return int(row["exp"]) > now

    def create_api_key(
        self,
        username: str,
        label: str = "default",
        scopes: tuple[str, ...] = ("read", "retrieve"),
    ) -> tuple[str, dict[str, Any]]:
        clean_label = (label or "default").strip()[:64] or "default"
        user = self.get_user(username)
        if user is None:
            raise TokenError("User account not found or inactive.")

        prefix = f"gsat_{secrets.token_hex(4)}"
        raw_secret = secrets.token_urlsafe(24)
        raw_key = f"{prefix}.{raw_secret}"
        key_hash = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
        scopes_str = ",".join(sorted({s.strip().lower() for s in scopes if s.strip()})) or "read,retrieve"
        created_at = time.time()

        self.ensure_initialized()
        with self._lock:
            with self._connect() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO api_keys (user_id, key_prefix, key_hash, label, scopes, is_revoked, created_at)
                    VALUES (?, ?, ?, ?, ?, 0, ?)
                    """,
                    (user["id"], prefix, key_hash, clean_label, scopes_str, created_at),
                )
                conn.commit()
                key_id = cursor.lastrowid

        return raw_key, {
            "id": key_id,
            "key_prefix": prefix,
            "label": clean_label,
            "scopes": scopes_str.split(","),
            "created_at": created_at,
        }

    def list_api_keys(self, username: str) -> list[dict[str, Any]]:
        user = self.get_user(username)
        if user is None:
            return []
        self.ensure_initialized()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, key_prefix, label, scopes, is_revoked, created_at, last_used_at
                FROM api_keys
                WHERE user_id = ?
                ORDER BY id DESC
                """,
                (user["id"],),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "key_prefix": row["key_prefix"],
                "label": row["label"],
                "scopes": row["scopes"].split(",") if row["scopes"] else [],
                "is_revoked": bool(row["is_revoked"]),
                "created_at": row["created_at"],
                "last_used_at": row["last_used_at"],
            }
            for row in rows
        ]

    def revoke_api_key(self, username: str, key_id: int) -> bool:
        user = self.get_user(username)
        if user is None:
            return False
        self.ensure_initialized()
        with self._lock:
            with self._connect() as conn:
                cursor = conn.execute(
                    """
                    UPDATE api_keys
                    SET is_revoked = 1
                    WHERE id = ? AND user_id = ? AND is_revoked = 0
                    """,
                    (int(key_id), user["id"]),
                )
                conn.commit()
                return cursor.rowcount > 0

    def verify_api_key(self, raw_key: str) -> dict[str, Any]:
        if not raw_key or not isinstance(raw_key, str) or "." not in raw_key:
            raise TokenError("Invalid API key format.")
        prefix = raw_key.split(".", 1)[0].strip()
        if not prefix.startswith("gsat_"):
            raise TokenError("Invalid API key prefix.")

        self.ensure_initialized()
        candidate_hash = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    """
                    SELECT k.id, k.key_prefix, k.key_hash, k.scopes, k.is_revoked,
                           u.username, u.role, u.is_active, u.token_version
                    FROM api_keys k
                    JOIN users u ON u.id = k.user_id
                    WHERE k.key_prefix = ?
                    """,
                    (prefix,),
                ).fetchone()
                if row is None or row["is_revoked"] or not row["is_active"]:
                    raise TokenError("API key is invalid or revoked.")
                if not hmac.compare_digest(candidate_hash, row["key_hash"]):
                    raise TokenError("Invalid API key.")
                conn.execute(
                    "UPDATE api_keys SET last_used_at = ? WHERE id = ?",
                    (time.time(), row["id"]),
                )
                conn.commit()

        return {
            "sub": row["username"],
            "role": row["role"],
            "ver": int(row["token_version"]),
            "auth_method": "api_key",
            "key_prefix": row["key_prefix"],
            "scopes": row["scopes"].split(",") if row["scopes"] else [],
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

    def recent(
        self,
        limit: int = 50,
        event: str | None = None,
        username: str | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._events)
        if event:
            event_clean = event.strip().upper()
            items = [item for item in items if item["event"].upper() == event_clean]
        if username:
            user_clean = username.strip().lower()
            items = [item for item in items if item["username"].lower() == user_clean]
        return items[-max(1, limit) :][::-1]
