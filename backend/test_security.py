import io
from pathlib import Path
import pytest

import flask_backend as backend
from auth import (
    TokenError,
    TokenManager,
    UserStore,
    hash_password,
    verify_password,
)
from flask_backend import (
    app,
    get_data_dirs,
    resolve_safe_image_path,
    validate_image_magic_bytes,
    SlidingWindowRateLimiter,
    RATE_LIMITER,
)
from test_retrieval import safe_torch_load


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_path_traversal_protection():
    sar_dir, optical_dir = get_data_dirs()
    target_dir = optical_dir or sar_dir
    assert target_dir is not None

    # Test path traversal attempts
    assert resolve_safe_image_path(target_dir, "../../../etc/passwd") is None
    assert resolve_safe_image_path(target_dir, "..\\..\\windows\\win.ini") is None
    assert resolve_safe_image_path(target_dir, "test\x00.png") is None
    assert resolve_safe_image_path(target_dir, "subdir/image.png") is None


def test_path_traversal_api_rejection(client):
    res = client.get("/api/image/optical/..%2f..%2fsecret.txt")
    assert res.status_code == 404
    data = res.get_json()
    assert data["title"] == "Not Found"
    assert "error" in data


def test_magic_byte_validation():
    # Valid headers
    valid_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
    valid_jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01"
    valid_bmp = b"BM\x36\x00\x00\x00\x00\x00\x00\x00"

    assert validate_image_magic_bytes(valid_png) is True
    assert validate_image_magic_bytes(valid_jpeg) is True
    assert validate_image_magic_bytes(valid_bmp) is True

    # Invalid / spoofed header
    spoofed_text = b"<html><script>alert(1)</script></html>"
    assert validate_image_magic_bytes(spoofed_text) is False


def test_spoofed_image_upload_rejected_by_api(client):
    data = {
        "file": (io.BytesIO(b"fake text content not an image"), "payload.png"),
        "k": "6",
    }
    res = client.post("/api/retrieve", data=data, content_type="multipart/form-data")
    assert res.status_code == 400
    json_data = res.get_json()
    assert "magic byte signature" in json_data["error"]
    assert json_data["status"] == 400


def test_sliding_window_rate_limiter_unit():
    limiter = SlidingWindowRateLimiter(requests_per_minute=2, window_seconds=60.0)

    # 1st request allowed
    allowed, retry_after = limiter.is_allowed("192.168.1.100")
    assert allowed is True
    assert retry_after == 0

    # 2nd request allowed
    allowed, retry_after = limiter.is_allowed("192.168.1.100")
    assert allowed is True

    # 3rd request blocked
    allowed, retry_after = limiter.is_allowed("192.168.1.100")
    assert allowed is False
    assert retry_after >= 1

    # Different client IP is still allowed
    allowed_other, _ = limiter.is_allowed("192.168.1.101")
    assert allowed_other is True


def test_rate_limiter_triggers_429_on_api(client):
    old_limit = RATE_LIMITER.requests_per_minute
    RATE_LIMITER.requests_per_minute = 1
    RATE_LIMITER.reset()

    try:
        # First request (will trigger 400 due to missing query, but passes rate check)
        res1 = client.post("/api/retrieve", json={})
        assert res1.status_code == 400

        # Second rapid request exceeds rate limit of 1/minute
        res2 = client.post("/api/retrieve", json={})
        assert res2.status_code == 429
        assert "Retry-After" in res2.headers
        data = res2.get_json()
        assert data["status"] == 429
        assert "Too many requests" in data["error"]
        assert "retry_after" in data
    finally:
        RATE_LIMITER.requests_per_minute = old_limit
        RATE_LIMITER.reset()


def test_security_headers_present(client):
    res = client.get("/api/health")
    assert res.status_code == 200

    headers = res.headers
    assert headers.get("X-Content-Type-Options") == "nosniff"
    assert headers.get("X-Frame-Options") == "DENY"
    assert headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
    assert "default-src 'self'" in headers.get("Content-Security-Policy", "")
    assert "camera=()" in headers.get("Permissions-Policy", "")
    assert "X-Request-ID" in headers
    assert len(headers["X-Request-ID"]) > 0


def test_rfc9457_error_details_format(client):
    res = client.get("/api/images/unsupported_kind")
    assert res.status_code == 400
    assert "application/problem+json" in res.headers.get("Content-Type", "")

    data = res.get_json()
    assert data["type"] == "about:blank"
    assert data["title"] == "Bad Request"
    assert data["status"] == 400
    assert "kind must be 'sar' or 'optical'" in data["detail"]
    assert data["instance"] == "/api/images/unsupported_kind"
    assert "request_id" in data
    assert "error" in data


def test_safe_torch_load_weights_only(monkeypatch):
    calls = []
    import torch

    orig_load = torch.load

    def mocked_load(*args, **kwargs):
        calls.append(kwargs)
        return orig_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", mocked_load)

    # Invoke safe_torch_load on an existing torch file
    weights_path = Path(__file__).resolve().parent / "saved_model" / "optical_embeddings.pt"
    if weights_path.exists():
        safe_torch_load(weights_path, map_location="cpu")
        assert len(calls) > 0
        assert calls[-1].get("weights_only") is True


@pytest.fixture
def isolated_auth(tmp_path, monkeypatch):
    store = UserStore(tmp_path / "test_auth.db")
    tokens = TokenManager(
        secret="unit-test-secret-key-32bytes-minimum",
        ttl_seconds=600,
        refresh_ttl_seconds=3600,
        revocation_store=store,
    )
    monkeypatch.setattr(backend, "USER_STORE", store)
    monkeypatch.setattr(backend, "TOKEN_MANAGER", tokens)
    backend.LOGIN_TRACKER.reset()
    backend.RATE_LIMITER.reset()
    return store, tokens


def test_scrypt_password_hashing_and_verification():
    pw = "GeoSatPass2026!"
    h1 = hash_password(pw)
    h2 = hash_password(pw)

    assert h1.startswith("scrypt$")
    assert h1 != h2  # unique CSPRNG salt per hash
    assert verify_password(pw, h1) is True
    assert verify_password("WrongPass2026!", h1) is False
    assert verify_password(pw, "malformed-hash") is False


def test_token_signing_tamper_detection_and_revocation():
    tm = TokenManager(secret="test-signing-secret", ttl_seconds=300)
    token, exp = tm.issue_token("analyst_01", role="analyst")
    claims = tm.verify_token(token)
    assert claims["sub"] == "analyst_01"
    assert claims["role"] == "analyst"

    # Tampered signature must fail
    header, payload, sig = token.split(".")
    tampered = f"{header}.{payload}.{'A' * len(sig)}"
    with pytest.raises(TokenError):
        tm.verify_token(tampered)

    # Revoked token must fail
    tm.revoke_token(claims["jti"], exp)
    with pytest.raises(TokenError, match="revoked"):
        tm.verify_token(token)


def test_auth_register_login_me_and_logout_flow(client, isolated_auth):
    # Reject weak password and SQLi username
    weak = client.post("/api/auth/register", json={"username": "analyst_01", "password": "short"})
    assert weak.status_code == 400

    sqli = client.post(
        "/api/auth/register",
        json={"username": "admin' OR '1'='1", "password": "ValidPassword1"},
    )
    assert sqli.status_code == 400

    # Valid registration
    reg = client.post(
        "/api/auth/register",
        json={"username": "analyst_01", "password": "ValidPassword1"},
    )
    assert reg.status_code == 201
    assert "no-store" in reg.headers.get("Cache-Control", "")
    reg_data = reg.get_json()
    assert reg_data["user"]["username"] == "analyst_01"
    assert reg_data["user"]["role"] == "analyst"
    token = reg_data["access_token"]

    # Duplicate username rejected with 409
    dup = client.post(
        "/api/auth/register",
        json={"username": "analyst_01", "password": "ValidPassword1"},
    )
    assert dup.status_code == 409

    # /api/auth/me succeeds with Bearer token
    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.get_json()["username"] == "analyst_01"

    # Logout revokes token
    out = client.post("/api/auth/logout", headers={"Authorization": f"Bearer {token}"})
    assert out.status_code == 200

    me_after = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me_after.status_code == 401


def test_login_brute_force_lockout_and_rbac_protection(client, isolated_auth):
    store, tokens = isolated_auth
    store.register_user("analyst_02", "StrongPass99", role="analyst")
    store.register_user("sec_admin", "AdminPass99!", role="admin")

    # 5 failed login attempts trigger temporary lockout (429 + Retry-After)
    for idx in range(5):
        res = client.post(
            "/api/auth/login",
            json={"username": "analyst_02", "password": "WrongPassword1"},
        )
        if idx < 4:
            assert res.status_code == 401
        else:
            assert res.status_code == 429
            assert "Retry-After" in res.headers

    # Even valid password is blocked while locked out
    locked = client.post(
        "/api/auth/login",
        json={"username": "analyst_02", "password": "StrongPass99"},
    )
    assert locked.status_code == 429

    # Protected cache invalidation requires authentication
    unauth_inv = client.post("/api/cache/invalidate", json={})
    assert unauth_inv.status_code == 401
    assert "application/problem+json" in unauth_inv.headers.get("Content-Type", "")

    analyst_token, _ = tokens.issue_token("analyst_02", role="analyst")
    auth_inv = client.post(
        "/api/cache/invalidate",
        headers={"Authorization": f"Bearer {analyst_token}"},
        json={},
    )
    assert auth_inv.status_code == 200

    # Admin audit log denies analyst (403) and allows admin (200)
    forbidden = client.get(
        "/api/auth/audit",
        headers={"Authorization": f"Bearer {analyst_token}"},
    )
    assert forbidden.status_code == 403

    admin_token, _ = tokens.issue_token("sec_admin", role="admin")
    allowed = client.get(
        "/api/auth/audit",
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    assert allowed.status_code == 200
    assert allowed.get_json()["count"] >= 1


def test_persistent_revocation_and_token_use_isolation(tmp_path):
    store = UserStore(tmp_path / "persistent_revocation.db")
    tm1 = TokenManager(
        secret="persistent-secret-key-32bytes-min",
        ttl_seconds=300,
        refresh_ttl_seconds=3600,
        revocation_store=store,
    )
    pair = tm1.issue_token_pair("ops_user", role="analyst", token_version=1)

    # Access tokens cannot be verified as refresh tokens and vice versa
    with pytest.raises(TokenError, match="Expected access token"):
        tm1.verify_token(pair["refresh_token"], expected_use="access")
    with pytest.raises(TokenError, match="Expected refresh token"):
        tm1.verify_token(pair["access_token"], expected_use="refresh")

    claims = tm1.verify_token(pair["access_token"], expected_use="access")
    tm1.revoke_token(claims["jti"], int(claims["exp"]))

    # New TokenManager instance backed by the same SQLite store still rejects the revoked JTI
    tm2 = TokenManager(
        secret="persistent-secret-key-32bytes-min",
        ttl_seconds=300,
        refresh_ttl_seconds=3600,
        revocation_store=store,
    )
    with pytest.raises(TokenError, match="revoked"):
        tm2.verify_token(pair["access_token"], expected_use="access")


def test_refresh_token_rotation_and_reuse_rejection(client, isolated_auth):
    reg = client.post(
        "/api/auth/register",
        json={"username": "rotator_01", "password": "ValidPassword1"},
    )
    assert reg.status_code == 201
    reg_data = reg.get_json()
    refresh_1 = reg_data["refresh_token"]
    assert refresh_1

    # Access token cannot be used on /api/auth/refresh
    wrong_use = client.post(
        "/api/auth/refresh",
        json={"refresh_token": reg_data["access_token"]},
    )
    assert wrong_use.status_code == 401

    # Valid rotation issues a new pair and revokes the used refresh token
    refreshed = client.post("/api/auth/refresh", json={"refresh_token": refresh_1})
    assert refreshed.status_code == 200
    ref_data = refreshed.get_json()
    assert ref_data["access_token"]
    assert ref_data["refresh_token"] != refresh_1

    # Reusing the already-rotated refresh token must fail
    reused = client.post("/api/auth/refresh", json={"refresh_token": refresh_1})
    assert reused.status_code == 401

    # Rotated access token authenticates cleanly
    me = client.get(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {ref_data['access_token']}"},
    )
    assert me.status_code == 200
    assert me.get_json()["username"] == "rotator_01"


def test_password_rotation_invalidates_prior_tokens(client, isolated_auth):
    reg = client.post(
        "/api/auth/register",
        json={"username": "pw_user", "password": "InitialPass99"},
    )
    assert reg.status_code == 201
    reg_data = reg.get_json()
    old_access = reg_data["access_token"]
    old_refresh = reg_data["refresh_token"]

    bad_cur = client.post(
        "/api/auth/password",
        headers={"Authorization": f"Bearer {old_access}"},
        json={"current_password": "WrongPassword1", "new_password": "RotatedPass99"},
    )
    assert bad_cur.status_code == 401

    weak_new = client.post(
        "/api/auth/password",
        headers={"Authorization": f"Bearer {old_access}"},
        json={"current_password": "InitialPass99", "new_password": "weak"},
    )
    assert weak_new.status_code == 400

    ok = client.post(
        "/api/auth/password",
        headers={"Authorization": f"Bearer {old_access}"},
        json={"current_password": "InitialPass99", "new_password": "RotatedPass99"},
    )
    assert ok.status_code == 200
    assert ok.get_json()["token_version"] == 2

    # Prior access and refresh tokens are invalidated via token_version bump
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {old_access}"}).status_code == 401
    assert client.post("/api/auth/refresh", json={"refresh_token": old_refresh}).status_code == 401

    # Logging in with the updated password issues valid tokens
    login = client.post(
        "/api/auth/login",
        json={"username": "pw_user", "password": "RotatedPass99"},
    )
    assert login.status_code == 200
    new_access = login.get_json()["access_token"]
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {new_access}"}).status_code == 200


def test_api_key_lifecycle_and_authentication(client, isolated_auth):
    reg = client.post(
        "/api/auth/register",
        json={"username": "svc_analyst", "password": "ServicePass99"},
    )
    assert reg.status_code == 201
    bearer = reg.get_json()["access_token"]

    created = client.post(
        "/api/auth/keys",
        headers={"Authorization": f"Bearer {bearer}"},
        json={"label": "ci-ingest", "scopes": ["read", "retrieve"]},
    )
    assert created.status_code == 201
    key_payload = created.get_json()
    raw_key = key_payload["api_key"]
    key_id = key_payload["key"]["id"]
    assert raw_key.startswith("gsat_")

    listing = client.get("/api/auth/keys", headers={"Authorization": f"Bearer {bearer}"})
    assert listing.status_code == 200
    keys = listing.get_json()["keys"]
    assert len(keys) == 1
    assert keys[0]["label"] == "ci-ingest"
    assert "key_hash" not in keys[0]

    # Authenticate with X-API-Key
    me_key = client.get("/api/auth/me", headers={"X-API-Key": raw_key})
    assert me_key.status_code == 200
    me_data = me_key.get_json()
    assert me_data["username"] == "svc_analyst"
    assert me_data["auth_method"] == "api_key"
    assert me_data["scopes"] == ["read", "retrieve"]

    # Revoke key and confirm rejection
    revoked = client.delete(
        f"/api/auth/keys/{key_id}",
        headers={"Authorization": f"Bearer {bearer}"},
    )
    assert revoked.status_code == 200
    assert client.get("/api/auth/me", headers={"X-API-Key": raw_key}).status_code == 401


def test_admin_user_rbac_and_audit_filtering(client, isolated_auth):
    store, tokens = isolated_auth
    store.register_user("rbac_admin", "AdminPass99!", role="admin")
    analyst_reg = client.post(
        "/api/auth/register",
        json={"username": "field_user", "password": "FieldPass99!"},
    )
    analyst_token = analyst_reg.get_json()["access_token"]
    admin_token, _ = tokens.issue_token("rbac_admin", role="admin")

    # Non-admin denied access to user management
    assert client.get("/api/auth/users", headers={"Authorization": f"Bearer {analyst_token}"}).status_code == 403
    assert client.patch(
        "/api/auth/users/field_user",
        headers={"Authorization": f"Bearer {analyst_token}"},
        json={"role": "admin"},
    ).status_code == 403

    # Admin lists users without exposing password hashes
    users_res = client.get("/api/auth/users", headers={"Authorization": f"Bearer {admin_token}"})
    assert users_res.status_code == 200
    assert users_res.get_json()["count"] >= 2
    assert all("password_hash" not in u for u in users_res.get_json()["users"])

    # Admin cannot deactivate self
    self_deact = client.patch(
        "/api/auth/users/rbac_admin",
        headers={"Authorization": f"Bearer {admin_token}"},
        json={"is_active": False},
    )
    assert self_deact.status_code == 400

    # Promoting field_user bumps token_version, invalidating older analyst token
    promoted = client.patch(
        "/api/auth/users/field_user",
        headers={"Authorization": f"Bearer {admin_token}"},
        json={"role": "admin"},
    )
    assert promoted.status_code == 200
    assert promoted.get_json()["user"]["role"] == "admin"
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {analyst_token}"}).status_code == 401

    # Deactivating account rejects login
    deact = client.patch(
        "/api/auth/users/field_user",
        headers={"Authorization": f"Bearer {admin_token}"},
        json={"is_active": False},
    )
    assert deact.status_code == 200
    blocked_login = client.post(
        "/api/auth/login",
        json={"username": "field_user", "password": "FieldPass99!"},
    )
    assert blocked_login.status_code == 401

    # Audit filter by event and username
    audit = client.get(
        "/api/auth/audit?event=USER_UPDATED&username=rbac_admin",
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    assert audit.status_code == 200
    audit_events = audit.get_json()["events"]
    assert len(audit_events) >= 2
    assert all(e["event"] == "USER_UPDATED" and e["username"] == "rbac_admin" for e in audit_events)
