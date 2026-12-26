from __future__ import annotations

import re
from pathlib import Path

from flask_backend import app

REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = REPO_ROOT / "frontend"
INDEX_HTML = FRONTEND_DIR / "index.html"
SCRIPT_JS = FRONTEND_DIR / "js" / "script.js"
STYLES_CSS = FRONTEND_DIR / "css" / "styles.css"


def test_frontend_required_assets_exist():
    for asset in (
        INDEX_HTML,
        SCRIPT_JS,
        STYLES_CSS,
        FRONTEND_DIR / "images" / "favicon.svg",
        FRONTEND_DIR / "images" / "placeholder.svg",
    ):
        assert asset.is_file(), f"Missing frontend asset: {asset}"


def test_all_script_element_ids_exist_in_html():
    html = INDEX_HTML.read_text(encoding="utf-8")
    js = SCRIPT_JS.read_text(encoding="utf-8")

    # Include IDs declared statically in HTML or injected dynamically via JS templates
    declared_ids = set(re.findall(r'\bid=["\']([A-Za-z0-9_-]+)["\']', html + "\n" + js))
    js_queried_ids = set(re.findall(r"document\.getElementById\(\s*['\"]([A-Za-z0-9_-]+)['\"]\s*\)", js))

    missing = sorted(js_queried_ids - declared_ids)
    assert not missing, f"DOM IDs queried in script.js but undeclared in HTML/JS: {missing}"


def test_frontend_api_routes_exist_in_backend():
    js = SCRIPT_JS.read_text(encoding="utf-8")
    backend_paths = {rule.rule for rule in app.url_map.iter_rules()}

    # Verify exact static endpoints used by the frontend
    expected_static_routes = {
        "/api/retrieve",
        "/api/retrieve/batch",
        "/api/embeddings/encode",
        "/api/status",
        "/api/metrics",
        "/api/models/info",
        "/api/cache/warmup",
        "/api/cache/invalidate",
        "/api/auth/login",
        "/api/auth/register",
        "/api/auth/refresh",
        "/api/auth/logout",
        "/api/auth/me",
        "/api/auth/password",
        "/api/auth/keys",
        "/api/auth/users",
        "/api/auth/audit",
    }
    for route in expected_static_routes:
        assert route in js, f"Expected frontend to reference route {route}"
        assert route in backend_paths, f"Expected backend to expose route {route}"

    assert "/api/images/<kind>" in backend_paths
    assert "/api/image/<kind>/<filename>" in backend_paths
    assert "/api/auth/keys/<int:key_id>" in backend_paths
    assert "/api/auth/users/<username>" in backend_paths


def test_no_undefined_download_image_url_regression():
    js = SCRIPT_JS.read_text(encoding="utf-8")
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert "if (imageUrl) window.open" not in js
    assert "sanitizeCsvCell" in js
    assert "tryRefreshSession" in js
    assert 'data-theme="dark"' in STYLES_CSS.read_text(encoding="utf-8")
    for required_id in (
        "directionSelect",
        "rerankCheckbox",
        "runBatchBtn",
        "exportCsvBtn",
        "exportJsonBtn",
        "inspectEmbeddingBtn",
        "accountModal",
        "apiKeyForm",
        "adminAuditList",
    ):
        assert f'id="{required_id}"' in html
