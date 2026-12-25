from __future__ import annotations

import html

from fastapi.testclient import TestClient

from app.main import create_app

DEFAULT_TAG_GROUPS = [
    "Sức khỏe hệ thống",
    "Chat & Hội thoại",
    "Kiến thức RAG",
    "Đơn hàng",
    "Handoff nhân viên",
    "Quản lý Widget",
    "API Keys & Vận hành",
]

FORBIDDEN_CDN_MARKERS = [
    "https://cdn.",
    "unpkg.com",
    "jsdelivr",
    "fonts.googleapis",
]


def test_docs_html_renders_without_external_cdns(client: TestClient) -> None:
    response = client.get("/docs")
    assert response.status_code == 200
    assert "text/html" in response.headers.get("content-type", "")
    assert "no-cache" in response.headers.get("cache-control", "")

    body = response.text
    settings = client.app.state.settings
    expected_title = html.escape(settings.app_name or "DT Chatbot API", quote=True)
    assert expected_title in body
    assert 'id="api-studio-root"' in body
    assert 'data-openapi-url="/openapi.json"' in body
    assert "/docs/assets/docs.css" in body
    assert "/docs/assets/docs.js" in body

    for placeholder in (
        "{{APP_TITLE}}",
        "{{APP_VERSION}}",
        "{{OPENAPI_URL}}",
        "{{CSS_URL}}",
        "{{JS_URL}}",
    ):
        assert placeholder not in body

    lower_body = body.lower()
    for marker in FORBIDDEN_CDN_MARKERS:
        assert marker not in lower_body


def test_docs_css_asset_and_etag(client: TestClient) -> None:
    response = client.get("/docs/assets/docs.css")
    assert response.status_code == 200
    assert "text/css" in response.headers.get("content-type", "")
    etag = response.headers.get("etag")
    assert etag

    lower_body = response.text.lower()
    for marker in FORBIDDEN_CDN_MARKERS:
        assert marker not in lower_body

    cached = client.get("/docs/assets/docs.css", headers={"If-None-Match": etag})
    assert cached.status_code == 304
    assert cached.headers.get("etag") == etag


def test_docs_js_asset_and_etag(client: TestClient) -> None:
    response = client.get("/docs/assets/docs.js")
    assert response.status_code == 200
    assert "application/javascript" in response.headers.get("content-type", "")
    etag = response.headers.get("etag")
    assert etag

    lower_body = response.text.lower()
    for marker in FORBIDDEN_CDN_MARKERS:
        assert marker not in lower_body

    cached = client.get("/docs/assets/docs.js", headers={"If-None-Match": etag})
    assert cached.status_code == 304
    assert cached.headers.get("etag") == etag


def test_openapi_schema_security_tags_and_summaries(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200
    spec = response.json()

    security_schemes = spec.get("components", {}).get("securitySchemes", {})
    assert "BearerAuth" in security_schemes
    assert "ApiKeyAuth" in security_schemes

    used_tags: set[str] = set()
    operations_checked = 0
    for path, path_item in spec.get("paths", {}).items():
        for method, operation in path_item.items():
            if method.lower() not in {"get", "post", "put", "patch", "delete", "options", "head"}:
                continue
            operations_checked += 1
            summary = (operation.get("summary") or "").strip()
            assert summary, f"Missing summary for {method.upper()} {path}"
            for tag in operation.get("tags") or []:
                used_tags.add(tag)

    assert operations_checked > 0
    for expected_tag in DEFAULT_TAG_GROUPS:
        assert expected_tag in used_tags, f"Missing expected tag group: {expected_tag}"


def test_openapi_includes_messenger_tag_when_enabled(make_settings, fake_embeddings, fake_llm) -> None:
    settings = make_settings(enable_messenger=True)
    app = create_app(settings=settings, embeddings=fake_embeddings, llm=fake_llm)
    with TestClient(app) as test_client:
        response = test_client.get("/openapi.json")
        assert response.status_code == 200
        spec = response.json()

    used_tags: set[str] = set()
    for path_item in spec.get("paths", {}).values():
        for method, operation in path_item.items():
            if method.lower() in {"get", "post", "put", "patch", "delete"}:
                used_tags.update(operation.get("tags") or [])
    assert "Messenger Webhook" in used_tags


def test_redoc_and_root_docs_link(client: TestClient) -> None:
    redoc_resp = client.get("/redoc")
    assert redoc_resp.status_code == 200

    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert root_resp.json().get("docs") == "/docs"
