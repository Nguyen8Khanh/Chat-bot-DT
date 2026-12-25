"""Custom Vietnamese OpenAPI Studio documentation UI and static asset routes."""

from __future__ import annotations

import hashlib
import html
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, Response, status
from fastapi.responses import HTMLResponse

router = APIRouter(include_in_schema=False)

DOCS_STATIC_DIR = Path(__file__).resolve().parent.parent / "static" / "docs"
DOCS_INDEX_PATH = DOCS_STATIC_DIR / "index.html"
DOCS_CSS_PATH = DOCS_STATIC_DIR / "docs.css"
DOCS_JS_PATH = DOCS_STATIC_DIR / "docs.js"


def _asset_version(path: Path) -> str:
    """Return the first 12 hex characters of the file's SHA-256 hash, or 'dev' if missing."""
    if not path.is_file():
        return "dev"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _serve_doc_asset(request: Request, path: Path, media_type: str, detail: str) -> Response:
    """Serve a documentation static asset with ETag caching and 304 support."""
    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=detail,
        )
    content = path.read_bytes()
    etag = f'"{hashlib.sha256(content).hexdigest()[:16]}"'
    headers = {
        "Cache-Control": "public, max-age=300",
        "ETag": etag,
    }
    if_none_match = (request.headers.get("If-None-Match") or "").strip()
    if if_none_match == etag:
        return Response(status_code=status.HTTP_304_NOT_MODIFIED, headers=headers)
    return Response(
        content=content,
        media_type=media_type,
        headers=headers,
    )


@router.get("/docs", response_class=HTMLResponse)
def get_docs_ui(request: Request) -> HTMLResponse:
    """Serve the custom interactive API documentation interface."""
    if not DOCS_INDEX_PATH.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Docs UI template not found",
        )

    settings = getattr(request.app.state, "settings", None)
    app_title = (settings.app_name if settings is not None else "") or "DT Chatbot API"
    app_version = request.app.version or "0.2.0"
    openapi_url = request.app.openapi_url or "/openapi.json"
    css_url = f"/docs/assets/docs.css?v={_asset_version(DOCS_CSS_PATH)}"
    js_url = f"/docs/assets/docs.js?v={_asset_version(DOCS_JS_PATH)}"

    template = DOCS_INDEX_PATH.read_text(encoding="utf-8")
    rendered = (
        template.replace("{{APP_TITLE}}", html.escape(app_title, quote=True))
        .replace("{{APP_VERSION}}", html.escape(app_version, quote=True))
        .replace("{{OPENAPI_URL}}", html.escape(openapi_url, quote=True))
        .replace("{{CSS_URL}}", html.escape(css_url, quote=True))
        .replace("{{JS_URL}}", html.escape(js_url, quote=True))
    )
    return HTMLResponse(
        content=rendered,
        headers={"Cache-Control": "no-cache"},
    )


@router.get("/docs/assets/docs.css")
def get_docs_css(request: Request) -> Response:
    """Serve the custom docs stylesheet with ETag caching."""
    return _serve_doc_asset(
        request,
        DOCS_CSS_PATH,
        "text/css; charset=utf-8",
        "Docs stylesheet not found",
    )


@router.get("/docs/assets/docs.js")
def get_docs_js(request: Request) -> Response:
    """Serve the custom docs client script with ETag caching."""
    return _serve_doc_asset(
        request,
        DOCS_JS_PATH,
        "application/javascript; charset=utf-8",
        "Docs script not found",
    )
