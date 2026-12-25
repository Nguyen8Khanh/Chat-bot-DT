"""Liveness, readiness, and non-sensitive provider capability health endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request, Response

from app.services.integrations.google_sheet import get_google_sheet_credentials_status

router = APIRouter(tags=["Sức khỏe hệ thống"])


@router.get(
    "/",
    summary="Thông tin tổng quan API",
    description="Trả về tên ứng dụng, phiên bản hiện tại cùng đường dẫn tới tài liệu API, health check và script nhúng widget.",
)
async def root_info(request: Request) -> dict[str, str]:
    settings = getattr(request.app.state, "settings", None)
    app_name = settings.app_name if settings is not None else "DT Chatbot API"
    return {
        "name": app_name,
        "version": "0.2.0",
        "docs": "/docs",
        "health": "/health",
        "widget_embed": "/widget/embed.js",
    }


@router.api_route(
    "/health",
    methods=["GET", "HEAD"],
    summary="Kiểm tra trạng thái sống (liveness)",
    description="Xác nhận tiến trình FastAPI đang hoạt động và phản hồi bình thường.",
)
async def health_check() -> dict[str, str]:
    """Liveness check: confirms the FastAPI process is responsive."""
    return {"status": "ok"}


@router.get(
    "/health/ready",
    summary="Kiểm tra mức độ sẵn sàng (readiness)",
    description="Kiểm tra kết nối SQLite, thư mục FAISS, trạng thái warm-up khởi động và các worker nền mà không gọi API trả phí.",
)
def readiness_check(request: Request, response: Response) -> dict[str, Any]:
    """Readiness check: verifies SQLite, FAISS directory, and workers without calling paid APIs."""
    checks: dict[str, Any] = {}
    ready = True

    db = getattr(request.app.state, "db", None)
    if db is None:
        checks["database"] = {"ready": False, "error": "not_initialized"}
        ready = False
    else:
        try:
            with db._lock:
                conn = db._connect()
                try:
                    conn.execute("SELECT 1").fetchone()
                finally:
                    db._close_conn(conn)
            checks["database"] = {"ready": True}
        except Exception as exc:
            checks["database"] = {"ready": False, "error": type(exc).__name__}
            ready = False

    settings = getattr(request.app.state, "settings", None)
    if settings is not None:
        faiss_path = Path(settings.faiss_dir)
        checks["faiss_storage"] = {"ready": faiss_path.exists() or faiss_path.parent.exists()}
        checks["litestream"] = settings.litestream_status()
    else:
        checks["faiss_storage"] = {"ready": False}
        ready = False

    outbox_worker = getattr(request.app.state, "outbox_worker", None)
    msg_worker = getattr(request.app.state, "messenger_queue_worker", None)
    keepalive_worker = getattr(request.app.state, "keepalive_worker", None)
    checks["workers"] = {
        "outbox_running": bool(outbox_worker and outbox_worker.is_running()),
        "messenger_running": bool(msg_worker and msg_worker.is_running()),
        "keepalive_running": bool(keepalive_worker and keepalive_worker.is_running()),
    }
    if keepalive_worker is not None:
        ka_status = keepalive_worker.status()
        checks["keepalive"] = {
            "running": ka_status["running"],
            "configured": bool(ka_status["target_url"]),
            "interval_seconds": ka_status["interval_seconds"],
            "last_ping_at": ka_status["last_ping_at"],
            "last_status_code": ka_status["last_status_code"],
            "last_error": ka_status["last_error"],
            "consecutive_failures": ka_status["consecutive_failures"],
            "total_pings": ka_status["total_pings"],
        }

    startup_warmup = getattr(request.app.state, "startup_warmup", None)
    if startup_warmup is not None:
        warmup_status = startup_warmup.get("status")
        warmup_ready = warmup_status == "ready"
        checks["startup_warmup"] = {
            "ready": warmup_ready,
            "status": warmup_status,
        }
        if not warmup_ready:
            ready = False

    if not ready:
        response.status_code = 503
    return {"status": "ready" if ready else "not_ready", "checks": checks}


@router.get(
    "/health/providers",
    summary="Trạng thái nhà cung cấp AI & tích hợp",
    description="Trả về thông tin cấu hình không nhạy cảm của LLM, embedding, kiểm tra địa chỉ và kênh đồng bộ đơn hàng (Google Sheet / Webhook).",
)
def providers_health(request: Request) -> dict[str, Any]:
    """Return non-sensitive provider configuration & circuit status without calling external APIs."""
    settings = getattr(request.app.state, "settings", None)
    chat_service = getattr(request.app.state, "chat_service", None)
    if settings is None:
        return {"providers": {}}

    llm_model = settings.llm_model.strip() or settings.groq_model
    llm_configured = bool(
        settings.normalized_llm_base_url()
        if settings.llm_provider == "openai_compatible"
        else settings.groq_api_key.strip()
    )

    circuit_status: dict[str, Any] = {}
    if chat_service is not None and getattr(chat_service, "_cached_router", None) is not None:
        circuit_status = chat_service._cached_router.circuit_status()

    sheet_cred_status = get_google_sheet_credentials_status(settings)

    return {
        "providers": {
            "llm": {
                "provider": settings.llm_provider,
                "model": llm_model,
                "configured": llm_configured,
                "tool_calling_enabled": settings.llm_use_tool_calling,
                "fallback_enabled": settings.llm_fallback_enabled,
                "circuit_breakers": circuit_status,
            },
            "embedding": {
                "provider": settings.embedding_provider,
                "model": settings.resolved_embedding_model(),
                "configured": (
                    settings.embedding_provider == "none"
                    or bool(settings.resolved_embedding_api_key())
                    or bool(settings.embedding_base_url.strip())
                    or settings.embedding_provider == "huggingface_local"
                ),
                "is_paid": False,
            },
            "address": {
                "provider": settings.address_validator_provider,
                "capabilities": {
                    "format_validation": True,
                    "normalization": True,
                    "geocoding": False,
                    "serviceability": False,
                },
            },
            "order_sink": {
                "provider": settings.order_sink_provider,
                "sync_enabled": settings.order_sync_enabled,
                "google_sheet_enabled": settings.enable_google_sheet,
                "google_sheet_id_configured": sheet_cred_status["sheet_id_configured"],
                "google_credentials_configured": sheet_cred_status["configured"],
                "google_credentials_source": sheet_cred_status["source"],
                "google_credentials_error": sheet_cred_status["error"],
                "webhook_configured": bool(settings.order_webhook_url.strip()),
            },
        }
    }
