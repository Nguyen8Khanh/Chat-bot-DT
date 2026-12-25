"""Team-authenticated operational endpoints: queue status, metrics, orders, outbox replay, and API keys."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from app.auth import TeamContext, require_team_auth
from app.core.security import TeamAPIKeyService

router = APIRouter(prefix="/v1")


class CreateKeyRequest(BaseModel):
    label: str = Field(default="", description="Nhãn gợi nhớ để phân biệt API key (ví dụ: web-prod, crm-bot).")


class AcceptHandoffRequest(BaseModel):
    staff_id: str = Field(default="staff", description="Mã hoặc tên định danh của nhân viên tiếp nhận phiếu hỗ trợ.")


class CloseHandoffRequest(BaseModel):
    closed_by: str = Field(default="staff", description="Mã hoặc tên định danh người đóng phiếu hỗ trợ.")
    reason: str = Field(default="", description="Lý do hoặc ghi chú khi đóng phiên handoff.")


class StaffMessageRequest(BaseModel):
    staff_id: str = Field(default="staff", description="Mã hoặc tên định danh nhân viên gửi tin nhắn.")
    content: str = Field(..., description="Nội dung tin nhắn phản hồi từ nhân viên tới khách hàng.")


@router.get(
    "/queue/status",
    tags=["API Keys & Vận hành"],
    summary="Trạng thái hàng đợi Messenger",
    description="Xem thống kê số lượng sự kiện đang chờ, đang xử lý và lỗi trong hàng đợi tin nhắn Messenger của team.",
)
def get_queue_status(
    request: Request,
    team: TeamContext = Depends(require_team_auth),
) -> dict[str, Any]:
    queue_store = getattr(request.app.state, "messenger_queue_store", None)
    if queue_store is None:
        raise HTTPException(status_code=503, detail="Queue store not initialized")
    return {
        "team_id": team.team_id,
        **queue_store.get_status_summary(team_id=team.team_id),
    }


@router.get(
    "/metrics",
    tags=["API Keys & Vận hành"],
    summary="Chỉ số vận hành (metrics)",
    description="Tổng hợp lưu lượng hội thoại, độ trễ, sử dụng token/chi phí và hiệu năng RAG của team trong khung thời gian `window_hours`.",
)
def get_team_metrics(
    request: Request,
    window_hours: float = Query(default=24.0, ge=0.1, le=720.0),
    team: TeamContext = Depends(require_team_auth),
) -> dict[str, Any]:
    metrics_service = getattr(request.app.state, "metrics_service", None)
    if metrics_service is None:
        raise HTTPException(status_code=503, detail="Metrics service not initialized")
    return metrics_service.get_team_metrics(team.team_id, window_hours=window_hours)


@router.get(
    "/orders",
    tags=["Đơn hàng"],
    summary="Danh sách đơn hàng của team",
    description="Liệt kê các đơn hàng được tạo qua chatbot kèm trạng thái sự kiện đồng bộ outbox (Google Sheet / Webhook).",
)
def list_team_orders(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    team: TeamContext = Depends(require_team_auth),
) -> dict[str, Any]:
    order_service = getattr(request.app.state, "order_service", None)
    if order_service is None:
        raise HTTPException(status_code=503, detail="Order service not initialized")
    items = order_service.list_orders_with_outbox(team.team_id, limit=limit)
    return {"team_id": team.team_id, "orders": items}


@router.get(
    "/orders/{order_id}",
    tags=["Đơn hàng"],
    summary="Xem chi tiết đơn hàng",
    description="Lấy thông tin chi tiết một đơn hàng theo `order_id` cùng lịch sử đồng bộ outbox.",
)
def get_team_order(
    order_id: str,
    request: Request,
    team: TeamContext = Depends(require_team_auth),
) -> dict[str, Any]:
    order_service = getattr(request.app.state, "order_service", None)
    if order_service is None:
        raise HTTPException(status_code=503, detail="Order service not initialized")
    item = order_service.get_order_with_outbox(team.team_id, order_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Order not found")
    return item


@router.post(
    "/orders/outbox/{outbox_id}/replay",
    tags=["Đơn hàng"],
    summary="Gửi lại sự kiện đồng bộ lỗi",
    description="Đưa một sự kiện outbox ở trạng thái dead-letter quay lại hàng đợi để thử đồng bộ lại sang hệ thống đích.",
)
def replay_order_outbox(
    outbox_id: int,
    request: Request,
    team: TeamContext = Depends(require_team_auth),
) -> dict[str, Any]:
    outbox_worker = getattr(request.app.state, "outbox_worker", None)
    if outbox_worker is None:
        raise HTTPException(status_code=503, detail="Outbox worker not initialized")
    replayed = outbox_worker.replay_dead_letter(team.team_id, outbox_id)
    if not replayed:
        raise HTTPException(
            status_code=404,
            detail="Dead-letter outbox event not found for this team",
        )
    return {"replayed": True, "outbox_id": outbox_id, "team_id": team.team_id}


@router.get(
    "/auth/keys",
    tags=["API Keys & Vận hành"],
    summary="Danh sách API keys của team",
    description="Liệt kê các API key thuộc team hiện tại (chỉ trả metadata, không lộ khóa gốc).",
)
def list_api_keys(
    request: Request,
    team: TeamContext = Depends(require_team_auth),
) -> dict[str, Any]:
    db = request.app.state.db
    return {"team_id": team.team_id, "keys": TeamAPIKeyService(db).list_keys(team.team_id)}


@router.post(
    "/auth/keys",
    tags=["API Keys & Vận hành"],
    status_code=status.HTTP_201_CREATED,
    summary="Tạo API key mới",
    description="Khởi tạo một API key mới cho team. Giá trị key đầy đủ chỉ hiển thị một lần duy nhất khi tạo.",
)
def create_api_key(
    payload: CreateKeyRequest,
    request: Request,
    team: TeamContext = Depends(require_team_auth),
) -> dict[str, Any]:
    db = request.app.state.db
    return TeamAPIKeyService(db).create_key(team.team_id, label=payload.label)


@router.delete(
    "/auth/keys/{key_id}",
    tags=["API Keys & Vận hành"],
    summary="Thu hồi API key",
    description="Vô hiệu hóa ngay lập tức một API key đang hoạt động của team theo `key_id`.",
)
def revoke_api_key(
    key_id: str,
    request: Request,
    team: TeamContext = Depends(require_team_auth),
) -> dict[str, Any]:
    db = request.app.state.db
    revoked = TeamAPIKeyService(db).revoke_key(team.team_id, key_id)
    if not revoked:
        raise HTTPException(status_code=404, detail="Active API key not found for this team")
    return {"revoked": True, "id": key_id, "team_id": team.team_id}


@router.post(
    "/auth/keys/{key_id}/rotate",
    tags=["API Keys & Vận hành"],
    summary="Xoay (rotate) API key",
    description="Thu hồi key cũ và cấp phát một API key mới thay thế cho cùng team.",
)
def rotate_api_key(
    key_id: str,
    request: Request,
    payload: CreateKeyRequest | None = None,
    team: TeamContext = Depends(require_team_auth),
) -> dict[str, Any]:
    db = request.app.state.db
    rotated = TeamAPIKeyService(db).rotate_key(
        team.team_id,
        key_id,
        label=payload.label if payload else "",
    )
    if rotated is None:
        raise HTTPException(status_code=404, detail="Active API key not found for this team")
    return rotated


@router.get(
    "/handoffs",
    tags=["Handoff nhân viên"],
    summary="Danh sách phiếu handoff",
    description="Liệt kê các yêu cầu chuyển tiếp khách hàng sang nhân viên tư vấn, hỗ trợ lọc theo trạng thái (`pending_agent`, `accepted`, `closed`).",
)
def list_team_handoffs(
    request: Request,
    handoff_status: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    team: TeamContext = Depends(require_team_auth),
) -> dict[str, Any]:
    handoff_service = getattr(request.app.state, "handoff_service", None)
    if handoff_service is None:
        raise HTTPException(status_code=503, detail="Handoff service not initialized")
    try:
        items = handoff_service.list_handoffs(team.team_id, status=handoff_status, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"team_id": team.team_id, "handoffs": items}


@router.get(
    "/handoffs/{handoff_id}",
    tags=["Handoff nhân viên"],
    summary="Xem chi tiết phiếu handoff",
    description="Lấy thông tin phiếu handoff, lịch sử sự kiện và tối đa 50 tin nhắn gần nhất của cuộc hội thoại liên quan.",
)
def get_team_handoff_detail(
    handoff_id: str,
    request: Request,
    team: TeamContext = Depends(require_team_auth),
) -> dict[str, Any]:
    handoff_service = getattr(request.app.state, "handoff_service", None)
    if handoff_service is None:
        raise HTTPException(status_code=503, detail="Handoff service not initialized")
    ho = handoff_service.get_handoff(team.team_id, handoff_id)
    if ho is None:
        raise HTTPException(status_code=404, detail="Handoff not found")
    events = handoff_service.list_events(team.team_id, handoff_id)
    messages = request.app.state.db.get_recent_messages(
        team.team_id,
        ho["user_id"],
        ho["conversation_id"],
        limit=50,
    )
    return {**ho, "events": events, "messages": messages}


@router.post(
    "/handoffs/{handoff_id}/accept",
    tags=["Handoff nhân viên"],
    summary="Tiếp nhận phiếu handoff",
    description="Nhân viên tiếp nhận xử lý phiếu hỗ trợ đang chờ và tạm dừng trả lời tự động từ AI trên hội thoại đó.",
)
def accept_team_handoff(
    handoff_id: str,
    payload: AcceptHandoffRequest,
    request: Request,
    team: TeamContext = Depends(require_team_auth),
) -> dict[str, Any]:
    handoff_service = getattr(request.app.state, "handoff_service", None)
    if handoff_service is None:
        raise HTTPException(status_code=503, detail="Handoff service not initialized")
    ho, err = handoff_service.accept_handoff(
        team.team_id,
        handoff_id,
        staff_id=payload.staff_id,
    )
    if err == "not_found":
        raise HTTPException(status_code=404, detail="Handoff not found")
    if err == "conflict":
        raise HTTPException(status_code=409, detail="Handoff already accepted or closed")
    return ho


@router.post(
    "/handoffs/{handoff_id}/close",
    tags=["Handoff nhân viên"],
    summary="Đóng phiếu handoff",
    description="Kết thúc phiên hỗ trợ của nhân viên và kích hoạt lại Chatbot AI cho cuộc hội thoại.",
)
def close_team_handoff(
    handoff_id: str,
    payload: CloseHandoffRequest,
    request: Request,
    team: TeamContext = Depends(require_team_auth),
) -> dict[str, Any]:
    handoff_service = getattr(request.app.state, "handoff_service", None)
    if handoff_service is None:
        raise HTTPException(status_code=503, detail="Handoff service not initialized")
    ho, err = handoff_service.close_handoff(
        team.team_id,
        handoff_id,
        closed_by=payload.closed_by,
        reason=payload.reason,
        actor_role="staff",
    )
    if err == "not_found":
        raise HTTPException(status_code=404, detail="Handoff not found")
    if err == "already_closed":
        raise HTTPException(status_code=409, detail="Handoff already closed")
    return ho


@router.post(
    "/handoffs/{handoff_id}/messages",
    tags=["Handoff nhân viên"],
    status_code=status.HTTP_201_CREATED,
    summary="Gửi tin nhắn nhân viên",
    description="Ghi nhận phản hồi của nhân viên vào phiên handoff đang hoạt động.",
)
def post_staff_handoff_message(
    handoff_id: str,
    payload: StaffMessageRequest,
    request: Request,
    team: TeamContext = Depends(require_team_auth),
) -> dict[str, Any]:
    handoff_service = getattr(request.app.state, "handoff_service", None)
    if handoff_service is None:
        raise HTTPException(status_code=503, detail="Handoff service not initialized")
    try:
        saved = handoff_service.record_staff_message(
            team.team_id,
            handoff_id,
            staff_id=payload.staff_id,
            content=payload.content,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"handoff_id": handoff_id, "message": saved}
