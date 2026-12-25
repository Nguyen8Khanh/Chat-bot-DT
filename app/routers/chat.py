from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from app.auth import TeamContext, optional_team_auth
from app.db import Database
from app.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationHistoryResponse,
    ConversationMessage,
)
from app.services.chat_service import ChatService

router = APIRouter(prefix="/v1", tags=["Chat & Hội thoại"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Gửi tin nhắn cho Chatbot AI",
    description="Gửi câu hỏi của người dùng tới Chatbot AI (hỗ trợ RAG, xử lý đơn hàng và chuyển tiếp nhân viên). Dùng tùy chọn API key để xác định team.",
)
def chat_endpoint(
    payload: ChatRequest,
    request: Request,
    team: TeamContext = Depends(optional_team_auth),
) -> ChatResponse:
    chat_service: ChatService = request.app.state.chat_service
    return chat_service.chat(
        team_id=team.team_id,
        user_id=payload.user_id,
        conversation_id=payload.conversation_id,
        question=payload.question,
    )


@router.get(
    "/conversations/{conversation_id}",
    response_model=ConversationHistoryResponse,
    summary="Lấy lịch sử hội thoại",
    description="Tra cứu tối đa 100 tin nhắn gần nhất của một phiên hội thoại theo `conversation_id` và `user_id`.",
)
def get_conversation_history(
    conversation_id: str,
    request: Request,
    user_id: str = "anonymous",
    team: TeamContext = Depends(optional_team_auth),
) -> ConversationHistoryResponse:
    db: Database = request.app.state.db
    clean_user_id = user_id.strip() or "anonymous"
    rows = db.get_recent_messages(
        team.team_id,
        clean_user_id,
        conversation_id,
        limit=100,
    )
    messages = [
        ConversationMessage(
            role=row["role"],
            content=row["content"],
            created_at=row["created_at"],
        )
        for row in rows
    ]
    return ConversationHistoryResponse(
        team_id=team.team_id,
        user_id=clean_user_id,
        conversation_id=conversation_id,
        messages=messages,
    )
