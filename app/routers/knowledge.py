from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from app.auth import TeamContext, require_team_auth
from app.schemas import (
    DeleteResponse,
    KnowledgeCreate,
    KnowledgeListResponse,
    KnowledgeResponse,
    KnowledgeType,
    KnowledgeUpdate,
)
from app.services.knowledge_service import KnowledgeService

router = APIRouter(prefix="/v1/knowledge", tags=["Kiến thức RAG"])


def _get_knowledge_service(request: Request) -> KnowledgeService:
    return request.app.state.knowledge_service


@router.get(
    "",
    response_model=KnowledgeListResponse,
    summary="Danh sách mục kiến thức",
    description="Liệt kê các tài liệu, FAQ, chính sách và prompt của team với bộ lọc theo loại, từ khóa, trạng thái hoạt động và phân trang.",
)
def list_knowledge_items(
    request: Request,
    item_type: KnowledgeType | None = None,
    search: str | None = None,
    is_active: bool | None = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    team: TeamContext = Depends(require_team_auth),
) -> KnowledgeListResponse:
    service = _get_knowledge_service(request)
    return service.list_items(
        team.team_id,
        item_type=item_type,
        search=search,
        is_active=is_active,
        limit=limit,
        offset=offset,
    )


@router.post(
    "",
    response_model=KnowledgeResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Tạo mục kiến thức mới",
    description="Thêm một tài liệu, FAQ, chính sách hoặc prompt mới cho team. Mặc định sẽ tự động đồng bộ chỉ mục tìm kiếm RAG.",
)
def create_knowledge_item(
    payload: KnowledgeCreate,
    request: Request,
    sync_index: bool = Query(True),
    team: TeamContext = Depends(require_team_auth),
) -> KnowledgeResponse:
    service = _get_knowledge_service(request)
    return service.create_item(team.team_id, payload, sync_index=sync_index)


@router.post(
    "/reindex",
    summary="Đồng bộ lại chỉ mục RAG",
    description="Xây dựng lại toàn bộ chỉ mục tìm kiếm vector/BM25 từ các mục kiến thức đang hoạt động của team.",
)
def reindex_knowledge(
    request: Request,
    team: TeamContext = Depends(require_team_auth),
) -> dict[str, str | int]:
    chunks = request.app.state.rag_service.rebuild_team_index(team.team_id)
    return {"team_id": team.team_id, "chunks": chunks}


@router.get(
    "/{knowledge_id}",
    response_model=KnowledgeResponse,
    summary="Xem chi tiết mục kiến thức",
    description="Lấy toàn bộ nội dung và metadata của một mục kiến thức theo `knowledge_id`.",
)
def get_knowledge_item(
    knowledge_id: str,
    request: Request,
    team: TeamContext = Depends(require_team_auth),
) -> KnowledgeResponse:
    service = _get_knowledge_service(request)
    item = service.get_item(team.team_id, knowledge_id)
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge item not found",
        )
    return item


@router.put(
    "/{knowledge_id}",
    response_model=KnowledgeResponse,
    summary="Cập nhật mục kiến thức",
    description="Cập nhật một phần hoặc toàn bộ thông tin mục kiến thức. Mặc định đồng bộ lại chỉ mục RAG sau khi lưu.",
)
def update_knowledge_item(
    knowledge_id: str,
    payload: KnowledgeUpdate,
    request: Request,
    sync_index: bool = Query(True),
    team: TeamContext = Depends(require_team_auth),
) -> KnowledgeResponse:
    service = _get_knowledge_service(request)
    item = service.update_item(team.team_id, knowledge_id, payload, sync_index=sync_index)
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge item not found",
        )
    return item


@router.delete(
    "/{knowledge_id}",
    response_model=DeleteResponse,
    summary="Xóa mục kiến thức",
    description="Xóa mục kiến thức theo `knowledge_id` và tùy chọn cập nhật lại chỉ mục tìm kiếm RAG.",
)
def delete_knowledge_item(
    knowledge_id: str,
    request: Request,
    sync_index: bool = Query(True),
    team: TeamContext = Depends(require_team_auth),
) -> DeleteResponse:
    service = _get_knowledge_service(request)
    deleted = service.delete_item(team.team_id, knowledge_id, sync_index=sync_index)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge item not found",
        )
    return DeleteResponse(deleted=True, id=knowledge_id)
