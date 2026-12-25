"""Unit tests for per-document diversity cap in RAGService.search()."""

from __future__ import annotations

from collections import Counter

from app.db import Database
from app.services.rag_service import RAGService


def _make_rag(tmp_path) -> tuple[Database, RAGService]:
    db = Database(str(tmp_path / "test_diversity.db"))
    rag = RAGService(
        db=db,
        faiss_dir=str(tmp_path / "faiss"),
        embeddings=None,
        rag_cache_enabled=True,
    )
    return db, rag


def _add(db: Database, **kwargs) -> str:
    created = db.create_knowledge_item(**kwargs)
    return str(created["id"] if isinstance(created, dict) else created)


def test_per_doc_cap_prevents_large_doc_from_crowding_out_faq(tmp_path) -> None:
    db, rag = _make_rag(tmp_path)
    long_sections = [
        f"Chính sách giao hàng phần {i}: Shop hỗ trợ giao hàng toàn quốc, thời gian giao hàng dự kiến từ 2 đến 4 ngày làm việc. "
        + ("Thông tin bổ sung về giao hàng và vận chuyển đơn hàng. " * 20)
        for i in range(6)
    ]
    large_doc_id = _add(
        db,
        team_id="team_a",
        title="Tổng hợp tài liệu thông tin",
        content="\n\n".join(long_sections),
        item_type="document",
        category="company-info",
    )
    faq_id = _add(
        db,
        team_id="team_a",
        title="FAQ: Phí giao hàng toàn quốc",
        content="Câu hỏi: Phí giao hàng toàn quốc bao nhiêu? Trả lời: Miễn phí vận chuyển cho đơn từ mức quy định.",
        item_type="faq",
        category="Giao hàng",
    )
    rag.rebuild_team_index("team_a")

    results = rag.search("team_a", "chính sách giao hàng toàn quốc", k=4)
    counts = Counter((d.metadata or {}).get("id") for d in results)
    pass1_counts = Counter((d.metadata or {}).get("id") for d in results[:3])

    assert len(results) == 4
    # Pass 1 respects max_chunks_per_doc=2 and keeps the short FAQ ahead of overflow chunks
    assert pass1_counts[large_doc_id] == 2
    assert pass1_counts[faq_id] == 1
    # Backfill fills remaining slot to reach k=4
    assert counts[large_doc_id] == 3
    assert counts[faq_id] == 1


def test_per_doc_cap_one_and_cache_key_separation(tmp_path) -> None:
    db, rag = _make_rag(tmp_path)
    long_sections = [
        f"Quy định đổi trả mục {i}: sản phẩm hư hỏng được đổi trả trong 48 giờ khi có video mở hộp. "
        + ("Chi tiết quy trình đổi trả và bảo hành sản phẩm. " * 22)
        for i in range(5)
    ]
    doc1 = _add(
        db,
        team_id="team_a",
        title="Chính sách đổi trả tổng hợp",
        content="\n\n".join(long_sections),
        item_type="document",
        category="chinh-sach-doi-tra",
    )
    doc2 = _add(
        db,
        team_id="team_a",
        title="FAQ: Đổi trả khi bể vỡ",
        content="Câu hỏi: Bể vỡ khi giao có đổi trả không? Trả lời: Được đổi trả 100% khi có video unboxing.",
        item_type="faq",
        category="Đổi trả",
    )
    rag.rebuild_team_index("team_a")

    res_cap1 = rag.search("team_a", "đổi trả bể vỡ", k=2, max_chunks_per_doc=1)
    counts_cap1 = Counter((d.metadata or {}).get("id") for d in res_cap1)
    assert counts_cap1[doc1] == 1
    assert counts_cap1[doc2] == 1

    res_cap2 = rag.search("team_a", "đổi trả bể vỡ", k=3, max_chunks_per_doc=2)
    counts_cap2 = Counter((d.metadata or {}).get("id") for d in res_cap2)
    assert counts_cap2[doc1] == 2
    assert counts_cap2[doc2] == 1


def test_per_doc_cap_backfills_when_only_one_doc_matches(tmp_path) -> None:
    db, rag = _make_rag(tmp_path)
    long_sections = [
        f"Chủ đề độc quyền zzzalpha {i}: mô tả chi tiết cho mục zzzalpha thứ {i}. "
        + ("Nội dung riêng biệt chỉ có ở tài liệu zzzalpha này. " * 22)
        for i in range(6)
    ]
    only_doc = _add(
        db,
        team_id="team_a",
        title="Tài liệu zzzalpha",
        content="\n\n".join(long_sections),
        item_type="document",
        category="other",
    )
    rag.rebuild_team_index("team_a")

    results = rag.search("team_a", "zzzalpha", k=4, max_chunks_per_doc=2)
    assert len(results) == 4
    assert all((d.metadata or {}).get("id") == only_doc for d in results)


def test_per_doc_cap_preserves_team_isolation(tmp_path) -> None:
    db, rag = _make_rag(tmp_path)
    _add(
        db,
        team_id="team_a",
        title="FAQ Team A",
        content="Chính sách giao hàng team A: chỉ giao nội thành.",
        item_type="faq",
        category="Giao hàng",
    )
    _add(
        db,
        team_id="team_b",
        title="FAQ Team B",
        content="Chính sách giao hàng team B: giao toàn quốc.",
        item_type="faq",
        category="Giao hàng",
    )
    rag.rebuild_team_index("team_a")
    rag.rebuild_team_index("team_b")

    res_a = rag.search("team_a", "chính sách giao hàng", k=4, max_chunks_per_doc=1)
    assert res_a
    assert all((d.metadata or {}).get("team_id") == "team_a" for d in res_a)
