"""Comprehensive multi-turn context retention, policy routing, and edge-case tests.

Locks in fixes discovered during live/simulated customer roleplay on DT Food Chatbot:
- Pronoun follow-up keeps selected product ("5 hộp đó" -> DT-YKD70HQ, gift=1, total=6)
- Off-topic interruption preserves prior product ("thời tiết" -> "mua 7 thố thực nhận" = 9)
- Unaccented policy queries never hijack to Okinawa Rong nho via desc_tokens
- Hypothetical breakage policy question answers policy instead of triggering complaint HANDOFF
- Real damage complaint still triggers HANDOFF
- "rong nho" ranks Okinawa products ahead of Baby Joy fruit juice
- Pending verification conflicts remain PARTIAL_ANSWER
- Target-receive promo math ("nhận đúng 12 thố" -> buy 9, gift 3, total 12)
"""

from __future__ import annotations

import shutil
from pathlib import Path

from app.db import Database
from app.services.consultation.decision_engine import ResponseDecisionEngine
from app.services.consultation.knowledge_catalog import KnowledgeCatalogService
from app.services.consultation.product_understanding import ProductUnderstandingService
from app.services.rag_service import RAGService


def _setup(tmp_path: Path):
    db_copy = tmp_path / "chatbot.db"
    shutil.copy2("storage/chatbot.db", db_copy)
    db = Database(str(db_copy))
    catalog = KnowledgeCatalogService(db)
    pu = ProductUnderstandingService(db, catalog)
    de = ResponseDecisionEngine(catalog)
    rag = RAGService(
        db=db,
        faiss_dir=str(tmp_path / "faiss"),
        embeddings=None,
        rag_cache_enabled=False,
        max_chunks_per_doc=2,
    )
    return db, catalog, pu, de, rag


def _update_ctx(ctx: dict, pu_res) -> None:
    if pu_res.matched_product is not None:
        ctx["selected_product_id"] = pu_res.matched_product.product_id
        if pu_res.matched_product.product_id not in ctx["mentioned_products"]:
            ctx["mentioned_products"].append(pu_res.matched_product.product_id)
    elif pu_res.candidates:
        for c in pu_res.candidates:
            if c.product_id not in ctx["mentioned_products"]:
                ctx["mentioned_products"].append(c.product_id)


def test_pronoun_gift_box_followup_keeps_selected_product_and_calculates_promo(tmp_path: Path) -> None:
    _, _, pu, de, rag = _setup(tmp_path)
    ctx: dict = {"mentioned_products": [], "selected_product_id": None}

    r1 = pu.understand(team_id="dtfood", query="shop có hộp quà nào tặng Tết không", conversation_context=ctx)
    assert r1.status == "ambiguous"
    assert len(r1.candidates) >= 2
    _update_ctx(ctx, r1)

    r2 = pu.understand(team_id="dtfood", query="loại không đường giá bao nhiêu", conversation_context=ctx)
    assert r2.status == "matched"
    assert r2.matched_product is not None and r2.matched_product.sku == "DT-YKD70HQ"
    _update_ctx(ctx, r2)

    r3 = pu.understand(team_id="dtfood", query="thế mua 5 hộp đó được tặng mấy hộp", conversation_context=ctx)
    assert r3.status == "matched"
    assert r3.matched_product is not None and r3.matched_product.sku == "DT-YKD70HQ"
    d3 = de.decide(
        team_id="dtfood",
        query="thế mua 5 hộp đó được tặng mấy hộp",
        pu_res=r3,
        conv_ctx=ctx,
        rag_docs=rag.search("dtfood", "thế mua 5 hộp đó được tặng mấy hộp", k=4),
    )
    assert d3.decision == "ANSWER"
    assert d3.computed_breakdown is not None
    assert d3.computed_breakdown.gift_quantity == 1
    assert d3.computed_breakdown.total_delivered_quantity == 6


def test_offtopic_weather_preserves_product_context_and_promo_math(tmp_path: Path) -> None:
    _, _, pu, de, rag = _setup(tmp_path)
    ctx: dict = {"mentioned_products": [], "selected_product_id": None}

    r1 = pu.understand(team_id="dtfood", query="bên em có yến tươi thố 800g không", conversation_context=ctx)
    assert r1.status == "matched" and r1.matched_product is not None and r1.matched_product.sku == "DT-YT800"
    _update_ctx(ctx, r1)

    r2 = pu.understand(team_id="dtfood", query="à mà hôm nay thời tiết nha trang thế nào em", conversation_context=ctx)
    assert r2.status == "not_found_in_verified_catalog"
    _update_ctx(ctx, r2)

    r3 = pu.understand(team_id="dtfood", query="thôi quay lại yến đi, mua 7 thố thực nhận bao nhiêu", conversation_context=ctx)
    assert r3.status == "matched" and r3.matched_product is not None and r3.matched_product.sku == "DT-YT800"
    d3 = de.decide(
        team_id="dtfood",
        query="thôi quay lại yến đi, mua 7 thố thực nhận bao nhiêu",
        pu_res=r3,
        conv_ctx=ctx,
        rag_docs=rag.search("dtfood", "mua 7 thố thực nhận bao nhiêu", k=4),
    )
    assert d3.decision == "ANSWER"
    assert d3.computed_breakdown is not None
    assert d3.computed_breakdown.gift_quantity == 2
    assert d3.computed_breakdown.total_delivered_quantity == 9


def test_unaccented_policy_queries_do_not_hijack_to_okinawa_and_separate_complaint(tmp_path: Path) -> None:
    _, _, pu, de, rag = _setup(tmp_path)
    ctx: dict = {"mentioned_products": [], "selected_product_id": None}

    for q in ("chinh sach giao hang the nao", "co cho kiem hang khong"):
        docs = rag.search("dtfood", q, k=4)
        r = pu.understand(team_id="dtfood", query=q, conversation_context=ctx)
        d = de.decide(team_id="dtfood", query=q, pu_res=r, conv_ctx=ctx, rag_docs=docs)
        assert d.decision == "ANSWER", f"Expected ANSWER for '{q}', got {d.decision} ({d.reason})"
        assert d.reason == "policy_grounded_in_rag"
        assert not any("okinawa" in f.lower() for f in d.verified_facts)

    # Hypothetical return policy question -> ANSWER, NOT complaint HANDOFF
    q_hypo = "be vo khi ship thi doi tra sao"
    d_hypo = de.decide(
        team_id="dtfood",
        query=q_hypo,
        pu_res=pu.understand(team_id="dtfood", query=q_hypo, conversation_context=ctx),
        conv_ctx=ctx,
        rag_docs=rag.search("dtfood", q_hypo, k=4),
    )
    assert d_hypo.decision == "ANSWER"
    assert d_hypo.reason == "policy_grounded_in_rag"

    # Real customer damage report -> STILL HANDOFF
    q_real = "đơn mình vừa nhận bị bể vỡ 2 hũ rồi, khiếu nại ở đâu"
    d_real = de.decide(
        team_id="dtfood",
        query=q_real,
        pu_res=pu.understand(team_id="dtfood", query=q_real, conversation_context=ctx),
        conv_ctx=ctx,
        rag_docs=rag.search("dtfood", q_real, k=4),
    )
    assert d_real.decision == "HANDOFF"


def test_rong_nho_prefers_okinawa_over_baby_joy(tmp_path: Path) -> None:
    _, _, pu, _, _ = _setup(tmp_path)
    r = pu.understand(team_id="dtfood", query="bên em có bán rong nho không")
    assert r.candidates
    assert "okinawa" in r.candidates[0].name.lower()


def test_pending_conflicts_stay_partial_and_target_receive_math(tmp_path: Path) -> None:
    _, _, pu, de, rag = _setup(tmp_path)

    for q in ("mã barcode của yến tươi 800g là gì", "DT-YS70 đang có khuyến mãi gì"):
        r = pu.understand(team_id="dtfood", query=q)
        d = de.decide(team_id="dtfood", query=q, pu_res=r, rag_docs=rag.search("dtfood", q, k=4))
        assert d.decision == "PARTIAL_ANSWER"
        assert d.reason == "pending_verification_conflict_on_requested_field"

    q_target = "tôi chỉ cần nhận đúng 12 thố yến tươi 800g thôi thì cần mua bao nhiêu thố"
    rt = pu.understand(team_id="dtfood", query=q_target)
    dt = de.decide(team_id="dtfood", query=q_target, pu_res=rt, rag_docs=rag.search("dtfood", q_target, k=4))
    assert dt.decision == "ANSWER"
    assert dt.computed_breakdown is not None
    assert dt.computed_breakdown.paid_quantity if hasattr(dt.computed_breakdown, "paid_quantity") else dt.computed_breakdown.purchased_quantity == 9
    assert dt.computed_breakdown.gift_quantity == 3
    assert dt.computed_breakdown.total_delivered_quantity == 12
