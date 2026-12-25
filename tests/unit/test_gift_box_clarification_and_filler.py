"""Regression tests for gift box context resolution, verified ASK_CLARIFICATION facts, and filler blocking."""

from __future__ import annotations

import shutil
from pathlib import Path

from app.db import Database
from app.services.consultation.decision_engine import DecisionResult, ResponseDecisionEngine
from app.services.consultation.knowledge_catalog import KnowledgeCatalogService
from app.services.consultation.product_understanding import ProductUnderstandingService
from app.services.consultation.response_guardrail import ResponseGuardrail


def test_gift_box_followup_returns_gift_boxes_not_cynv(tmp_path) -> None:
    db_copy = tmp_path / "chatbot.db"
    shutil.copy2("storage/chatbot.db", db_copy)
    db = Database(str(db_copy))
    catalog = KnowledgeCatalogService(db)
    pu = ProductUnderstandingService(db, catalog)
    de = ResponseDecisionEngine(catalog)

    r2 = pu.understand(team_id="dtfood", query="sắp đến tết shop có món nào làm quà được không em")
    assert r2.status == "ambiguous"
    assert len(r2.candidates) >= 2

    d2 = de.decide(
        team_id="dtfood",
        query="sắp đến tết shop có món nào làm quà được không em",
        pu_res=r2,
        conv_ctx=None,
        rag_docs=[],
    )
    assert d2.decision == "ASK_CLARIFICATION"
    assert any("Giá " in f for f in d2.verified_facts)

    ctx = {"mentioned_products": [c.product_id for c in r2.candidates], "selected_product_id": None}
    r3 = pu.understand(
        team_id="dtfood",
        query="à vậy tư vấn cho anh mấy cái hộp quà đi xem giá với đóng gói như nào",
        conversation_context=ctx,
    )
    assert r3.status == "ambiguous"
    assert r3.candidates
    assert all("hộp quà" in c.name.lower() for c in r3.candidates)

    d3 = de.decide(
        team_id="dtfood",
        query="à vậy tư vấn cho anh mấy cái hộp quà đi xem giá với đóng gói như nào",
        pu_res=r3,
        conv_ctx=ctx,
        rag_docs=[],
    )
    assert d3.decision == "ASK_CLARIFICATION"
    assert any("Giá " in f for f in d3.verified_facts)

    # Holding filler must be replaced by verified fallback reply
    filler_res = ResponseGuardrail.validate(
        "Dạ, em xin phép tra cứu chi tiết các mẫu hộp quà và bảng giá để tư vấn chính xác nhất cho anh/chị ạ.",
        d3,
        query="à vậy tư vấn cho anh mấy cái hộp quà đi xem giá với đóng gói như nào",
    )
    assert not filler_res.is_safe
    assert "EMPTY_HOLDING_FILLER" in filler_res.violation_codes
    assert "Hộp quà" in filler_res.final_reply

    # Unverified/fabricated price must STILL be blocked
    fake_price_res = ResponseGuardrail.validate(
        "Dạ hộp quà này giá 999.000đ ạ.",
        d3,
        query="à vậy tư vấn cho anh mấy cái hộp quà đi xem giá với đóng gói như nào",
    )
    assert not fake_price_res.is_safe
    assert "PRICE_MISMATCH" in fake_price_res.violation_codes


def test_medical_claim_disclaimer_allowed_while_claims_blocked() -> None:
    decision = DecisionResult(
        decision="ANSWER",
        reason="product_info",
        confidence=0.9,
        verified_facts=["Sản phẩm: DTNest - Yến chưng không đường 70ml", "Giá retail_vat (hũ): 45,000đ"],
    )
    safe_disclaimer = (
        "Dạ DTNest - Yến chưng không đường 70ml có giá 45.000đ/hũ. "
        "Lưu ý: sản phẩm là thực phẩm bổ sung, không phải là thuốc và không có tác dụng "
        "chữa bệnh, điều trị hay thay thế thuốc chữa bệnh ạ."
    )
    ok_res = ResponseGuardrail.validate(safe_disclaimer, decision, query="người già bị tiểu đường uống được không")
    assert ok_res.is_safe, f"Unexpected violations: {ok_res.violation_codes}"

    for bad_reply in (
        "Dạ sản phẩm này giúp chữa khỏi bệnh tiểu đường ạ.",
        "Yến sào hỗ trợ điều trị đau dạ dày hiệu quả lắm ạ.",
        "Dạ uống cái này có thể thay thế thuốc điều trị ạ.",
    ):
        bad_res = ResponseGuardrail.validate(bad_reply, decision, query="người già bị tiểu đường uống được không")
        assert not bad_res.is_safe
        assert "MEDICAL_CLAIM_FORBIDDEN" in bad_res.violation_codes
