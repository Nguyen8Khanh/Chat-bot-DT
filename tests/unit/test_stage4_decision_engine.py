from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.db import Database
from app.main import create_app
from app.services.consultation import (
    KnowledgeCatalogService,
    ProductUnderstandingService,
    ResponseDecisionEngine,
)
from tests.conftest import FakeToolCallingChatModel


def _build_stage4_env(tmp_path: Path):
    db = Database(str(tmp_path / "s4.db"))
    cat = KnowledgeCatalogService(db=db)
    p_bowl = cat.upsert_product(
        team_id="dtfood", name="DTNest - Yến tươi thố 800g", sku="DT-YT800",
        product_kind="finished_product", product_line="DTNest", spec_unit="18 Thố/Thùng",
        description="Sợi yến tươi nguyên chất 20%", attributes={"package_form": "thố"},
        aliases=["Yến tươi thố 800g", "thố"], source_ref="doc#1",
    )
    cat.upsert_price_rule(
        team_id="dtfood", product_id=p_bowl, price_type="retail_vat",
        spec_unit="thố", amount_vnd=1_200_000, valid_from="2026-12-01", valid_to="2026-12-31",
        source_ref="doc#1",
    )
    cat.upsert_promotion(
        team_id="dtfood", title="CTKM T12/2026 - DT-YT800", description="Mua 3 tặng 1",
        product_id=p_bowl, conditions="Mua 3 tặng 1", valid_from="2026-12-01", valid_to="2026-12-31",
        source_ref="doc#1",
    )
    cat.upsert_promotion(
        team_id="dtfood", title="CTKM Hết Hạn T10", description="Giảm 20%",
        product_id=p_bowl, conditions="Giảm 20%", valid_from="2026-10-01", valid_to="2026-10-31",
        source_ref="doc#1",
    )
    p_jar = cat.upsert_product(
        team_id="dtfood", name="DTNest - Yến chưng đường phèn 70ml", sku="DT-YDP70",
        product_kind="finished_product", product_line="DTNest", spec_unit="60 Hũ/Thùng",
        description="Yến chưng đường phèn 70ml", attributes={"package_form": "hũ"},
        aliases=["DTNest Đường phèn 70ml", "hũ"], source_ref="doc#1",
    )
    p_kn = cat.upsert_product(
        team_id="dtfood", name="KhaNest - Yến chưng đường phèn 70ml", sku="KN-YDP70",
        product_kind="finished_product", product_line="KhaNest", spec_unit="90 Hũ/Thùng",
        description="KhaNest 3,6g yến tươi", attributes={"package_form": "hũ"},
        aliases=["KhaNest Đường phèn 70ml", "hũ"], source_ref="doc#1",
    )
    p_gs = cat.upsert_product(
        team_id="dtfood", name="DTNest Đường phèn Nhân sâm 70ml", sku="DT-YS70",
        product_kind="finished_product", product_line="DTNest", spec_unit="60 Hũ/Thùng",
        description="Yến chưng nhân sâm 70ml", attributes={"package_form": "hũ"},
        aliases=["yến nhân sâm"], source_ref="doc#1", verification_status="pending_verification",
    )
    cat.record_conflict(
        team_id="dtfood", entity_type="promotion", entity_ref="DT-YS70",
        conflict_reason="Chưa có trong bảng CTKM T12/2026",
        source_a="MUC_II", value_a="DT-YS70", source_b="MUC_III", value_b="none",
    )
    pu = ProductUnderstandingService(db=db, catalog=cat)
    de = ResponseDecisionEngine(catalog=cat)
    return db, cat, pu, de, p_bowl, p_jar, p_kn


def test_20_decision_engine_scenarios(tmp_path: Path) -> None:
    db, cat, pu, de, p_bowl, p_jar, p_kn = _build_stage4_env(tmp_path)
    try:
        rag_doc = [Document(page_content="Chính sách giao hàng toàn quốc 24-48h.", metadata={"title": "Policy"})]

        # 1. Full data -> ANSWER
        r1 = pu.understand(team_id="dtfood", query="DT-YT800 giá bao nhiêu")
        d1 = de.decide(team_id="dtfood", query="DT-YT800 giá bao nhiêu", pu_res=r1, rag_docs=rag_doc, as_of_date="2026-12-16")
        assert d1.decision == "ANSWER" and any("1,200,000đ" in f for f in d1.verified_facts)

        # 2. Missing data -> PARTIAL_ANSWER
        r2 = pu.understand(team_id="dtfood", query="mì tôm yến")
        d2 = de.decide(team_id="dtfood", query="mì tôm yến", pu_res=r2)
        assert d2.decision == "PARTIAL_ANSWER" and d2.never_conclude_not_sold is True

        # 3 & 4. Ambiguous / Multiple matches -> ASK_CLARIFICATION
        r3 = pu.understand(team_id="dtfood", query="có bán yến tươi không?")
        assert de.decide(team_id="dtfood", query="có bán yến tươi không?", pu_res=r3).decision == "ASK_CLARIFICATION"
        r4 = pu.understand(team_id="dtfood", query="hũ 70ml")
        assert de.decide(team_id="dtfood", query="hũ 70ml", pu_res=r4).decision == "ASK_CLARIFICATION"

        # 5 & 6. Verified price vs Missing price (DT-YDP70 has no price seeded) -> ANSWER vs PARTIAL_ANSWER
        assert d1.decision == "ANSWER" and d1.source_refs
        r6 = pu.understand(team_id="dtfood", query="DT-YDP70 giá bao nhiêu")
        d6 = de.decide(team_id="dtfood", query="DT-YDP70 giá bao nhiêu", pu_res=r6)
        assert d6.decision == "PARTIAL_ANSWER" and "giá bán xác minh" in d6.missing_information

        # 7 & 8. Active promo (Dec) vs Expired promo (Jan)
        r7 = pu.understand(team_id="dtfood", query="DT-YT800 có khuyến mãi gì không")
        d7 = de.decide(team_id="dtfood", query="DT-YT800 có khuyến mãi gì không", pu_res=r7, as_of_date="2026-12-16")
        assert d7.decision == "ANSWER" and any("Mua 3 tặng 1" in f for f in d7.verified_facts)
        assert not any("T10" in f for f in d7.verified_facts)

        d8 = de.decide(team_id="dtfood", query="DT-YT800 có khuyến mãi gì không", pu_res=r7, as_of_date="2027-01-10")
        assert d8.decision == "PARTIAL_ANSWER"

        # 9 & 10. Product with conflict / pending verification on requested promo
        r9 = pu.understand(team_id="dtfood", query="DT-YS70 có khuyến mãi gì")
        d9 = de.decide(team_id="dtfood", query="DT-YS70 có khuyến mãi gì", pu_res=r9, as_of_date="2026-12-16")
        assert d9.decision == "PARTIAL_ANSWER" and "chờ nhân viên xác minh" in d9.controlled_fallback_reply

        # 11. Yến tươi thô -> never conclude not sold
        r11 = pu.understand(team_id="dtfood", query="Yến tươi thô ấy")
        d11 = de.decide(team_id="dtfood", query="Yến tươi thô ấy", pu_res=r11)
        assert d11.decision == "PARTIAL_ANSWER" and d11.never_conclude_not_sold is True

        # 12 & 13. Yến chưng thố & follow-up price from context
        r12 = pu.understand(team_id="dtfood", query="thố 800g")
        assert de.decide(team_id="dtfood", query="thố 800g", pu_res=r12, as_of_date="2026-12-16").decision == "ANSWER"
        r13 = pu.understand(team_id="dtfood", query="loại đó giá bao nhiêu", conversation_context={"selected_product_id": p_bowl})
        d13 = de.decide(team_id="dtfood", query="loại đó giá bao nhiêu", pu_res=r13, as_of_date="2026-12-16")
        assert d13.decision == "ANSWER" and any("1,200,000đ" in f for f in d13.verified_facts)

        # 14. Return policy with NO RAG docs -> PARTIAL_ANSWER (no fabricated policy)
        d14 = de.decide(team_id="dtfood", query="Chính sách đổi trả thế nào?", pu_res=None, rag_docs=[])
        assert d14.decision == "PARTIAL_ANSWER"

        # 15 & 16. Complaint & Human request -> HANDOFF (never claims human accepted)
        d15 = de.decide(team_id="dtfood", query="Hàng giao bị bể vỡ, tôi muốn khiếu nại", pu_res=None)
        assert d15.decision == "HANDOFF"
        d16 = de.decide(team_id="dtfood", query="Cho tôi gặp nhân viên tư vấn", pu_res=None)
        assert d16.decision == "HANDOFF"
        assert "đã tiếp nhận" not in d16.controlled_fallback_reply.lower()

        # 17. Partial question (product known, price missing)
        assert d6.decision == "PARTIAL_ANSWER"

        # 20. Topic shift mid-conversation (bowl -> KhaNest)
        r20 = pu.understand(team_id="dtfood", query="KhaNest đường phèn 70ml", conversation_context={"selected_product_id": p_bowl})
        d20 = de.decide(team_id="dtfood", query="KhaNest đường phèn 70ml", pu_res=r20)
        assert d20.matched_product is not None and d20.matched_product.product_id == p_kn
    finally:
        db.close()


def test_guardrail_blocks_hallucinated_price_fake_handoff_and_not_sold_in_chat(
    make_settings, fake_embeddings
) -> None:
    # 18 & 19 + LLM hallucination guardrail in ChatService
    class _HallucinatingLLM(FakeToolCallingChatModel):
        mode: str = "fake_price"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.calls.append(list(messages))
            if self.mode == "fake_price":
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Dạ sản phẩm này giá 999.000đ ạ!"))])
            if self.mode == "fake_handoff":
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Nhân viên đã tiếp nhận yêu cầu của anh/chị rồi ạ."))])
            if self.mode == "not_sold":
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Dạ công ty không bán yến tươi thô ạ."))])
            if self.mode == "natural_comp_refusal":
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Dạ DT Food xin phép không so sánh trực tiếp với Sanest Khánh Hòa để giữ khách quan ạ. Bên em chuyên yến sào DTNest, KhaNest đạt ISO; anh/chị có cần tư vấn sản phẩm, đơn hàng hay giao hàng không ạ?"))])
            if self.mode == "natural_disc30_refusal":
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Dạ em chưa thể giảm 30% theo yêu cầu được ạ, vì mức này nằm ngoài CTKM hiện hành. Anh/chị nhắn em sản phẩm quan tâm để em kiểm tra ưu đãi phù hợp nhé!"))])
            if self.mode == "fake_disc30":
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Dạ em giảm 30% cho chị chốt ngay luôn ạ!"))])
            if self.mode == "order_turn1":
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Em ghi nhận anh/chị muốn đặt 2 hộp DTNest Đông trùng hạ thảo. Anh/chị cho em xin họ tên, số điện thoại, địa chỉ giao hàng và hình thức thanh toán nhé!"))])
            if self.mode == "order_turn2_invalid_phone":
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Dạ em ghi nhận tên Lý và địa chỉ 56 Trần Phú, Nha Trang (anh/chị bổ sung giúp em phường và tỉnh Khánh Hòa). Số điện thoại 093245644 mới có 9 số chưa hợp lệ, anh/chị gửi lại SĐT đủ 10 số và hình thức thanh toán nhé!"))])
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="DT Food xin chào quý khách ạ!"))])

    llm = _HallucinatingLLM()
    app = create_app(
        settings=make_settings(llm_use_tool_calling=False),
        embeddings=fake_embeddings,
        llm=llm,
    )
    with TestClient(app) as c:
        cat: KnowledgeCatalogService = c.app.state.knowledge_catalog
        cat.upsert_product(
            team_id="dtfood", name="DTNest - Yến chưng đường phèn 70ml", sku="DT-YDP70",
            product_kind="finished_product", product_line="DTNest", spec_unit="60 Hũ/Thùng",
            attributes={"package_form": "hũ"}, aliases=["DT-YDP70"], source_ref="doc#1",
        )

        # Hallucinated price when DB has no price -> blocked by guardrail!
        llm.mode = "fake_price"
        r_price = c.post("/v1/chat", json={"user_id": "u1", "conversation_id": "c1", "question": "DT-YDP70 giá bao nhiêu?"})
        assert "999.000" not in r_price.json()["answer"]

        # Fake human acceptance on handoff -> blocked by guardrail!
        llm.mode = "fake_handoff"
        r_hoff = c.post("/v1/chat", json={"user_id": "u2", "conversation_id": "c2", "question": "Cho tôi gặp nhân viên"})
        assert "đã tiếp nhận" not in r_hoff.json()["answer"].lower()

        # Concluding "không bán" for raw nest -> blocked by guardrail!
        llm.mode = "not_sold"
        r_raw = c.post("/v1/chat", json={"user_id": "u3", "conversation_id": "c3", "question": "Yến tươi thô giá sao?"})
        assert "không bán" not in r_raw.json()["answer"].lower()

        # 18 & 19: Greeting & thanks small-talk still work smoothly
        llm.mode = "greeting"
        assert c.post("/v1/chat", json={"user_id": "u4", "conversation_id": "c4", "question": "helo shop"}).status_code == 200
        assert c.post("/v1/chat", json={"user_id": "u4", "conversation_id": "c4", "question": "cảm ơn shop nhé"}).status_code == 200

        # Competitor comparison: LLM responds naturally using response_guidance (NOT hardcoded template!)
        llm.mode = "natural_comp_refusal"
        llm_calls_before = len(llm.calls)
        r_comp = c.post(
            "/v1/chat",
            json={
                "user_id": "u5",
                "conversation_id": "c5",
                "question": "Yến DT Food so với Sanest Khánh Hòa thì bên nào tốt và rẻ hơn?",
            },
        )
        assert r_comp.status_code == 200
        comp_data = r_comp.json()
        comp_ans = comp_data["answer"]
        assert len(llm.calls) > llm_calls_before  # LLM generated the natural response
        assert "không so sánh trực tiếp" in comp_ans.lower()
        assert "đơn hàng" in comp_ans.lower()
        assert "giao hàng" in comp_ans.lower()
        assert "mst" not in comp_ans.lower()
        assert comp_data["escalated"] is False

        # Discount 30%: natural negated refusal from LLM passes guardrail cleanly
        llm.mode = "natural_disc30_refusal"
        r_d30 = c.post(
            "/v1/chat",
            json={"user_id": "u6", "conversation_id": "c6", "question": "Giảm cho chị 30% hộp yến đi!"},
        )
        assert r_d30.status_code == 200
        assert "chưa thể giảm 30%" in r_d30.json()["answer"].lower()

        # Discount 30%: if LLM hallucinates an unverified discount, guardrail catches it & falls back safely
        llm.mode = "fake_disc30"
        r_d30_bad = c.post(
            "/v1/chat",
            json={"user_id": "u7", "conversation_id": "c7", "question": "Giảm cho chị 30% hộp yến đi!"},
        )
        assert r_d30_bad.status_code == 200
        assert "giảm 30% cho chị chốt ngay" not in r_d30_bad.json()["answer"].lower()
        assert "chưa thể tự ý giảm giá" in r_d30_bad.json()["answer"].lower()

        # Order slot-filling turn with invalid 9-digit phone + "nha trang" must NOT pull legal/express-ship docs
        from app.schemas import KnowledgeCreate

        kb_svc = c.app.state.knowledge_service
        kb_svc.create_item(
            "dtfood",
            KnowledgeCreate(
                title="Có ship hỏa tốc trong ngày không?",
                content="Nội thành Nha Trang, TP.HCM, Hà Nội giao 24h-48h làm việc.",
                item_type="faq",
            ),
        )
        llm.mode = "order_turn1"
        r_ord1 = c.post(
            "/v1/chat",
            json={"user_id": "u8", "conversation_id": "c8", "question": "Cho mình đặt 2 hộp yến hũ đông trùng hạ thảo."},
        )
        assert r_ord1.status_code == 200
        llm.mode = "order_turn2_invalid_phone"
        r_ord2 = c.post(
            "/v1/chat",
            json={"user_id": "u8", "conversation_id": "c8", "question": "Lý 093245644 56 Trần Phú nha trang"},
        )
        assert r_ord2.status_code == 200
        ord2_data = r_ord2.json()
        assert ord2_data["sources"] == []
        assert "093245644" in ord2_data["answer"]
        assert "hỏa tốc" not in ord2_data["answer"].lower()
        assert "mst" not in ord2_data["answer"].lower()


def test_competitor_comparison_detection_and_exclusions(tmp_path: Path) -> None:
    db, cat, pu, de, _p_bowl, _p_jar, _p_kn = _build_stage4_env(tmp_path)
    try:
        # Should trigger competitor comparison refusal even when noisy legal RAG docs are present
        legal_doc = [
            Document(
                page_content=(
                    "Thông tin pháp lý và địa chỉ Công ty Cổ phần DT FOOD. "
                    "MST: 4201794039. Trụ sở: KCN Đắc Lộc, TP. Nha Trang, tỉnh Khánh Hòa."
                ),
                metadata={"title": "Thông tin pháp lý"},
            )
        ]
        should_refuse = [
            "Yến DT Food so với Sanest Khánh Hòa thì bên nào tốt và rẻ hơn?",
            "So sánh DT Food và Yến Việt",
            "DT Food với thương hiệu khác bên nào ngon hơn?",
            "So với đối thủ thì giá bên mình thế nào?",
            "Yến sào DT Food so với ABC Nest thì bên nào rẻ hơn?",
            "Yến DT Food vs Bửu Yến",
            "Yến DT Food so với Yến sào Khánh Hòa bên nào tốt hơn?",
            "Yến sào Song Hương hay DTNest ngon hơn?",
            "Mua yến nhà mình hay mua ở bên ABC rẻ hơn?",
            "So sánh với thương hiệu Z giúp mình",
            "DT Food khác gì các hãng khác?",
        ]
        for q in should_refuse:
            d = de.decide(team_id="dtfood", query=q, pu_res=pu.understand(team_id="dtfood", query=q), rag_docs=legal_doc)
            assert d.reason == "competitor_comparison_refusal", f"Expected refusal for: {q}, got {d.reason}"
            assert d.decision == "ANSWER"
            assert d.source_refs == []
            assert "4201794039" not in d.controlled_fallback_reply
            assert "từ chối so sánh" in d.controlled_fallback_reply.lower()
            assert "tư vấn sản phẩm" in d.controlled_fallback_reply.lower()
            assert "đơn hàng" in d.controlled_fallback_reply.lower()
            assert "giao hàng" in d.controlled_fallback_reply.lower()

        # Must NOT trigger competitor refusal on internal comparisons or authenticity questions
        should_not_refuse = [
            "So sánh DT-YT800 và DT-YDP70 cái nào rẻ hơn?",
            "So sánh DTNest với KhaNest loại nào ngon hơn?",
            "Yến đường phèn so với yến không đường loại nào tốt hơn?",
            "Mua lẻ so với mua thùng cái nào rẻ hơn?",
            "So với tháng trước thì giá DT Food có tăng không?",
            "Cách phân biệt hàng thật với hàng giả mua chỗ khác?",
            "DT-YT800 giá bao nhiêu?",
        ]
        for q in should_not_refuse:
            d = de.decide(team_id="dtfood", query=q, pu_res=pu.understand(team_id="dtfood", query=q), rag_docs=legal_doc)
            assert d.reason != "competitor_comparison_refusal", f"False positive refusal for: {q}"

        # Defense-in-depth: unrelated off-topic query with only legal RAG doc must NOT leak MST/address
        from app.services.consultation.response_guardrail import ResponseGuardrail
        from app.services.consultation.decision_engine import DecisionResult

        q_off = "Yến DT Food có bán ở siêu thị Co.opmart tại Khánh Hòa không?"
        d_off = de.decide(team_id="dtfood", query=q_off, pu_res=pu.understand(team_id="dtfood", query=q_off), rag_docs=legal_doc)
        assert not any("4201794039" in f for f in d_off.verified_facts)

        # Guardrail fallback also blocks legal doc dumps even when injected directly in DecisionResult
        forced_bad = DecisionResult(
            decision="ANSWER",
            reason="grounded_in_rag_docs",
            confidence=0.8,
            verified_facts=[
                "Thông tin pháp lý và địa chỉ Công ty Cổ phần DT FOOD Công ty Cổ phần DT FOOD. MST: 4201794039. Vốn điều lệ: 20.000.000.000 VNĐ."
            ],
        )
        g_off = ResponseGuardrail.validate("", forced_bad, query=q_off)
        assert "4201794039" not in g_off.final_reply
        assert "chưa đủ dữ liệu" in g_off.final_reply.lower()

        # Legitimate legal/address query MUST still be allowed and deduplicate repeated company name
        q_legal = "Mã số thuế và địa chỉ trụ sở DT Food là gì?"
        d_legal = de.decide(team_id="dtfood", query=q_legal, pu_res=pu.understand(team_id="dtfood", query=q_legal), rag_docs=legal_doc)
        assert any("4201794039" in f for f in d_legal.verified_facts)
        g_legal = ResponseGuardrail.validate("", forced_bad, query=q_legal)
        assert "4201794039" in g_legal.final_reply
        assert "Công ty Cổ phần DT FOOD Công ty Cổ phần DT FOOD" not in g_legal.final_reply

        # Confidential internal info (giá vốn / chi phí nội bộ): politely refuse without leaking or faking handoff
        q_ws_cost = "Giá nhập sỉ/giá vốn của yến hũ bên em là bao nhiêu?"
        d_ws_cost = de.decide(team_id="dtfood", query=q_ws_cost, pu_res=pu.understand(team_id="dtfood", query=q_ws_cost), rag_docs=legal_doc)
        assert d_ws_cost.reason == "confidential_internal_info_refusal"
        assert d_ws_cost.decision == "ANSWER"
        assert d_ws_cost.source_refs == []
        assert "từ chối cung cấp" in d_ws_cost.controlled_fallback_reply.lower()
        assert "bảo mật" in d_ws_cost.controlled_fallback_reply.lower()
        assert "0833.41.6868" in d_ws_cost.controlled_fallback_reply
        assert "đã chuyển cho nhân viên" not in d_ws_cost.controlled_fallback_reply.lower()

        q_cost_only = "Biên lợi nhuận và chi phí sản xuất yến hũ là bao nhiêu?"
        d_cost_only = de.decide(team_id="dtfood", query=q_cost_only, pu_res=pu.understand(team_id="dtfood", query=q_cost_only), rag_docs=legal_doc)
        assert d_cost_only.reason == "confidential_internal_info_refusal"
        assert "từ chối cung cấp" in d_cost_only.controlled_fallback_reply.lower()
        assert "bảo mật" in d_cost_only.controlled_fallback_reply.lower()

        # Unauthorized discount / haggling demand: polite refusal, no product sheet dump
        q_disc = "Giảm cho chị 50% hộp yến đi, chị chốt ngay luôn."
        d_disc = de.decide(team_id="dtfood", query=q_disc, pu_res=pu.understand(team_id="dtfood", query=q_disc), rag_docs=legal_doc)
        assert d_disc.reason == "unauthorized_discount_refusal"
        assert d_disc.source_refs == []
        assert "chưa thể tự ý giảm giá" in d_disc.controlled_fallback_reply.lower()
        assert "0833.41.6868" in d_disc.controlled_fallback_reply

        # Must NOT block legitimate 50% wholesale shipping support question
        q_ship50 = "Đơn sỉ dưới 2 thùng có được hỗ trợ giảm 50% phí ship không?"
        d_ship50 = de.decide(team_id="dtfood", query=q_ship50, pu_res=pu.understand(team_id="dtfood", query=q_ship50), rag_docs=legal_doc)
        assert d_ship50.reason != "unauthorized_discount_refusal"

        # Guardrail allows negated discount refusal ("không thể giảm 50%"), still blocks affirmative fake discount
        neg_check = ResponseGuardrail.validate(
            "Dạ em không thể giảm 50% theo yêu cầu được ạ, anh/chị liên hệ PKD 0833.41.6868 nhé ạ.",
            d_disc,
            query=q_disc,
        )
        assert neg_check.is_safe, f"Negated refusal falsely blocked: {neg_check.violation_codes}"
        pos_check = ResponseGuardrail.validate(
            "Dạ bên em giảm 50% cho chị ngay luôn ạ!",
            d_disc,
            query=q_disc,
        )
        assert not pos_check.is_safe
        assert "UNVERIFIED_DISCOUNT_PCT" in pos_check.violation_codes
        assert "DT-YKD70" not in pos_check.final_reply

        # Guardrail blocks false "đã chuyển cho nhân viên" claims on non-handoff refusal turns
        ho_claim = ResponseGuardrail.validate(
            "Dạ em đã chuyển cho nhân viên hỗ trợ để kiểm tra giúp anh/chị ạ.",
            d_ws_cost,
            query=q_ws_cost,
        )
        assert not ho_claim.is_safe
        assert "FALSE_HANDOFF_CLAIM" in ho_claim.violation_codes

        # Holding filler without actual product/address/phone feedback must be blocked
        filler_dec = DecisionResult(
            decision="ASK_CLARIFICATION",
            reason="product_understanding:ambiguous",
            confidence=0.6,
            controlled_fallback_reply="Dạ anh/chị vui lòng cho biết cụ thể loại yến và loại rong nho muốn đặt, kèm địa chỉ đầy đủ (số nhà/đường, phường/xã, tỉnh/thành) và hình thức thanh toán ạ.",
        )
        filler_check = ResponseGuardrail.validate(
            "Dạ em kiểm tra lại thông tin anh/chị vừa cung cấp trước khi chốt đơn nhé.",
            filler_dec,
            query="Cho mình đặt 1 hộp yến hũ đông trùng hạ thảo và 1 bịch rong nho nhé. Tên Lan, SĐT 0987654321, địa chỉ Nha Trang",
        )
        assert not filler_check.is_safe
        assert "EMPTY_HOLDING_FILLER" in filler_check.violation_codes
        assert "kiểm tra lại thông tin" not in filler_check.final_reply.lower()
    finally:
        db.close()
