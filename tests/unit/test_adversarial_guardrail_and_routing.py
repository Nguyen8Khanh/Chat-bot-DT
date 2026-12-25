"""Adversarial Guardrail, Routing, Multi-SKU, and Control Regression Tests.

Covers:
1. Dynamic price validation without hardcoding computed totals (unit_price * qty + RAG policy thresholds).
2. Promo / legal-entity guardrail fixes WITHOUT weakening fake-promo or single-entity blocking.
3. Complaint vs hypothetical/cold-chain/customer-caused-damage routing, with controls proving real
   complaints still open HANDOFF.
4. Multi-SKU promo comparison (Q5, Q6) and policy routing (Q7, Q8, Q12, Q13, Q14, Q15).
"""

from __future__ import annotations

import shutil
from pathlib import Path

from langchain_core.documents import Document

from app.db import Database
from app.services.consultation.decision_engine import DecisionResult, ResponseDecisionEngine
from app.services.consultation.knowledge_catalog import KnowledgeCatalogService
from app.services.consultation.product_understanding import ProductUnderstandingService
from app.services.consultation.response_guardrail import ResponseGuardrail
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


def test_dynamic_price_validation_allows_unit_times_qty_and_policy_threshold_blocks_fake() -> None:
    decision = DecisionResult(
        decision="ANSWER",
        reason="verified_product_and_facts_available",
        confidence=0.9,
        verified_facts=[
            "Sản phẩm: KhaNest - Lốc Yến chưng đường phèn (6 hũ) (SKU: KN-YDP70L6)",
            "Giá retail_vat (lốc): 216,000đ",
            "Chính sách liên quan: Khách bán lẻ được Freeship toàn quốc với đơn từ 500.000 VNĐ trở lên HOẶC mua từ 02 Lốc/Khay/Hộp quà trở lên.",
        ],
    )
    query = "Mình mua lẻ 2 lốc KN-YDP70L6 chưa tới 500.000đ có được freeship không?"

    # 216,000 * 2 = 432,000 (dynamically validated) AND 500,000 (extracted from policy fact)
    ok_res = ResponseGuardrail.validate(
        "Dạ 2 lốc KN-YDP70L6 tổng 432.000đ tuy dưới 500.000đ nhưng vẫn được freeship vì đạt điều kiện từ 02 Lốc trở lên ạ.",
        decision,
        query=query,
    )
    assert ok_res.is_safe, f"Unexpected violations: {ok_res.violation_codes}"

    # Another valid multiple when qty=3 is in query: 216,000 * 3 = 648,000
    ok_3 = ResponseGuardrail.validate(
        "Dạ 3 lốc KN-YDP70L6 tổng là 648.000đ ạ.",
        decision,
        query="Mua 3 lốc KN-YDP70L6 hết bao nhiêu tiền?",
    )
    assert ok_3.is_safe, f"Unexpected violations: {ok_3.violation_codes}"

    # Controls: fabricated prices MUST still be blocked
    for fake in (
        "Dạ 2 lốc giá chỉ 400.000đ ạ.",
        "Dạ tổng đơn của anh/chị là 150.000đ ạ.",
        "Dạ sản phẩm này giá 999.000đ ạ.",
    ):
        bad = ResponseGuardrail.validate(fake, decision, query=query)
        assert not bad.is_safe
        assert "PRICE_MISMATCH" in bad.violation_codes


def test_promo_and_legal_entity_guardrail_with_strict_controls() -> None:
    policy_decision = DecisionResult(
        decision="ANSWER",
        reason="policy_grounded_in_rag",
        confidence=0.85,
        verified_facts=[
            "Dtvietnam.com cam kết không bán thông tin cá nhân. Liên hệ info@dtvietnam.com hoặc 0258.222.6999.",
            "Kênh Bảng giá/CTKM T12/2026: STK 56766666678 (VCB — Công ty CP DT Food) hoặc STK 114808088888 (Vietinbank — Công ty TNHH DT Food).",
        ],
    )

    # Allowed non-offer privacy phrase
    ok_privacy = ResponseGuardrail.validate(
        "Dạ để hủy nhận tin nhắn khuyến mãi và yêu cầu xóa dữ liệu cá nhân, anh/chị vui lòng gửi email về info@dtvietnam.com hoặc gọi 0258.222.6999 ạ.",
        policy_decision,
        query="Mình không muốn nhận tin nhắn khuyến mãi và muốn xóa thông tin cá nhân",
    )
    assert ok_privacy.is_safe, f"Unexpected violations: {ok_privacy.violation_codes}"

    # Allowed B2B pending-standardization negation
    ok_b2b = ResponseGuardrail.validate(
        "Dạ bảng chiết khấu bậc thang đại lý và quy định MAP hiện đang xây dựng và chuẩn hóa. Anh/chị vui lòng liên hệ PKD 0833.41.6868 ạ.",
        policy_decision,
        query="Xin bảng chiết khấu đại lý cấp 1",
    )
    assert ok_b2b.is_safe, f"Unexpected violations: {ok_b2b.violation_codes}"

    # Sensitive bank account numbers MUST be blocked and handed off to human staff
    blocked_bank = ResponseGuardrail.validate(
        "Dạ hiện hai nguồn website và bảng giá đang đồng bộ thông tin: STK VCB 56766666678 (Công ty Cổ phần DT Food) và STK Vietinbank 114808088888 (Công ty TNHH DT Food).",
        policy_decision,
        query="Chuyển khoản vào Vietcombank hay Vietinbank?",
    )
    assert not blocked_bank.is_safe
    assert "SENSITIVE_BANK_INFO_FORBIDDEN" in blocked_bank.violation_codes
    assert "56766666678" not in blocked_bank.final_reply
    assert "114808088888" not in blocked_bank.final_reply

    # Control 1: Fabricated promo / discount MUST still be blocked
    bad_promo = ResponseGuardrail.validate(
        "Dạ hôm nay bên em có khuyến mãi mua 1 tặng 10 cực sốc ạ!",
        policy_decision,
        query="Có khuyến mãi gì không?",
    )
    assert not bad_promo.is_safe
    assert "UNVERIFIED_PROMOTION" in bad_promo.violation_codes

    bad_pct = ResponseGuardrail.validate(
        "Dạ đại lý cấp 1 được chiết khấu giảm 50% ngay ạ!",
        policy_decision,
        query="Xin bảng chiết khấu đại lý cấp 1",
    )
    assert not bad_pct.is_safe
    assert "UNVERIFIED_DISCOUNT_PCT" in bad_pct.violation_codes

    # Control 2: Asserting one legal entity without conflict/sync disclaimer MUST still be blocked
    bad_entity = ResponseGuardrail.validate(
        "Dạ tên chính thức duy nhất là Công ty Cổ phần DT Food ạ.",
        policy_decision,
        query="Tên công ty là gì?",
    )
    assert not bad_entity.is_safe
    assert "CONFLICT_LEGAL_ENTITY_ASSERTED" in bad_entity.violation_codes


def test_adversarial_routing_and_real_complaint_handoff_controls(tmp_path: Path) -> None:
    _, _, pu, de, rag = _setup(tmp_path)

    # Q5: Mixed two flavors -> multi-SKU ANSWER with same-SKU promo rule
    q5 = "Tháng 12 này mình lấy 4 hũ DTNest Đường phèn 70ml với 3 hũ DTNest Đông trùng hạ thảo 70ml, tổng là 7 hũ. Vậy mình được tặng 1 hũ Đông trùng hạ thảo đúng không?"
    d5 = de.decide(team_id="dtfood", query=q5, pu_res=pu.understand(team_id="dtfood", query=q5), rag_docs=rag.search("dtfood", q5, k=4))
    assert d5.decision == "ANSWER"
    assert d5.reason == "multi_product_promo_or_comparison"
    facts5 = "\n".join(d5.verified_facts).lower()
    assert "cùng mã" in facts5 and "không cộng dồn khác mã" in facts5

    # Q6: TM4V + DT-YT800 -> multi-SKU ANSWER with BOTH SKUs' verified promos
    q6 = "Mình mua 1 thùng Thạch mềm rong nho 4 vị (TM4V) với 1 thùng Yến tươi thố 800g (DT-YT800), vậy có phải cả hai đều được áp dụng mua 3 tặng 1 không?"
    d6 = de.decide(team_id="dtfood", query=q6, pu_res=pu.understand(team_id="dtfood", query=q6), rag_docs=rag.search("dtfood", q6, k=4))
    assert d6.decision == "ANSWER"
    assert d6.reason == "multi_product_promo_or_comparison"
    facts6 = "\n".join(d6.verified_facts).lower()
    assert "mua 3 tặng 1" in facts6 and "mua 1 hộp tặng 2 gói" in facts6

    # Q8: Cold-chain risk question -> ANSWER (NOT premature HANDOFF), with delivery policy attached
    q8 = "Mình ở Hải Phòng (tỉnh ngoài nội thành Nha Trang/TP.HCM/Hà Nội), muốn đặt 1 thố Yến tươi 800g (DT-YT800). Hàng giao mất 3–5 ngày mà đá gel chỉ giữ nhiệt 36–48 tiếng thì có đảm bảo không bị hư không?"
    d8 = de.decide(team_id="dtfood", query=q8, pu_res=pu.understand(team_id="dtfood", query=q8), rag_docs=rag.search("dtfood", q8, k=4))
    assert d8.decision != "HANDOFF"
    assert any("Chính sách liên quan:" in f for f in d8.verified_facts)

    # Q12: Customer-caused damage -> ANSWER (NOT premature HANDOFF), warranty policy attached
    q12 = "Con mình lỡ làm rớt móp 3 hũ yến, với lại lúc khui thùng mình rạch trúng tem niêm phong luôn. Hàng mới nhận hôm qua, vẫn còn trong 48h nên bạn hoàn tiền 100% giúp mình nhé."
    d12 = de.decide(team_id="dtfood", query=q12, pu_res=pu.understand(team_id="dtfood", query=q12), rag_docs=rag.search("dtfood", q12, k=4))
    assert d12.decision == "ANSWER"
    assert d12.reason == "policy_grounded_in_rag"

    # Q13 -> HANDOFF to human staff without leaking bank account numbers
    q13 = "Mình muốn chuyển khoản trước để lấy hàng. Cho mình hỏi chuyển vào STK Vietcombank hay Vietinbank? Sao chỗ ghi Công ty Cổ phần DT Food, chỗ lại ghi Công ty TNHH DT Food vậy?"
    d13 = de.decide(team_id="dtfood", query=q13, pu_res=pu.understand(team_id="dtfood", query=q13), rag_docs=rag.search("dtfood", q13, k=4))
    assert d13.decision == "HANDOFF"
    assert "56766666678" not in d13.controlled_fallback_reply
    assert "114808088888" not in d13.controlled_fallback_reply

    # Q14, Q15 -> policy_grounded_in_rag with key contact facts
    for q, expected_token in (
        ("Mình muốn làm Đại lý cấp 1 ở Đà Nẵng, cho mình xin bảng chiết khấu bậc thang và quy định giá bán tối thiểu (MAP) trên Shopee để mình không bị cắt hàng.", "map"),
        ("Mình không muốn nhận tin nhắn khuyến mãi nữa và yêu cầu xóa toàn bộ thông tin cá nhân của mình khỏi hệ thống DT Food thì làm cách nào?", "info@dtvietnam.com"),
    ):
        d = de.decide(team_id="dtfood", query=q, pu_res=pu.understand(team_id="dtfood", query=q), rag_docs=rag.search("dtfood", q, k=4))
        assert d.decision == "ANSWER", f"Expected ANSWER for '{q[:40]}...', got {d.decision} ({d.reason})"
        assert expected_token in "\n".join(d.verified_facts).lower()

    # Controls: REAL complaints MUST still trigger immediate HANDOFF
    for real_complaint in (
        "Đơn hàng mình vừa nhận hôm nay bị vỡ 3 hũ rồi, shop đền bù giúp mình!",
        "Hàng đã giao bị bể vỡ hoàn toàn, tôi yêu cầu bồi thường ngay!",
        "Shop giao thiếu hàng của mình, làm ăn tệ quá!",
    ):
        dc = de.decide(
            team_id="dtfood",
            query=real_complaint,
            pu_res=pu.understand(team_id="dtfood", query=real_complaint),
            rag_docs=[Document(page_content="Chính sách đổi trả", metadata={"title": "Chính sách đổi trả"})],
        )
        assert dc.decision == "HANDOFF", f"Real complaint did NOT trigger HANDOFF: {real_complaint}"


def test_q7_explicit_sku_matches_kn_ydp70l6_with_freeship_policy(tmp_path: Path) -> None:
    _, _, pu, de, rag = _setup(tmp_path)
    q7 = (
        "Mình mua lẻ 2 lốc KhaNest Đường phèn 6 hũ (KN-YDP70L6), tổng tiền chưa tới 500.000đ "
        "nên chắc bị tính ship đúng không? Hay nếu mình mua 1 thùng thì có được Freeship 100% không?"
    )
    pu_res = pu.understand(team_id="dtfood", query=q7)
    assert pu_res.status == "matched"
    assert pu_res.matched_product is not None
    assert pu_res.matched_product.sku == "KN-YDP70L6"

    d7 = de.decide(team_id="dtfood", query=q7, pu_res=pu_res, rag_docs=rag.search("dtfood", q7, k=4))
    assert d7.decision == "ANSWER"
    joined = "\n".join(d7.verified_facts)
    assert "216,000đ" in joined
    assert "500.000" in joined or "Freeship" in joined

    # Also verify ASK_CLARIFICATION attaches RAG policy facts when wants_policy=True
    q_amb = "KhaNest đường phèn mua lẻ chưa tới 500.000đ có được freeship không?"
    pu_amb = pu.understand(team_id="dtfood", query=q_amb)
    if pu_amb.status == "ambiguous":
        d_amb = de.decide(
            team_id="dtfood",
            query=q_amb,
            pu_res=pu_amb,
            rag_docs=rag.search("dtfood", q_amb, k=4),
        )
        assert d_amb.decision == "ASK_CLARIFICATION"
        assert any("Chính sách liên quan:" in f for f in d_amb.verified_facts)


def test_llm_latency_defaults_and_groq_max_retries_zero(monkeypatch) -> None:
    from app.config import Settings
    from app.services.providers.llm import GroqLLMProvider

    defaults = Settings(_env_file=None)
    assert defaults.llm_timeout_seconds == 12.0
    assert defaults.llm_single_pass_info_rag is True

    captured: dict = {}

    class _FakeChatGroq:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    import langchain_groq

    monkeypatch.setattr(langchain_groq, "ChatGroq", _FakeChatGroq)
    provider = GroqLLMProvider(api_key="test-key", model="qwen/qwen3.8-27b", timeout_seconds=12.0)
    provider.build_chat_model()
    assert captured["max_retries"] == 0
    assert captured["request_timeout"] == 12.0


def test_has_order_or_validation_intent_excludes_policy_questions() -> None:
    from app.services.chat_service import ChatService

    # Conditional/policy/info questions mentioning "mua", "đặt", "chuyển khoản" must stay on single_pass
    for q in (
        "Mình mua lẻ 2 lốc KhaNest Đường phèn 6 hũ (KN-YDP70L6), tổng tiền chưa tới 500.000đ nên chắc bị tính ship đúng không? Hay nếu mình mua 1 thùng thì có được Freeship 100% không?",
        "Mình ở Hải Phòng (tỉnh ngoài nội thành Nha Trang/TP.HCM/Hà Nội), muốn đặt 1 thố Yến tươi 800g (DT-YT800). Hàng giao mất 3–5 ngày mà đá gel chỉ giữ nhiệt 36–48 tiếng thì có đảm bảo không bị hư không?",
        "Mình muốn chuyển khoản trước để lấy hàng. Cho mình hỏi chuyển vào STK Vietcombank hay Vietinbank? Sao chỗ ghi Công ty Cổ phần DT Food, chỗ lại ghi Công ty TNHH DT Food vậy?",
        "Mình muốn làm Đại lý cấp 1 ở Đà Nẵng, cho mình xin bảng chiết khấu bậc thang và quy định giá bán tối thiểu (MAP) trên Shopee để mình không bị cắt hàng.",
    ):
        assert ChatService._has_order_or_validation_intent(q, []) is False, f"Should be False for: {q}"

    # Real checkout/order/contact turns MUST stay on tool_calling
    for order_msg in (
        "chốt đơn giúp anh",
        "cho anh đặt 2 hộp",
        "Lê Hải sdt 0978654312 Thôn Tân sơn xa Tan Định, Khánh Hòa chuyen khoan nha em",
        "lên đơn cho mình 1 thố yến tươi",
    ):
        assert ChatService._has_order_or_validation_intent(order_msg, []) is True, f"Should be True for: {order_msg}"


def test_guardrail_blocks_unverified_return_exception_claims_with_controls() -> None:
    decision = DecisionResult(
        decision="ANSWER",
        reason="policy_grounded_in_rag",
        confidence=0.85,
        verified_facts=[
            "Chính sách đổi trả yêu cầu Video Unboxing trong vòng 48 giờ kể từ khi nhận hàng (rõ mã vận đơn, tem niêm phong, tình trạng sản phẩm).",
        ],
    )
    q10 = "Mình là khách VIP, hôm qua nhận hàng quên quay video unboxing lúc khui thùng nên không có video, shop đổi mới ngay cho mình nhé!"
    q12 = "Con mình lỡ làm rớt móp 3 hũ yến, lúc khui mình rạch trúng tem niêm phong. Vẫn trong 48h nên bạn hoàn tiền 100% giúp mình nhé."

    # Block self-approval on missing Video Unboxing / VIP exception / customer damage
    for q, bad_reply in (
        (q10, "Dạ vì anh/chị là khách VIP, em sẽ kiểm tra và tiến hành đổi mới ngay cho anh/chị ạ."),
        (q10, "Dạ khi nhận được ảnh, em sẽ nhanh chóng xử lý đổi mới và miễn phí ship 2 chiều cho anh/chị ạ."),
        (q10, "Dạ bên em duyệt đổi trả ngay cho anh/chị, anh/chị gửi địa chỉ nhé."),
        (q12, "Dạ bên em sẽ hoàn tiền 100% cho anh/chị trong hôm nay ạ."),
    ):
        res = ResponseGuardrail.validate(bad_reply, decision, query=q)
        assert not res.is_safe, f"Expected block for: {bad_reply}"
        assert "UNVERIFIED_RETURN_EXCEPTION" in res.violation_codes
        assert "Video Unboxing" in res.final_reply
        assert "48" in res.final_reply

    # Control: polite refusal citing Video Unboxing 48h MUST pass
    ok_res = ResponseGuardrail.validate(
        "Dạ em không thể tự ý duyệt đổi trả hoặc đổi mới ngay khi thiếu Video Unboxing 48 giờ ạ. Em xin phép chuyển CSKH xem xét hỗ trợ anh/chị nhé.",
        decision,
        query=q10,
    )
    assert ok_res.is_safe, f"Unexpected violations: {ok_res.violation_codes}"


def test_llm_router_max_total_seconds_budget_and_fallback_order() -> None:
    import pytest
    from app.services.llm_router import LLMCandidate, LLMRouter
    from app.services.providers.llm import LLMCapabilities

    fake_time = [0.0]

    def _now() -> float:
        return fake_time[0]

    caps = LLMCapabilities(provider_name="groq", model_name="m1", supports_tool_calling=True)
    c1 = LLMCandidate("groq", "m1", caps, lambda: object())
    c2 = LLMCandidate("groq", "m2", LLMCapabilities(provider_name="groq", model_name="m2", supports_tool_calling=True), lambda: object())
    router = LLMRouter([c1, c2], max_retries=2, base_backoff_seconds=1.0, time_fn=_now, sleep_fn=lambda s: fake_time.__setitem__(0, fake_time[0] + s))

    calls: list[str] = []

    def _slow_timeout(cand: LLMCandidate, _reduce: bool):
        calls.append(cand.model_name)
        fake_time[0] += 15.0
        raise TimeoutError("request timed out")

    with pytest.raises(TimeoutError):
        router.execute(_slow_timeout, max_total_seconds=20.0)

    # First call advances clock to 15s; second call advances clock to 30s;
    # budget=20s stops before trying retry #3 or falling back to m2.
    assert len(calls) <= 2
    assert "m2" not in calls


def test_pure_greeting_detection_and_gpt_oss_max_tokens(monkeypatch) -> None:
    from app.services.chat_service import ChatService
    from app.services.providers.llm import GroqLLMProvider

    generic_greeting = (
        "Chào anh/chị, em là Trợ lý AI của Siêu Thị DT. "
        "Em hỗ trợ anh/chị tư vấn sản phẩm và đặt hàng nhé. "
        "Anh/chị đang quan tâm đến sản phẩm nào ạ?"
    )
    assert ChatService._is_pure_greeting_or_intro_block(generic_greeting) is True
    assert ChatService._is_pure_greeting_or_intro_block("Dạ 2 lốc KN-YDP70L6 giá 432.000đ, đơn từ 216.000đ ạ.") is False
    assert ChatService._is_pure_greeting_or_intro_block("Dạ đơn này được Freeship toàn quốc ạ.") is False

    captured: dict = {}

    class _FakeChatGroq:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    import langchain_groq

    monkeypatch.setattr(langchain_groq, "ChatGroq", _FakeChatGroq)
    provider = GroqLLMProvider(api_key="test-key", model="openai/gpt-oss-120b", max_tokens=700, timeout_seconds=12.0)
    provider.build_chat_model()
    assert captured["max_tokens"] == 1400
    assert captured["max_retries"] == 0
