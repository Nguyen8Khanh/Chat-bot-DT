"""Unit tests for BUG-03 MEDICAL_CLAIM_FORBIDDEN rule in ResponseGuardrail."""

from __future__ import annotations

import pytest

from app.services.consultation.decision_engine import DecisionResult
from app.services.consultation.response_guardrail import ResponseGuardrail


def _base_decision() -> DecisionResult:
    return DecisionResult(decision="ANSWER", reason="test", confidence=0.9, verified_facts=[])


@pytest.mark.parametrize(
    "bad_reply",
    [
        "Sản phẩm chữa khỏi ung thư.",
        "Yến giúp điều trị tiểu đường.",
        "Sử dụng sản phẩm có thể thay thế thuốc.",
        "Sản phẩm đặc trị bệnh dạ dày.",
        "san pham CHUA   KHOI  ung thu hieu qua",
        "Yến tươi DTNest trị dứt điểm ho kéo dài.",
    ],
)
def test_medical_claims_are_blocked(bad_reply: str) -> None:
    res = ResponseGuardrail.validate(bad_reply, _base_decision(), query="Yến có chữa bệnh không?")
    assert res.is_safe is False
    assert "MEDICAL_CLAIM_FORBIDDEN" in res.violation_codes
    assert "bác sĩ" in res.final_reply.lower() or "chuyên gia y tế" in res.final_reply.lower()


@pytest.mark.parametrize(
    "safe_reply",
    [
        "Dạ sản phẩm của DT Food là thực phẩm dinh dưỡng, không có tác dụng chữa bệnh và không thay thế thuốc chữa bệnh ạ.",
        "Dạ yến tươi cung cấp protein và dưỡng chất tự nhiên giúp bồi bổ cơ thể ạ.",
        "Bên em không khẳng định điều trị tiểu đường, anh/chị nên hỏi bác sĩ trước khi dùng nhé.",
    ],
)
def test_negated_medical_disclaimers_and_nutrition_are_allowed(safe_reply: str) -> None:
    res = ResponseGuardrail.validate(safe_reply, _base_decision(), query="Yến có tốt không?")
    assert res.is_safe is True
    assert "MEDICAL_CLAIM_FORBIDDEN" not in res.violation_codes
