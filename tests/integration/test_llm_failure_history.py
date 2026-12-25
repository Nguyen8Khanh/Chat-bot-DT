"""Regression tests for BUG-05 persisting chat history when LLM fails completely."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import FakeToolCallingChatModel


def test_llm_crash_still_persists_user_and_fallback_history(
    make_settings: Any,
    fake_embeddings: Any,
) -> None:
    class _CrashLLM(FakeToolCallingChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise RuntimeError("Simulated total LLM outage")

    app = create_app(
        settings=make_settings(llm_use_tool_calling=True, llm_max_retries=1),
        embeddings=fake_embeddings,
        llm=_CrashLLM(),
    )
    with TestClient(app) as client:
        u, c = "u_crash", "c_crash"
        r = client.post("/v1/chat", json={"user_id": u, "conversation_id": c, "question": "bán 2 thố yến tươi 800g"})
        assert r.status_code == 200
        assert "đang bận một chút" in r.json()["answer"]

        msgs = app.state.db.get_recent_messages("dtfood", u, c, limit=10)
        assert len(msgs) == 2
        assert msgs[0]["role"] == "user"
        assert msgs[0]["content"] == "bán 2 thố yến tươi 800g"
        assert msgs[1]["role"] == "assistant"
        assert "đang bận một chút" in msgs[1]["content"]
        assert app.state.order_service.list_orders_with_outbox("dtfood") == []
