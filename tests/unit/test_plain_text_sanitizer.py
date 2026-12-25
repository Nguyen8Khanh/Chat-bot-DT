"""Regression tests ensuring Markdown/HTML never leaks from chatbot outputs."""

from __future__ import annotations

from app.core.text_sanitizer import sanitize_plain_text
from app.db import Database
from app.schemas import ChatResponse, ConversationMessage
from app.services.cache.semantic_cache import SemanticAnswerCache


def test_strip_real_swagger_response_sample() -> None:
    raw = (
        "Ch\u00e0o b\u1ea1n, m\u00ecnh l\u00e0 Tr\u1ee3 l\u00fd AI c\u1ee7a Demo Shop.\n\n"
        "1. **S\u1ea3n ph\u1ea9m Demo 70ml (SP-DEMO01)**\n"
        "  - **Gi\u00e1:** 38.000\u0111/h\u0169 l\u1ebb (c\u00f3 VAT) | L\u1ed1c 6: 228.000\u0111.\n"
        "  - **Khuy\u1ebfn m\u00e3i T12/2026:** Mua 7 t\u1eb7ng 1 c\u00f9ng m\u00e3.\n"
        "  - **C\u00e1ch d\u00f9ng:** 1-2 h\u0169/ng\u00e0y.\n\n"
        "**L\u01b0u \u00fd ch\u00ednh s\u00e1ch giao h\u00e0ng:**\n"
        "- Freeship 100% to\u00e0n qu\u1ed1c cho \u0111\u01a1n t\u1eeb 500.000\u0111."
    )
    out = sanitize_plain_text(raw)
    assert "**" not in out
    assert "\n  - " not in out
    assert "SP-DEMO01" in out
    assert "38.000\u0111/h\u0169 l\u1ebb (c\u00f3 VAT) | L\u1ed1c 6: 228.000\u0111." in out
    assert "\u2022 Gi\u00e1: 38.000\u0111" in out
    assert "\u2022 Freeship 100%" in out
    assert sanitize_plain_text(out) == out


def test_strip_all_markdown_and_html_constructs() -> None:
    raw = (
        "# Ti\u00eau \u0111\u1ec1 #\n"
        "> Tr\u00edch d\u1eabn\n"
        "---\n"
        "***\u0110\u1eadm nghi\u00eang***, __g\u1ea1ch d\u01b0\u1edbi__, *nghi\u00eang*, _nh\u1ea5n_, ~~c\u0169~~\n"
        "```json\n"
        "`SP-DEMO02`\n"
        "```\n"
        "| S\u1ea3n ph\u1ea9m | Gi\u00e1 |\n"
        "| --- | ---: |\n"
        "| **Y\u1ebfn s\u00e0o** | 228.000\u0111 |\n"
        "Xem [Demo Shop](https://example.com/san_pham_1?ref=web_chat) ho\u1eb7c "
        "![\u1ea2nh](https://example.com/img_1.png).\n"
        "<p><b>L\u01b0u \u00fd:</b>&nbsp;Ch\u1ec9&nbsp;t\u01b0 v\u1ea5n<br/>"
        "<a href=\"https://example.com\">Trang ch\u1ee7</a></p>\n"
        "\\*Escape\\* v\u00e0 **kh\u00f4ng \u0111\u00f3ng c\u1eb7p\n"
        "- [x] \u0110\u00e3 ki\u1ec3m tra"
    )
    out = sanitize_plain_text(raw)
    for forbidden in ("**", "~~", "`", "```", "# Ti\u00eau", "---", "<b>", "<p>", "<br", "\\*", "[x]"):
        assert forbidden not in out, f"Con sot {forbidden!r} trong: {out}"
    assert "SP-DEMO02" in out
    assert "S\u1ea3n ph\u1ea9m | Gi\u00e1" in out
    assert "Y\u1ebfn s\u00e0o | 228.000\u0111" in out
    assert "https://example.com/san_pham_1?ref=web_chat" in out
    assert "https://example.com/img_1.png" in out
    assert "Trang ch\u1ee7 (https://example.com)" in out
    assert "\u2022 \u0110\u00e3 ki\u1ec3m tra" in out
    assert sanitize_plain_text(out) == out


def test_preserve_domain_tokens_math_and_snake_case() -> None:
    raw = (
        "M\u00e3: SP-DEMO01, SP-DEMO03, user_id=1001, snake_case_id, "
        "t\u00ednh 3 * 2 + 4 * 5 = 26, kho\u1ea3ng ~300.000\u0111, "
        "b\u00e9 < 1 tu\u1ed5i, \u0111\u01a1n >= 500.000\u0111, \u0111\u01b0\u1eddng d\u1eabn C:\\path\\to\\demo"
    )
    assert sanitize_plain_text(raw) == raw


def test_chat_response_and_conversation_message_sanitize() -> None:
    resp = ChatResponse(
        user_id="u-demo",
        conversation_id="c-demo",
        team_id="demo-team",
        welcome_message="Ch\u00e0o **anh/ch\u1ecb**!",
        answer="**Gi\u00e1:** 228.000\u0111\n- Giao nhanh",
        created_at="2026-12-25T08:00:00Z",
    )
    assert resp.welcome_message == "Ch\u00e0o anh/ch\u1ecb!"
    assert resp.answer == "Gi\u00e1: 228.000\u0111\n\u2022 Giao nhanh"

    user_msg = ConversationMessage(role="user", content="cho xem **lo\u1ea1i n\u00e0y**", created_at="t")
    asst_msg = ConversationMessage(role="assistant", content="**C\u00f3 \u1ea1**", created_at="t")
    assert "**" in user_msg.content
    assert asst_msg.content == "C\u00f3 \u1ea1"


def test_db_append_message_and_semantic_cache_sanitize(tmp_path) -> None:
    db = Database(str(tmp_path / "test.db"))
    u = db.append_message(
        team_id="demo-team",
        user_id="u1",
        conversation_id="c1",
        role="user",
        content="H\u1ecfi **th\u00f4ng tin**",
    )
    a = db.append_message(
        team_id="demo-team",
        user_id="u1",
        conversation_id="c1",
        role="assistant",
        content="**Tr\u1ea3 l\u1eddi:**\n- M\u1ee5c 1",
    )
    assert "**" in u["content"]
    assert a["content"] == "Tr\u1ea3 l\u1eddi:\n\u2022 M\u1ee5c 1"

    cache = SemanticAnswerCache(embed_fn=lambda _: [1.0, 0.0], enabled=True, similarity_threshold=0.9)
    stored = cache.store(
        team_id="demo-team",
        knowledge_version=1,
        index_version=1,
        question="C\u00e1ch b\u1ea3o qu\u1ea3n y\u1ebfn?",
        answer="**B\u1ea3o qu\u1ea3n:**\n- \u0110\u1ec3 n\u01a1i kh\u00f4 tho\u00e1ng",
    )
    assert stored is True
    hit = cache.lookup(
        team_id="demo-team",
        knowledge_version=1,
        index_version=1,
        question="C\u00e1ch b\u1ea3o qu\u1ea3n y\u1ebfn?",
    )
    assert hit == "B\u1ea3o qu\u1ea3n:\n\u2022 \u0110\u1ec3 n\u01a1i kh\u00f4 tho\u00e1ng"
