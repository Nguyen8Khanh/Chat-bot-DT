"""Stage 3 ConversationContextManager: structured, TTL-scoped, team/user-isolated context."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import re
from typing import Any

from app.db import Database, utc_now_iso
from app.services.rag_service import strip_vietnamese_accents


def _safe_json_list(raw: Any) -> list[str]:
    if not raw or not isinstance(raw, str):
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(x) for x in parsed if x is not None]
    except json.JSONDecodeError:
        pass
    return []


def _strip_pii_for_summary(text: str) -> str:
    """Remove phone numbers before storing a brief non-PII topic summary."""
    cleaned = re.sub(r"(?<!\d)0\d{8,10}(?!\d)", "[SĐT]", text or "")
    return cleaned.strip()[:300]


class ConversationContextManager:
    """Persists structured multi-turn consultation context isolated by (team_id, user_id, conversation_id)."""

    def __init__(self, db: Database, *, default_ttl_hours: float = 6.0) -> None:
        self.db = db
        self.default_ttl_hours = max(0.1, float(default_ttl_hours))

    @staticmethod
    def detect_intent(query: str) -> str:
        ascii_lower = strip_vietnamese_accents(query or "").lower()
        if any(k in ascii_lower for k in ("nhan vien", "tu van vien", "gap nguoi", "ho tro truc tiep", "khieu nai")):
            return "handoff_intent"
        if any(k in ascii_lower for k in ("dat hang", "dat don", "chot don", "mua ")):
            return "order_intent"
        if any(k in ascii_lower for k in ("ship", "giao hang", "doi tra", "thanh toan", "bao quan")):
            return "policy_inquiry"
        if re.search(r"\bgia\b", ascii_lower) or any(k in ascii_lower for k in ("bao nhieu", "nhieu tien", "menu")):
            return "price_inquiry"
        if any(k in ascii_lower for k in ("khuyen mai", "uu dai", "giam gia", "tang")):
            return "promotion_inquiry"
        return "product_inquiry"

    def get_context(
        self,
        team_id: str,
        user_id: str,
        conversation_id: str,
    ) -> dict[str, Any] | None:
        """Fetch active, non-expired context for a specific (team_id, user_id, conversation_id)."""
        now = utc_now_iso()
        with self.db._lock:
            conn = self.db._connect()
            try:
                row = conn.execute(
                    """
                    SELECT * FROM conversation_contexts
                    WHERE team_id = ? AND user_id = ? AND conversation_id = ?
                      AND expires_at > ?
                    """,
                    (team_id, user_id, conversation_id, now),
                ).fetchone()
                if row is None:
                    return None
                return {
                    "team_id": str(row["team_id"]),
                    "user_id": str(row["user_id"]),
                    "conversation_id": str(row["conversation_id"]),
                    "current_intent": str(row["current_intent"]),
                    "current_topic": str(row["current_topic"]),
                    "mentioned_products": _safe_json_list(row["mentioned_products_json"]),
                    "selected_product_id": str(row["selected_product_id"]),
                    "pending_questions": _safe_json_list(row["pending_questions_json"]),
                    "summary": str(row["summary"]),
                    "last_interaction_state": str(row["last_interaction_state"]),
                    "updated_at": str(row["updated_at"]),
                    "expires_at": str(row["expires_at"]),
                }
            finally:
                self.db._close_conn(conn)

    def update_context(
        self,
        team_id: str,
        user_id: str,
        conversation_id: str,
        *,
        current_intent: str | None = None,
        current_topic: str | None = None,
        mentioned_products: list[str] | None = None,
        selected_product_id: str | None = None,
        pending_questions: list[str] | None = None,
        summary: str | None = None,
        last_interaction_state: str | None = None,
        ttl_hours: float | None = None,
    ) -> dict[str, Any]:
        """Atomically upsert structured conversation context without storing unnecessary PII."""
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        exp = (now_dt + timedelta(hours=ttl_hours or self.default_ttl_hours)).isoformat()

        with self.db._lock:
            conn = self.db._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                existing = conn.execute(
                    """
                    SELECT * FROM conversation_contexts
                    WHERE team_id = ? AND user_id = ? AND conversation_id = ?
                    """,
                    (team_id, user_id, conversation_id),
                ).fetchone()

                if existing is not None and str(existing["expires_at"]) > now:
                    prev_intent = str(existing["current_intent"])
                    prev_topic = str(existing["current_topic"])
                    prev_mentioned = _safe_json_list(existing["mentioned_products_json"])
                    prev_selected = str(existing["selected_product_id"])
                    prev_pending = _safe_json_list(existing["pending_questions_json"])
                    prev_summary = str(existing["summary"])
                    prev_state = str(existing["last_interaction_state"])
                else:
                    prev_intent = ""
                    prev_topic = ""
                    prev_mentioned = []
                    prev_selected = ""
                    prev_pending = []
                    prev_summary = ""
                    prev_state = "idle"

                new_selected = selected_product_id if selected_product_id is not None else prev_selected

                merged_mentioned: list[str] = []
                # Pin the active selected product first so subsequent mentions never evict it.
                for pid in ([new_selected] if new_selected else []) + [*(mentioned_products or []), *prev_mentioned]:
                    if pid and pid not in merged_mentioned:
                        merged_mentioned.append(pid)
                merged_mentioned = merged_mentioned[:8]

                new_intent = current_intent if current_intent is not None else prev_intent
                new_topic = current_topic if current_topic is not None else prev_topic
                new_pending = pending_questions if pending_questions is not None else prev_pending
                new_summary = _strip_pii_for_summary(summary) if summary is not None else prev_summary
                new_state = last_interaction_state if last_interaction_state is not None else prev_state

                conn.execute(
                    """
                    INSERT INTO conversation_contexts (
                        team_id, user_id, conversation_id, current_intent, current_topic,
                        mentioned_products_json, selected_product_id, pending_questions_json,
                        summary, last_interaction_state, updated_at, expires_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(team_id, user_id, conversation_id) DO UPDATE SET
                        current_intent = excluded.current_intent,
                        current_topic = excluded.current_topic,
                        mentioned_products_json = excluded.mentioned_products_json,
                        selected_product_id = excluded.selected_product_id,
                        pending_questions_json = excluded.pending_questions_json,
                        summary = excluded.summary,
                        last_interaction_state = excluded.last_interaction_state,
                        updated_at = excluded.updated_at,
                        expires_at = excluded.expires_at
                    """,
                    (
                        team_id,
                        user_id,
                        conversation_id,
                        new_intent,
                        new_topic,
                        json.dumps(merged_mentioned, ensure_ascii=False),
                        new_selected,
                        json.dumps(new_pending, ensure_ascii=False),
                        new_summary,
                        new_state,
                        now,
                        exp,
                    ),
                )
                conn.commit()
                return {
                    "team_id": team_id,
                    "user_id": user_id,
                    "conversation_id": conversation_id,
                    "current_intent": new_intent,
                    "current_topic": new_topic,
                    "mentioned_products": merged_mentioned,
                    "selected_product_id": new_selected,
                    "pending_questions": new_pending,
                    "summary": new_summary,
                    "last_interaction_state": new_state,
                    "updated_at": now,
                    "expires_at": exp,
                }
            except Exception:
                conn.rollback()
                raise
            finally:
                self.db._close_conn(conn)

    def clear_expired_contexts(self) -> int:
        now = utc_now_iso()
        with self.db._lock:
            conn = self.db._connect()
            try:
                cur = conn.execute("DELETE FROM conversation_contexts WHERE expires_at <= ?", (now,))
                conn.commit()
                return cur.rowcount
            finally:
                self.db._close_conn(conn)
