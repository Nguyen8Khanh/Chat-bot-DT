"""Stage 2 lightweight SQLite SessionState manager (TTL 45 minutes)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
from typing import Any

from app.db import Database, utc_now_iso


def _safe_json_list(raw: Any) -> list[Any]:
    if not raw or not isinstance(raw, str):
        return []
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


@dataclass
class SessionState:
    team_id: str
    session_id: str
    turn_count: int = 0
    active_skus: list[str] = field(default_factory=list)
    recent_skus: list[str] = field(default_factory=list)
    customer_segment: str = "unknown"  # 'retail' | 'wholesale' | 'unknown'
    quoted_facts_cache: list[dict[str, Any]] = field(default_factory=list)
    last_disclaimers_sent: list[str] = field(default_factory=list)
    updated_at: str = ""
    expires_at: str = ""

    def format_prompt_block(self, max_chars: int = 260) -> str:
        """Render a compact SessionState summary (~250 chars) for the prompt."""
        parts: list[str] = [f"Lượt={self.turn_count}", f"Khách={self.customer_segment}"]
        if self.active_skus:
            parts.append("SKU_đang_xét=" + ",".join(self.active_skus[:3]))
        elif self.recent_skus:
            parts.append("SKU_gần_đây=" + ",".join(self.recent_skus[:2]))
        if self.quoted_facts_cache:
            last_q = str(self.quoted_facts_cache[-1].get("summary", "")).strip()
            if last_q:
                parts.append(f"Đã_báo={last_q[:90]}")
        text = "# TRẠNG THÁI PHIÊN: " + " | ".join(parts)
        return text[:max_chars]


class SessionStateManager:
    """Persists lightweight SessionState isolated by (team_id, session_id) with 45-min TTL."""

    def __init__(self, db: Database, *, ttl_minutes: float = 45.0) -> None:
        self.db = db
        self.ttl_minutes = max(1.0, float(ttl_minutes))

    @staticmethod
    def make_session_id(user_id: str, conversation_id: str) -> str:
        return f"{user_id.strip() or 'anonymous'}:{conversation_id.strip() or 'default'}"

    def get_state(self, team_id: str, session_id: str) -> SessionState | None:
        now = utc_now_iso()
        with self.db._lock:
            conn = self.db._connect()
            try:
                row = conn.execute(
                    """
                    SELECT * FROM session_states
                    WHERE team_id = ? AND session_id = ? AND expires_at > ?
                    """,
                    (team_id, session_id, now),
                ).fetchone()
                if row is None:
                    return None
                return SessionState(
                    team_id=str(row["team_id"]),
                    session_id=str(row["session_id"]),
                    turn_count=int(row["turn_count"] or 0),
                    active_skus=[str(x) for x in _safe_json_list(row["active_skus_json"]) if x],
                    recent_skus=[str(x) for x in _safe_json_list(row["recent_skus_json"]) if x],
                    customer_segment=str(row["customer_segment"] or "unknown"),
                    quoted_facts_cache=[
                        dict(x) for x in _safe_json_list(row["quoted_facts_json"]) if isinstance(x, dict)
                    ],
                    last_disclaimers_sent=[
                        str(x) for x in _safe_json_list(row["last_disclaimers_json"]) if x
                    ],
                    updated_at=str(row["updated_at"]),
                    expires_at=str(row["expires_at"]),
                )
            finally:
                self.db._close_conn(conn)

    def update_state(
        self,
        team_id: str,
        session_id: str,
        *,
        active_skus: list[str] | None = None,
        clear_active_skus: bool = False,
        customer_segment: str | None = None,
        quoted_fact: dict[str, Any] | None = None,
        disclaimers_sent: list[str] | None = None,
        ttl_minutes: float | None = None,
    ) -> SessionState:
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        exp = (now_dt + timedelta(minutes=ttl_minutes or self.ttl_minutes)).isoformat()

        with self.db._lock:
            conn = self.db._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT * FROM session_states WHERE team_id = ? AND session_id = ?",
                    (team_id, session_id),
                ).fetchone()
                if row is not None and str(row["expires_at"]) > now:
                    prev_turn = int(row["turn_count"] or 0)
                    prev_active = [str(x) for x in _safe_json_list(row["active_skus_json"]) if x]
                    prev_recent = [str(x) for x in _safe_json_list(row["recent_skus_json"]) if x]
                    prev_seg = str(row["customer_segment"] or "unknown")
                    prev_quotes = [
                        dict(x) for x in _safe_json_list(row["quoted_facts_json"]) if isinstance(x, dict)
                    ]
                    prev_disc = [str(x) for x in _safe_json_list(row["last_disclaimers_json"]) if x]
                else:
                    prev_turn = 0
                    prev_active = []
                    prev_recent = []
                    prev_seg = "unknown"
                    prev_quotes = []
                    prev_disc = []

                new_turn = prev_turn + 1
                if clear_active_skus:
                    new_active: list[str] = []
                elif active_skus is not None:
                    new_active = list(dict.fromkeys(s.strip().upper() for s in active_skus if s and s.strip()))[:4]
                else:
                    new_active = prev_active

                merged_recent: list[str] = []
                for sku in [*new_active, *prev_recent]:
                    if sku and sku not in merged_recent:
                        merged_recent.append(sku)
                new_recent = merged_recent[:6]

                if customer_segment in {"retail", "wholesale"}:
                    new_seg = customer_segment
                else:
                    new_seg = prev_seg if prev_seg in {"retail", "wholesale"} else "unknown"

                new_quotes = list(prev_quotes)
                if quoted_fact and isinstance(quoted_fact, dict) and quoted_fact.get("summary"):
                    new_quotes.append(quoted_fact)
                    new_quotes = new_quotes[-6:]

                new_disc = list(prev_disc)
                if disclaimers_sent:
                    for d in disclaimers_sent:
                        if d and d not in new_disc:
                            new_disc.append(d)
                    new_disc = new_disc[-6:]

                conn.execute(
                    """
                    INSERT INTO session_states (
                        team_id, session_id, turn_count, active_skus_json, recent_skus_json,
                        customer_segment, quoted_facts_json, last_disclaimers_json, updated_at, expires_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(team_id, session_id) DO UPDATE SET
                        turn_count = excluded.turn_count,
                        active_skus_json = excluded.active_skus_json,
                        recent_skus_json = excluded.recent_skus_json,
                        customer_segment = excluded.customer_segment,
                        quoted_facts_json = excluded.quoted_facts_json,
                        last_disclaimers_json = excluded.last_disclaimers_json,
                        updated_at = excluded.updated_at,
                        expires_at = excluded.expires_at
                    """,
                    (
                        team_id,
                        session_id,
                        new_turn,
                        json.dumps(new_active, ensure_ascii=False),
                        json.dumps(new_recent, ensure_ascii=False),
                        new_seg,
                        json.dumps(new_quotes, ensure_ascii=False),
                        json.dumps(new_disc, ensure_ascii=False),
                        now,
                        exp,
                    ),
                )
                conn.commit()
                return SessionState(
                    team_id=team_id,
                    session_id=session_id,
                    turn_count=new_turn,
                    active_skus=new_active,
                    recent_skus=new_recent,
                    customer_segment=new_seg,
                    quoted_facts_cache=new_quotes,
                    last_disclaimers_sent=new_disc,
                    updated_at=now,
                    expires_at=exp,
                )
            except Exception:
                conn.rollback()
                raise
            finally:
                self.db._close_conn(conn)

    def clear_expired(self) -> int:
        now = utc_now_iso()
        with self.db._lock:
            conn = self.db._connect()
            try:
                cur = conn.execute("DELETE FROM session_states WHERE expires_at <= ?", (now,))
                conn.commit()
                return cur.rowcount
            finally:
                self.db._close_conn(conn)
