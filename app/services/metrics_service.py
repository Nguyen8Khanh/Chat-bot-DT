"""Team-scoped observability metrics without PII and without fabricated cost estimates."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
from typing import Any

from app.db import Database, utc_now_iso


def _percentile(sorted_vals: list[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)
    idx = (len(sorted_vals) - 1) * pct
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(sorted_vals[lo], 2)
    frac = idx - lo
    return round(sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac, 2)


class MetricsService:
    """Persists and aggregates per-team chat metrics in SQLite ``chat_metrics``."""

    def __init__(
        self,
        db: Database,
        *,
        enabled: bool = True,
        cost_tracking_enabled: bool = True,
        pricing_json: str = "",
    ) -> None:
        self.db = db
        self.enabled = enabled
        self.cost_tracking_enabled = cost_tracking_enabled
        self._pricing: dict[str, dict[str, float]] = {}
        if pricing_json.strip():
            try:
                parsed = json.loads(pricing_json)
                if isinstance(parsed, dict):
                    self._pricing = parsed
            except json.JSONDecodeError:
                self._pricing = {}

    def estimate_cost(
        self,
        model: str,
        prompt_tokens: int | None,
        completion_tokens: int | None,
    ) -> float | None:
        """Compute cost only when explicit unit prices exist; otherwise return None."""
        if not self.cost_tracking_enabled or not self._pricing:
            return None
        rates = self._pricing.get(model)
        if not isinstance(rates, dict):
            return None
        in_rate = rates.get("input_per_1m")
        out_rate = rates.get("output_per_1m")
        if in_rate is None or out_rate is None:
            return None
        pt = prompt_tokens or 0
        ct = completion_tokens or 0
        return round((pt / 1_000_000) * float(in_rate) + (ct / 1_000_000) * float(out_rate), 6)

    def record_turn(
        self,
        *,
        request_id: str,
        team_id: str,
        conversation_id: str,
        provider: str,
        model: str,
        latency_ms: float,
        fallback_used: bool = False,
        error_type: str | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        total_tokens: int | None = None,
        cache_hit: str = "none",
        order_status: str | None = None,
        calls_per_turn: int = 1,
        system_prompt_tokens: int | None = None,
        reasoning_tokens: int | None = None,
        finish_reason: str | None = None,
    ) -> None:
        if not self.enabled:
            return
        est_cost = self.estimate_cost(model, prompt_tokens, completion_tokens)
        now = utc_now_iso()
        with self.db._lock:
            conn = self.db._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO chat_metrics (
                        request_id, team_id, conversation_id, provider, model,
                        fallback_used, error_type, prompt_tokens, completion_tokens,
                        total_tokens, latency_ms, cache_hit, order_status, estimated_cost,
                        calls_per_turn, system_prompt_tokens, reasoning_tokens, finish_reason,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        request_id,
                        team_id,
                        conversation_id,
                        provider,
                        model,
                        1 if fallback_used else 0,
                        error_type,
                        prompt_tokens,
                        completion_tokens,
                        total_tokens,
                        round(float(latency_ms), 2),
                        cache_hit,
                        order_status,
                        est_cost,
                        max(1, int(calls_per_turn)),
                        system_prompt_tokens,
                        reasoning_tokens,
                        finish_reason,
                        now,
                    ),
                )
                conn.commit()
            finally:
                self.db._close_conn(conn)

    def get_team_metrics(self, team_id: str, *, window_hours: float = 24.0) -> dict[str, Any]:
        """Return team-scoped latency percentiles and counts with explicit window & sample count."""
        window = max(0.1, float(window_hours))
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=window)).isoformat()
        with self.db._lock:
            conn = self.db._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT provider, model, fallback_used, error_type, total_tokens,
                           latency_ms, cache_hit, estimated_cost
                    FROM chat_metrics
                    WHERE team_id = ? AND created_at >= ?
                    ORDER BY latency_ms ASC
                    """,
                    (team_id, cutoff),
                ).fetchall()
            finally:
                self.db._close_conn(conn)

        latencies = [float(r["latency_ms"]) for r in rows]
        sample_count = len(rows)
        error_count = sum(1 for r in rows if r["error_type"])
        fallback_count = sum(1 for r in rows if int(r["fallback_used"]) == 1)
        cache_hits = sum(1 for r in rows if r["cache_hit"] not in {None, "", "none"})
        tokens_list = [int(r["total_tokens"]) for r in rows if r["total_tokens"] is not None]
        costs = [float(r["estimated_cost"]) for r in rows if r["estimated_cost"] is not None]

        by_model: dict[str, int] = {}
        for r in rows:
            key = f"{r['provider']}:{r['model']}"
            by_model[key] = by_model.get(key, 0) + 1

        return {
            "team_id": team_id,
            "window_hours": window,
            "sample_count": sample_count,
            "p50_latency_ms": _percentile(latencies, 0.50),
            "p95_latency_ms": _percentile(latencies, 0.95),
            "error_count": error_count,
            "fallback_count": fallback_count,
            "cache_hits": cache_hits,
            "total_tokens": sum(tokens_list) if tokens_list else 0,
            "estimated_cost": round(sum(costs), 6) if costs else None,
            "by_model": by_model,
        }

    def cleanup_old_metrics(self, *, retention_days: int = 30) -> int:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=max(1, retention_days))).isoformat()
        with self.db._lock:
            conn = self.db._connect()
            try:
                cur = conn.execute("DELETE FROM chat_metrics WHERE created_at < ?", (cutoff,))
                conn.commit()
                return cur.rowcount
            finally:
                self.db._close_conn(conn)
