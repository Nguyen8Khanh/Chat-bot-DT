"""Feature-flagged, team/version-isolated Semantic Answer Cache with strict safety filters."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
import re
import threading
import time
from typing import Any, Callable

from app.services.rag_service import strip_vietnamese_accents


from app.core.text_sanitizer import sanitize_plain_text
def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass
class _CacheEntry:
    team_id: str
    knowledge_version: int
    index_version: int
    question: str
    answer: str
    embedding: list[float]
    expires_at: float


class SemanticAnswerCache:
    """In-memory LRU+TTL semantic answer cache (OFF by default)."""

    _DISALLOWED_KEYWORDS = (
        # PII / phone / address (multi-word phrases safe for substring matching)
        "so dien thoai", "sdt", "dia chi", "thanh pho", "so nha",
        # Sensitive bank / payment account details (defense-in-depth)
        "so tai khoan", "stk", "tai khoan ngan hang", "ngan hang",
        "vietcombank", "vietinbank", "vcb",
        # Orders / payment / status
        "don hang", "dat hang", "dat don", "chot don", "ma don", "trang thai don",
        "tong tien", "thanh toan", "cod", "chuyen khoan", "tien mat",
        # Dynamic price / promo / inventory / shipping
        "gia ban", "bao nhieu", "nhieu tien", "khuyen mai", "giam gia",
        "mua 3 tang", "ton kho", "con hang", "het hang",
        "giao hang", "van chuyen", "ship",
    )
    _DISALLOWED_REGEXES = (
        re.compile(r"\b(?:phuong|huyen|thon)\s+\w+"),
        re.compile(r"\bxa\s+\w+"),
        re.compile(r"(?<!bao\s)\bquan\s+(?:\d+|[a-z]+)"),
        re.compile(r"\btinh\s+(?!trang\b|nang\b|chat\b)\w+"),
        re.compile(r"\bgia\b"),
        re.compile(r"\btang\b"),
    )
    _DISALLOWED_ANSWER_MARKERS = (
        "loi:", "loi he thong", "ban mot chut", "chua co thong tin",
        "xac nhan dat don", "tom tat don hang",
    )

    def __init__(
        self,
        *,
        embed_fn: Callable[[str], list[float]],
        enabled: bool = False,
        similarity_threshold: float = 0.92,
        ttl_seconds: int = 600,
        maxsize: int = 256,
    ) -> None:
        self._embed_fn = embed_fn
        self.enabled = bool(enabled)
        self.similarity_threshold = max(0.5, min(1.0, float(similarity_threshold)))
        self.ttl_seconds = max(1, int(ttl_seconds))
        self.maxsize = max(1, int(maxsize))
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.rejected = 0
        self.errors = 0
        self.evictions = 0

    @classmethod
    def is_eligible(
        cls,
        question: str,
        answer: str | None = None,
        *,
        has_history_context: bool = False,
    ) -> bool:
        """Strictly allow only stable, reusable FAQ/info Q&A without PII, orders, or dynamic pricing."""
        q = (question or "").strip()
        if not q or len(q) > 160 or has_history_context:
            return False

        q_ascii = strip_vietnamese_accents(q).lower()
        if re.search(r"\b0\d{8,10}\b", q_ascii):
            return False
        if any(kw in q_ascii for kw in cls._DISALLOWED_KEYWORDS):
            return False
        if any(rx.search(q_ascii) for rx in cls._DISALLOWED_REGEXES):
            return False

        if answer is not None:
            a = answer.strip()
            if len(a) < 15:
                return False
            a_ascii = strip_vietnamese_accents(a).lower()
            if re.search(r"\b0\d{8,10}\b", a_ascii):
                return False
            if any(m in a_ascii for m in cls._DISALLOWED_ANSWER_MARKERS):
                return False
            if "dt-" in a_ascii:
                return False
        return True

    def lookup(
        self,
        *,
        team_id: str,
        knowledge_version: int,
        index_version: int,
        question: str,
        has_history_context: bool = False,
    ) -> str | None:
        if not self.enabled:
            return None
        if not self.is_eligible(question, has_history_context=has_history_context):
            with self._lock:
                self.rejected += 1
            return None

        try:
            q_vec = self._embed_fn(question)
        except Exception:
            with self._lock:
                self.errors += 1
            return None

        now = time.monotonic()
        best_key: str | None = None
        best_score = -1.0
        best_answer: str | None = None

        with self._lock:
            expired_keys: list[str] = []
            for key, entry in self._entries.items():
                if entry.expires_at <= now:
                    expired_keys.append(key)
                    continue
                if (
                    entry.team_id != team_id
                    or entry.knowledge_version != knowledge_version
                    or entry.index_version != index_version
                ):
                    continue
                score = _cosine_similarity(q_vec, entry.embedding)
                if score >= self.similarity_threshold and score > best_score:
                    best_score = score
                    best_key = key
                    best_answer = entry.answer

            for ek in expired_keys:
                self._entries.pop(ek, None)

            if best_key is not None and best_answer is not None:
                self._entries.move_to_end(best_key)
                self.hits += 1
                return sanitize_plain_text(best_answer)

            self.misses += 1
            return None

    def store(
        self,
        *,
        team_id: str,
        knowledge_version: int,
        index_version: int,
        question: str,
        answer: str,
        has_history_context: bool = False,
    ) -> bool:
        if not self.enabled:
            return False
        clean_answer = sanitize_plain_text(answer)
        if not self.is_eligible(question, clean_answer, has_history_context=has_history_context):
            with self._lock:
                self.rejected += 1
            return False

        try:
            vec = self._embed_fn(question)
        except Exception:
            with self._lock:
                self.errors += 1
            return False

        key = f"{team_id}:{knowledge_version}:{index_version}:{question.strip().lower()}"
        entry = _CacheEntry(
            team_id=team_id,
            knowledge_version=knowledge_version,
            index_version=index_version,
            question=question.strip(),
            answer=clean_answer,
            embedding=vec,
            expires_at=time.monotonic() + self.ttl_seconds,
        )
        with self._lock:
            self._entries[key] = entry
            self._entries.move_to_end(key)
            while len(self._entries) > self.maxsize:
                self._entries.popitem(last=False)
                self.evictions += 1
        return True

    def invalidate_team(self, team_id: str) -> int:
        with self._lock:
            keys = [k for k, v in self._entries.items() if v.team_id == team_id]
            for k in keys:
                self._entries.pop(k, None)
            return len(keys)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            approx_bytes = sum(
                len(e.question.encode("utf-8"))
                + len(e.answer.encode("utf-8"))
                + len(e.embedding) * 8
                for e in self._entries.values()
            )
            total_lookups = self.hits + self.misses
            return {
                "enabled": self.enabled,
                "entries": len(self._entries),
                "approx_ram_bytes": approx_bytes,
                "hits": self.hits,
                "misses": self.misses,
                "rejected": self.rejected,
                "errors": self.errors,
                "evictions": self.evictions,
                "hit_rate": round(self.hits / total_lookups, 4) if total_lookups > 0 else 0.0,
            }
