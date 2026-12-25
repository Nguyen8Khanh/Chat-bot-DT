"""Capability-aware LLM Router with error classification, backoff, and circuit breaker."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import random
import threading
import time
from typing import Any, Callable, TypeVar

from app.services.providers.llm import LLMCapabilities, LLMProvider

logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass(frozen=True)
class LLMErrorInfo:
    """Normalized classification of an LLM invocation failure."""

    category: str
    retryable: bool
    should_fallback: bool
    cooldown_seconds: float
    reduce_context: bool = False
    ambiguous_side_effect: bool = False


def classify_llm_error(exc: BaseException) -> LLMErrorInfo:
    """Classify an exception according to §4.2 error handling rules."""
    if isinstance(exc, TimeoutError):
        return LLMErrorInfo(
            category="timeout",
            retryable=True,
            should_fallback=True,
            cooldown_seconds=10.0,
            ambiguous_side_effect=True,
        )

    msg = str(exc).lower()
    exc_name = type(exc).__name__.lower()

    if "tool_use_failed" in msg or "tool call validation failed" in msg:
        return LLMErrorInfo(
            category="tool_use_failed",
            retryable=False,
            should_fallback=False,
            cooldown_seconds=0.0,
        )

    if any(tok in msg for tok in ("401", "403", "invalid_api_key", "invalid api key", "unauthorized", "forbidden", "authentication")):
        return LLMErrorInfo(
            category="auth_error",
            retryable=False,
            should_fallback=False,
            cooldown_seconds=300.0,
        )

    if any(tok in msg for tok in ("413", "request too large", "context_length_exceeded", "maximum context length")):
        return LLMErrorInfo(
            category="payload_too_large",
            retryable=True,
            should_fallback=False,
            cooldown_seconds=0.0,
            reduce_context=True,
        )

    if "429" in msg or "rate_limit_exceeded" in msg or "rate limit" in msg:
        if any(tok in msg for tok in ("tpd", "tokens per day", "per day", "daily")):
            return LLMErrorInfo(
                category="rate_limit_tpd",
                retryable=False,
                should_fallback=True,
                cooldown_seconds=300.0,
            )
        return LLMErrorInfo(
            category="rate_limit_tpm",
            retryable=True,
            should_fallback=True,
            cooldown_seconds=15.0,
        )

    if any(tok in msg for tok in ("400", "bad request", "invalid_request_error")):
        return LLMErrorInfo(
            category="bad_request",
            retryable=False,
            should_fallback=False,
            cooldown_seconds=0.0,
        )

    if "timeout" in msg or "timed out" in msg or "timeout" in exc_name:
        return LLMErrorInfo(
            category="timeout",
            retryable=True,
            should_fallback=True,
            cooldown_seconds=10.0,
            ambiguous_side_effect=True,
        )

    if any(tok in msg for tok in ("500", "502", "503", "504", "internal server error", "bad gateway", "service unavailable")):
        return LLMErrorInfo(
            category="server_error",
            retryable=True,
            should_fallback=True,
            cooldown_seconds=15.0,
        )

    if any(tok in msg for tok in ("connection error", "connection reset", "connecterror", "dns", "network")):
        return LLMErrorInfo(
            category="network_error",
            retryable=True,
            should_fallback=True,
            cooldown_seconds=15.0,
        )

    return LLMErrorInfo(
        category="unknown_error",
        retryable=False,
        should_fallback=False,
        cooldown_seconds=0.0,
    )


@dataclass
class LLMCandidate:
    """A concrete provider/model candidate managed by LLMRouter."""

    provider_name: str
    model_name: str
    capabilities: LLMCapabilities
    model_factory: Callable[[], Any]
    _cached_model: Any = None

    def get_model(self) -> Any:
        if self._cached_model is None:
            self._cached_model = self.model_factory()
        return self._cached_model

    @property
    def key(self) -> tuple[str, str]:
        return (self.provider_name, self.model_name)


@dataclass
class _CircuitState:
    consecutive_failures: int = 0
    open_until: float = 0.0
    last_error_category: str = ""


@dataclass
class LLMRouteResult:
    """Result returned by LLMRouter.execute with routing telemetry."""

    value: Any
    provider_name: str
    model_name: str
    fallback_used: bool
    attempts: int
    last_error_type: str | None = None


class SideEffectAmbiguousError(RuntimeError):
    """Raised when an operation timed out after a side effect may have committed."""


class LLMRouter:
    """Capability-aware router with bounded retries, jittered backoff, and circuit breaker."""

    def __init__(
        self,
        candidates: list[LLMCandidate],
        *,
        fallback_enabled: bool = True,
        max_retries: int = 2,
        circuit_breaker_enabled: bool = True,
        failure_threshold: int = 2,
        base_backoff_seconds: float = 0.25,
        sleep_fn: Callable[[float], None] = time.sleep,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._candidates = list(candidates)
        self._fallback_enabled = fallback_enabled
        self._max_retries = max(0, int(max_retries))
        self._circuit_breaker_enabled = circuit_breaker_enabled
        self._failure_threshold = max(1, int(failure_threshold))
        self._base_backoff_seconds = max(0.0, float(base_backoff_seconds))
        self._sleep = sleep_fn
        self._now = time_fn
        self._lock = threading.Lock()
        self._circuits: dict[tuple[str, str], _CircuitState] = {}

    @classmethod
    def from_providers(cls, providers: list[LLMProvider], **kwargs: Any) -> "LLMRouter":
        candidates = [
            LLMCandidate(
                provider_name=p.capabilities.provider_name,
                model_name=p.capabilities.model_name,
                capabilities=p.capabilities,
                model_factory=p.build_chat_model,
            )
            for p in providers
        ]
        return cls(candidates, **kwargs)

    def _is_circuit_open(self, candidate: LLMCandidate) -> bool:
        if not self._circuit_breaker_enabled:
            return False
        with self._lock:
            state = self._circuits.get(candidate.key)
            if state is None:
                return False
            return state.open_until > self._now()

    def _record_success(self, candidate: LLMCandidate) -> None:
        with self._lock:
            self._circuits.pop(candidate.key, None)

    def _record_failure(self, candidate: LLMCandidate, err_info: LLMErrorInfo) -> None:
        if not self._circuit_breaker_enabled or err_info.cooldown_seconds <= 0:
            return
        with self._lock:
            state = self._circuits.setdefault(candidate.key, _CircuitState())
            state.consecutive_failures += 1
            state.last_error_category = err_info.category
            immediate_open = err_info.category in {"rate_limit_tpd", "auth_error"}
            if immediate_open or state.consecutive_failures >= self._failure_threshold:
                state.open_until = self._now() + err_info.cooldown_seconds

    def select_candidates(
        self,
        *,
        require_tools: bool = False,
        require_json: bool = False,
        estimated_tokens: int = 0,
    ) -> list[LLMCandidate]:
        """Filter candidates by declared capabilities and open circuit breakers."""
        eligible: list[LLMCandidate] = []
        for idx, cand in enumerate(self._candidates):
            if idx > 0 and not self._fallback_enabled:
                break
            caps = cand.capabilities
            if require_tools and not caps.supports_tool_calling:
                continue
            if require_json and not caps.supports_json_mode:
                continue
            if estimated_tokens > 0 and caps.max_context_tokens < estimated_tokens:
                continue
            if self._is_circuit_open(cand):
                continue
            eligible.append(cand)
        return eligible

    def circuit_status(self) -> dict[str, dict[str, Any]]:
        """Return non-sensitive circuit breaker status per provider/model."""
        now = self._now()
        with self._lock:
            return {
                f"{p}:{m}": {
                    "open": st.open_until > now,
                    "remaining_cooldown_seconds": max(0.0, round(st.open_until - now, 2)),
                    "consecutive_failures": st.consecutive_failures,
                    "last_error": st.last_error_category,
                }
                for (p, m), st in self._circuits.items()
            }

    def execute(
        self,
        fn: Callable[[LLMCandidate, bool], Any],
        *,
        require_tools: bool = False,
        require_json: bool = False,
        estimated_tokens: int = 0,
        side_effect_committed: Callable[[], bool] | None = None,
        max_total_seconds: float | None = None,
    ) -> LLMRouteResult:
        """Execute ``fn(candidate, reduce_context)`` with capability routing, retries, and fallback."""
        candidates = self.select_candidates(
            require_tools=require_tools,
            require_json=require_json,
            estimated_tokens=estimated_tokens,
        )
        if not candidates:
            raise RuntimeError("No eligible LLM provider/model candidates available.")

        deadline = (
            self._now() + float(max_total_seconds)
            if (max_total_seconds is not None and max_total_seconds > 0)
            else None
        )
        total_attempts = 0
        last_exc: BaseException | None = None
        last_error_type: str | None = None

        for cand_idx, cand in enumerate(candidates):
            reduce_context = False
            for attempt in range(self._max_retries + 1):
                if deadline is not None and self._now() >= deadline:
                    if side_effect_committed and side_effect_committed():
                        raise SideEffectAmbiguousError(
                            f"LLM router budget exceeded ({max_total_seconds}s) after side effect committed."
                        )
                    if last_exc is not None:
                        raise last_exc
                    raise TimeoutError(
                        f"LLM router wall-clock budget exceeded ({max_total_seconds}s)."
                    )
                total_attempts += 1
                try:
                    value = fn(cand, reduce_context)
                    self._record_success(cand)
                    return LLMRouteResult(
                        value=value,
                        provider_name=cand.provider_name,
                        model_name=cand.model_name,
                        fallback_used=cand_idx > 0,
                        attempts=total_attempts,
                        last_error_type=last_error_type,
                    )
                except Exception as exc:
                    last_exc = exc
                    err_info = classify_llm_error(exc)
                    last_error_type = err_info.category

                    if err_info.ambiguous_side_effect and side_effect_committed and side_effect_committed():
                        raise SideEffectAmbiguousError(
                            f"LLM call timed out after side effect committed ({err_info.category})."
                        ) from exc

                    if err_info.reduce_context:
                        reduce_context = True

                    # Non-retryable errors that also cannot be fixed by switching provider (400, 401/403, tool_use_failed)
                    if not err_info.retryable and not err_info.should_fallback:
                        self._record_failure(cand, err_info)
                        raise

                    if err_info.retryable and attempt < self._max_retries:
                        backoff = self._base_backoff_seconds * (2 ** attempt)
                        jitter = random.uniform(0.0, backoff * 0.25) if backoff > 0 else 0.0
                        wait_s = backoff + jitter
                        if deadline is not None and self._now() + wait_s >= deadline:
                            self._record_failure(cand, err_info)
                            raise TimeoutError(
                                f"LLM router wall-clock budget exceeded ({max_total_seconds}s) before retry."
                            ) from exc
                        if wait_s > 0:
                            self._sleep(wait_s)
                        continue

                    self._record_failure(cand, err_info)
                    if (
                        err_info.should_fallback
                        and self._fallback_enabled
                        and cand_idx + 1 < len(candidates)
                        and (deadline is None or self._now() < deadline)
                    ):
                        logger.warning(
                            "LLM candidate %s/%s failed (%s); falling back to next candidate",
                            cand.provider_name,
                            cand.model_name,
                            err_info.category,
                        )
                        break
                    raise

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("LLMRouter execution failed without a result.")
