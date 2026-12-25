"""LLM provider interface and adapters with explicit capability declarations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from app.services.providers.base import ProviderCapabilities


@dataclass(frozen=True)
class LLMCapabilities(ProviderCapabilities):
    """Capabilities declared by an LLM provider/model pair."""

    model_name: str = ""
    supports_tool_calling: bool = True
    supports_json_mode: bool = False
    max_context_tokens: int = 8192
    supports_system_role: bool = True


class LLMProvider(ABC):
    """Abstract interface for chat LLM providers."""

    @property
    @abstractmethod
    def capabilities(self) -> LLMCapabilities:
        """Return explicit runtime capabilities for this provider/model."""

    @abstractmethod
    def build_chat_model(self) -> Any:
        """Instantiate and return a LangChain-compatible BaseChatModel."""


class GroqLLMProvider(LLMProvider):
    """Groq chat provider adapter."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        temperature: float = 0.3,
        max_tokens: int = 700,
        timeout_seconds: float = 30.0,
        supports_tool_calling: bool = True,
        supports_json_mode: bool = True,
        max_context_tokens: int = 32768,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout_seconds = timeout_seconds
        self._caps = LLMCapabilities(
            provider_name="groq",
            model_name=model,
            is_paid=False,
            requires_network=True,
            supports_tool_calling=supports_tool_calling,
            supports_json_mode=supports_json_mode,
            max_context_tokens=max_context_tokens,
            supports_system_role=True,
            notes="Groq API (subject to RPM/TPM/TPD quotas).",
        )

    @property
    def capabilities(self) -> LLMCapabilities:
        return self._caps

    def build_chat_model(self) -> Any:
        from langchain_groq import ChatGroq

        effective_max_tokens = (
            max(self._max_tokens, 1400)
            if "gpt-oss" in self._model.lower()
            else self._max_tokens
        )
        return ChatGroq(
            groq_api_key=self._api_key,
            model_name=self._model,
            temperature=self._temperature,
            max_tokens=effective_max_tokens,
            request_timeout=self._timeout_seconds,
            max_retries=0,
        )


class OpenAICompatibleLLMProvider(LLMProvider):
    """OpenAI-compatible /v1/chat/completions adapter (local vLLM/Ollama or paid API)."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.3,
        max_tokens: int = 700,
        timeout_seconds: float = 30.0,
        supports_tool_calling: bool = True,
        supports_json_mode: bool = True,
        max_context_tokens: int = 16384,
        is_paid: bool = False,
    ) -> None:
        self._base_url = base_url
        self._api_key = api_key or "not-needed"
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout_seconds = timeout_seconds
        self._caps = LLMCapabilities(
            provider_name="openai_compatible",
            model_name=model,
            is_paid=is_paid,
            requires_network=True,
            supports_tool_calling=supports_tool_calling,
            supports_json_mode=supports_json_mode,
            max_context_tokens=max_context_tokens,
            supports_system_role=True,
        )

    @property
    def capabilities(self) -> LLMCapabilities:
        return self._caps

    def build_chat_model(self) -> Any:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            base_url=self._base_url,
            api_key=self._api_key,
            model=self._model,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            timeout=self._timeout_seconds,
        )
