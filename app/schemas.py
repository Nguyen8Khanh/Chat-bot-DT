"""Pydantic request and response schemas."""

from __future__ import annotations

import ipaddress
import re
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, field_validator

KnowledgeType = Literal["prompt", "document", "faq", "policy"]
EscalationReason = Literal["human_request", "complaint", "uncertain"]
WidgetPosition = Literal["bottom-right", "bottom-left"]

_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_HOST_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$")


def _require_non_empty(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty")
    return cleaned


def _validate_http_url_or_empty(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        return ""
    parsed = urlsplit(cleaned)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"{field_name} must be empty or a valid http:// or https:// URL")
    return cleaned


def _validate_hex_color(value: str) -> str:
    cleaned = value.strip()
    if not _HEX_COLOR_RE.fullmatch(cleaned):
        raise ValueError("primary_color must be a 6-digit hex color like #0F766E")
    return cleaned


def _validate_hostname_labels(host: str) -> bool:
    if not host or len(host) > 253:
        return False
    labels = host.split(".")
    return all(bool(lbl) and len(lbl) <= 63 and _HOST_LABEL_RE.fullmatch(lbl) for lbl in labels)


def _normalize_allowed_origin(raw: str) -> str:
    cleaned = raw.strip().rstrip("/")
    if not cleaned:
        raise ValueError("allowed_origins entries must not be empty")
    if cleaned == "*":
        return "*"
    if any(ch.isspace() for ch in cleaned) or "@" in cleaned or "?" in cleaned or "#" in cleaned:
        raise ValueError(f"Malformed allowed origin: {raw!r}")

    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError(f"Allowed origin must use http or https scheme: {raw!r}")
    if parsed.path or parsed.query or parsed.fragment:
        raise ValueError(f"Allowed origin must not contain a path, query, or fragment: {raw!r}")
    if parsed.username is not None or parsed.password is not None or not parsed.netloc:
        raise ValueError(f"Malformed allowed origin: {raw!r}")
    if parsed.netloc.endswith(":"):
        raise ValueError(f"Malformed port in allowed origin: {raw!r}")

    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid port in allowed origin: {raw!r}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"Port out of range in allowed origin: {raw!r}")

    hostname = (parsed.hostname or "").lower()
    if not hostname:
        raise ValueError(f"Missing hostname in allowed origin: {raw!r}")

    if "*" in hostname:
        if not hostname.startswith("*."):
            raise ValueError(f"Invalid wildcard host in allowed origin: {raw!r}")
        domain = hostname[2:]
        if "*" in domain or not _validate_hostname_labels(domain):
            raise ValueError(f"Invalid wildcard domain in allowed origin: {raw!r}")
        host_part = f"*.{domain}"
    elif ":" in hostname:
        try:
            ipaddress.ip_address(hostname)
        except ValueError as exc:
            raise ValueError(f"Invalid IPv6 host in allowed origin: {raw!r}") from exc
        host_part = f"[{hostname}]"
    else:
        if not _validate_hostname_labels(hostname):
            raise ValueError(f"Invalid hostname in allowed origin: {raw!r}")
        host_part = hostname

    port_suffix = f":{port}" if port is not None else ""
    return f"{scheme}://{host_part}{port_suffix}"


def _clean_allowed_origins(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for item in values:
        normalized = _normalize_allowed_origin(item)
        if normalized not in seen:
            seen.add(normalized)
            result.append(normalized)
    return result


def _clean_quick_replies(values: list[str]) -> list[str]:
    cleaned = [item.strip() for item in values if item and item.strip()]
    if len(cleaned) > 8:
        raise ValueError("quick_replies must contain at most 8 items")
    for item in cleaned:
        if len(item) > 120:
            raise ValueError("Each quick_reply must be at most 120 characters")
    return cleaned


class KnowledgeCreate(BaseModel):
    """Payload to create a team knowledge item."""

    title: str
    content: str
    item_type: KnowledgeType = "document"
    category: str = ""
    tags: list[str] = Field(default_factory=list)
    source: str = "manual"
    is_active: bool = True

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:
        return _require_non_empty(value, "title")

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        return _require_non_empty(value, "content")

    @field_validator("category", "source")
    @classmethod
    def strip_text(cls, value: str) -> str:
        return value.strip()

    @field_validator("tags")
    @classmethod
    def clean_tags(cls, value: list[str]) -> list[str]:
        return [tag.strip() for tag in value if tag and tag.strip()]


class KnowledgeUpdate(BaseModel):
    """Payload to partially or fully update a team knowledge item."""

    title: str | None = None
    content: str | None = None
    item_type: KnowledgeType | None = None
    category: str | None = None
    tags: list[str] | None = None
    source: str | None = None
    is_active: bool | None = None

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_non_empty(value, "title")

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_non_empty(value, "content")

    @field_validator("category", "source")
    @classmethod
    def strip_optional_text(cls, value: str | None) -> str | None:
        return value.strip() if value is not None else None

    @field_validator("tags")
    @classmethod
    def clean_optional_tags(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        return [tag.strip() for tag in value if tag and tag.strip()]


class KnowledgeResponse(BaseModel):
    """Serialized knowledge item returned by the API."""

    id: str
    team_id: str
    title: str
    content: str
    item_type: KnowledgeType
    category: str
    tags: list[str]
    source: str
    is_active: bool
    created_at: str
    updated_at: str


class KnowledgeListResponse(BaseModel):
    """Paginated list of knowledge items."""

    team_id: str
    total: int
    limit: int
    offset: int
    items: list[KnowledgeResponse]


class DeleteResponse(BaseModel):
    """Deletion confirmation payload."""

    deleted: bool = True
    id: str


class ChatRequest(BaseModel):
    """Chat endpoint request body."""

    user_id: str = ""
    conversation_id: str = ""
    question: str

    @field_validator("user_id", "conversation_id")
    @classmethod
    def strip_ids(cls, value: str) -> str:
        return value.strip()

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        return _require_non_empty(value, "question")


class ChatSource(BaseModel):
    """Knowledge source referenced while answering a chat turn."""

    id: str
    title: str
    item_type: str


class ChatResponse(BaseModel):
    """Chat endpoint response body."""

    user_id: str
    conversation_id: str
    team_id: str
    welcome_message: str | None = None
    answer: str
    sources: list[ChatSource] = Field(default_factory=list)
    created_at: str
    escalated: bool = False
    escalation_reason: EscalationReason | None = None
    handoff_id: str | None = None


class ConversationMessage(BaseModel):
    """Single message stored in conversation history."""

    role: str
    content: str
    created_at: str


class ConversationHistoryResponse(BaseModel):
    """Conversation history returned for a user/conversation."""

    team_id: str
    user_id: str
    conversation_id: str
    messages: list[ConversationMessage]


class SupportContacts(BaseModel):
    """Optional support channels shown in the widget after human escalation."""

    hotline: str = ""
    zalo_url: str = ""
    messenger_url: str = ""
    email: str = ""

    @field_validator("hotline", "email")
    @classmethod
    def strip_contact_text(cls, value: str) -> str:
        return value.strip()

    @field_validator("zalo_url", "messenger_url")
    @classmethod
    def validate_contact_url(cls, value: str, info) -> str:
        return _validate_http_url_or_empty(value, info.field_name)


class WidgetCreate(BaseModel):
    """Payload to create a team-scoped embeddable widget configuration."""

    name: str = "Default Widget"
    is_active: bool = True
    allowed_origins: list[str] = Field(default_factory=list)
    title: str = "Siêu Thị DT"
    subtitle: str = "Trợ lý AI hỗ trợ 24/7"
    primary_color: str = "#0F766E"
    position: WidgetPosition = "bottom-right"
    avatar_url: str = ""
    welcome_message: str = ""
    teaser_text: str = "Cần tư vấn sản phẩm? Nhắn em ngay nhé!"
    placeholder: str = "Nhập câu hỏi của bạn..."
    quick_replies: list[str] = Field(default_factory=list)
    support_contacts: SupportContacts = Field(default_factory=SupportContacts)
    show_sources: bool = False

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        return _require_non_empty(value, "name")

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:
        return _require_non_empty(value, "title")

    @field_validator("subtitle", "welcome_message", "teaser_text", "placeholder")
    @classmethod
    def strip_widget_text(cls, value: str) -> str:
        return value.strip()

    @field_validator("primary_color")
    @classmethod
    def validate_primary_color(cls, value: str) -> str:
        return _validate_hex_color(value)

    @field_validator("avatar_url")
    @classmethod
    def validate_avatar_url(cls, value: str) -> str:
        return _validate_http_url_or_empty(value, "avatar_url")

    @field_validator("allowed_origins")
    @classmethod
    def validate_allowed_origins(cls, value: list[str]) -> list[str]:
        return _clean_allowed_origins(value)

    @field_validator("quick_replies")
    @classmethod
    def validate_quick_replies(cls, value: list[str]) -> list[str]:
        return _clean_quick_replies(value)


class WidgetUpdate(BaseModel):
    """Payload to partially or fully update a widget configuration."""

    name: str | None = None
    is_active: bool | None = None
    allowed_origins: list[str] | None = None
    title: str | None = None
    subtitle: str | None = None
    primary_color: str | None = None
    position: WidgetPosition | None = None
    avatar_url: str | None = None
    welcome_message: str | None = None
    teaser_text: str | None = None
    placeholder: str | None = None
    quick_replies: list[str] | None = None
    support_contacts: SupportContacts | None = None
    show_sources: bool | None = None

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_non_empty(value, "name")

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_non_empty(value, "title")

    @field_validator("subtitle", "welcome_message", "teaser_text", "placeholder")
    @classmethod
    def strip_widget_text(cls, value: str | None) -> str | None:
        return value.strip() if value is not None else None

    @field_validator("primary_color")
    @classmethod
    def validate_primary_color(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_hex_color(value)

    @field_validator("avatar_url")
    @classmethod
    def validate_avatar_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_http_url_or_empty(value, "avatar_url")

    @field_validator("allowed_origins")
    @classmethod
    def validate_allowed_origins(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        return _clean_allowed_origins(value)

    @field_validator("quick_replies")
    @classmethod
    def validate_quick_replies(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        return _clean_quick_replies(value)


class WidgetConfigResponse(BaseModel):
    """Serialized team-owned widget configuration returned by management endpoints."""

    id: str
    team_id: str
    widget_key: str
    name: str
    is_active: bool
    allowed_origins: list[str]
    title: str
    subtitle: str
    primary_color: str
    position: WidgetPosition
    avatar_url: str
    welcome_message: str
    teaser_text: str
    placeholder: str
    quick_replies: list[str]
    support_contacts: SupportContacts
    show_sources: bool
    created_at: str
    updated_at: str


class WidgetConfigListResponse(BaseModel):
    """List of widget configurations belonging to a team."""

    team_id: str
    total: int
    items: list[WidgetConfigResponse]


class PublicWidgetConfigResponse(BaseModel):
    """Sanitized public widget configuration exposed to browser visitors."""

    title: str
    subtitle: str
    primary_color: str
    position: WidgetPosition
    avatar_url: str
    welcome_message: str
    teaser_text: str
    placeholder: str
    quick_replies: list[str]
    support_contacts: SupportContacts
    show_sources: bool
