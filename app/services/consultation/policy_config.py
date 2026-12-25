"""Centralized loader for DT Food policy rules, contacts, bank accounts, and promo windows."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path
import re
from typing import Any

import yaml

DEFAULT_POLICY_RULES_PATH = Path(__file__).resolve().parents[3] / "config" / "policy_rules.yaml"


@dataclass(frozen=True)
class PolicyRules:
    brand_display_name: str = "DT Food"
    hotlines: dict[str, Any] = field(default_factory=dict)
    emails: dict[str, str] = field(default_factory=dict)
    bank_accounts: tuple[dict[str, str], ...] = ()
    freeship: dict[str, int] = field(default_factory=dict)
    refund_timelines: dict[str, str] = field(default_factory=dict)
    warranty: dict[str, int] = field(default_factory=dict)
    promotion_window: dict[str, Any] = field(default_factory=dict)
    sku_aliases: dict[str, str] = field(default_factory=dict)
    teencode_map: dict[str, str] = field(default_factory=dict)
    guardrail: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def sales_hotline(self) -> str:
        return str(self.hotlines.get("sales_b2b", "0833.41.6868"))

    @property
    def inspection_privacy_hotline(self) -> str:
        return str(self.hotlines.get("inspection_privacy", "0258.222.6999"))

    @property
    def support_email(self) -> str:
        return str(self.emails.get("support_privacy", "info@dtvietnam.com"))

    @property
    def business_email(self) -> str:
        return str(self.emails.get("business", "dtvietnam.k@gmail.com"))

    @property
    def video_unboxing_hours(self) -> int:
        return int(self.warranty.get("video_unboxing_hours", 48))

    @property
    def retail_freeship_min_vnd(self) -> int:
        return int(self.freeship.get("retail_min_amount_vnd", 500000))

    @property
    def retail_freeship_min_packs(self) -> int:
        return int(self.freeship.get("retail_min_packs", 2))

    @property
    def wholesale_freeship_min_cases(self) -> int:
        return int(self.freeship.get("wholesale_free_min_cases", 2))

    @property
    def wholesale_support_pct(self) -> int:
        return int(self.freeship.get("wholesale_below_min_support_pct", 50))

    @property
    def refund_source_a(self) -> str:
        return str(self.refund_timelines.get("source_a", "3–5 ngày làm việc"))

    @property
    def refund_source_b(self) -> str:
        return str(self.refund_timelines.get("source_b", "07 ngày làm việc"))

    def format_bank_accounts_summary(self) -> str:
        parts = [
            f"{b.get('bank', '')} STK {b.get('account_number', '')} ({b.get('branch', '')} — {b.get('entity_name', '')})"
            for b in self.bank_accounts
        ]
        return "; ".join(parts)


@lru_cache(maxsize=4)
def load_policy_rules(path: str | Path | None = None) -> PolicyRules:
    """Load policy rules from YAML (cached)."""
    target = Path(path) if path is not None else DEFAULT_POLICY_RULES_PATH
    if not target.exists():
        return PolicyRules()
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    guardrail_raw = raw.get("guardrail") or {}
    guardrail = {
        k: tuple(str(x) for x in v)
        for k, v in guardrail_raw.items()
        if isinstance(v, list)
    }
    banks = tuple(dict(b) for b in (raw.get("bank_accounts") or []) if isinstance(b, dict))
    return PolicyRules(
        brand_display_name=str(raw.get("brand_display_name", "DT Food")),
        hotlines=dict(raw.get("hotlines") or {}),
        emails={str(k): str(v) for k, v in (raw.get("emails") or {}).items()},
        bank_accounts=banks,
        freeship={str(k): int(v) for k, v in (raw.get("freeship") or {}).items()},
        refund_timelines={str(k): str(v) for k, v in (raw.get("refund_timelines") or {}).items()},
        warranty={str(k): int(v) for k, v in (raw.get("warranty") or {}).items()},
        promotion_window=dict(raw.get("promotion_window") or {}),
        sku_aliases={str(k).lower(): str(v) for k, v in (raw.get("sku_aliases") or {}).items()},
        teencode_map={str(k).lower(): str(v) for k, v in (raw.get("teencode_map") or {}).items()},
        guardrail=guardrail,
    )


def clear_policy_rules_cache() -> None:
    load_policy_rules.cache_clear()


def _parse_iso_date(val: str | date | None) -> date | None:
    if val is None:
        return None
    if isinstance(val, date) and not isinstance(val, datetime):
        return val
    if isinstance(val, datetime):
        return val.date()
    s = str(val).strip()
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


def is_promotion_active(
    valid_from: str | date | None = None,
    valid_to: str | date | None = None,
    *,
    as_of_date: str | date | None = None,
    rules: PolicyRules | None = None,
) -> bool:
    """Return True if a promotion window is active on ``as_of_date`` (injectable for deterministic tests)."""
    pol = rules or load_policy_rules()
    vf = _parse_iso_date(valid_from if valid_from is not None else pol.promotion_window.get("valid_from"))
    vt = _parse_iso_date(valid_to if valid_to is not None else pol.promotion_window.get("valid_to"))
    today = _parse_iso_date(as_of_date) or datetime.now(timezone.utc).date()
    if vf is not None and today < vf:
        return False
    if vt is not None and today > vt:
        return False
    return True


_SAFE_ABBREV_SKIP_KEYS = {"dt", "khong"}


def normalize_ocr_sku_and_barcode(text: str) -> tuple[str, bool]:
    """Normalize common OCR/typo confusions (O/o -> 0) strictly inside SKU and 893-barcode tokens."""
    if not text:
        return text, False
    out = text
    changed = False

    def _fix_sku(match: re.Match[str]) -> str:
        nonlocal changed
        prefix = match.group(1)
        sep = match.group(2)
        suffix = match.group(3)
        fixed_suffix = suffix
        # Replace O/o adjacent to digits inside the SKU suffix (e.g. dt-ykd7o -> dt-ykd70, dt-yt8oo -> dt-yt800)
        prev = None
        while prev != fixed_suffix:
            prev = fixed_suffix
            fixed_suffix = re.sub(r"(?<=\d)[oO]|[oO](?=\d)", "0", fixed_suffix)
        if fixed_suffix != suffix:
            changed = True
        return f"{prefix}{sep}{fixed_suffix}"

    out = re.sub(r"\b(DT|KN)([-\s]?)([A-Za-z0-9]{2,12})\b", _fix_sku, out, flags=re.IGNORECASE)

    def _fix_barcode(match: re.Match[str]) -> str:
        nonlocal changed
        raw_bc = match.group(0)
        fixed_bc = re.sub(r"[oO]", "0", raw_bc)
        if fixed_bc != raw_bc:
            changed = True
        return fixed_bc

    out = re.sub(r"\b893[0-9oO]{10}\b", _fix_barcode, out)
    return out, changed


def normalize_query_abbreviations(text: str, rules: PolicyRules | None = None) -> tuple[str, bool]:
    """Normalize OCR SKU/barcodes, SKU shorthands, and common Vietnamese teencode using word boundaries.

    Returns ``(normalized_text, had_rewrite)``.
    """
    if not text or not text.strip():
        return text, False
    pol = rules or load_policy_rules()
    out, changed = normalize_ocr_sku_and_barcode(text)

    # 1. SKU aliases (longest first so "kn ydp70l6" replaces cleanly as a unit)
    for alias in sorted(pol.sku_aliases, key=len, reverse=True):
        canonical = pol.sku_aliases[alias]
        pattern = re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)", flags=re.IGNORECASE)
        new_out, n = pattern.subn(canonical, out)
        if n and new_out != out:
            out = new_out
            if canonical.lower() != alias.lower():
                changed = True

    # 2. Teencode / Vietnamese shorthand (longest phrase first; skip ambiguous tokens)
    for short in sorted(pol.teencode_map, key=len, reverse=True):
        if short in _SAFE_ABBREV_SKIP_KEYS:
            continue
        # Only rewrite single-letter "k" when clearly standalone Vietnamese negation (not inside accented words like "Kết" or SKUs)
        if short == "k":
            pattern = re.compile(r"(?<![\w\-])k(?![\w\-])", flags=re.IGNORECASE)
        else:
            pattern = re.compile(rf"(?<!\w){re.escape(short)}(?!\w)", flags=re.IGNORECASE)
        full = pol.teencode_map[short]
        new_out, n = pattern.subn(full, out)
        if n and new_out != out:
            out = new_out
            changed = True

    # Avoid double spaces
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out, changed
