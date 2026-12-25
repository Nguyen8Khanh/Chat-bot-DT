"""Centralized plain-text sanitizer that strips Markdown/HTML while preserving prices, SKUs, and URLs."""

from __future__ import annotations

import re

_URL_PLACEHOLDER_PREFIX = "\ue000URL"
_URL_PLACEHOLDER_SUFFIX = "\ue000"

_TABLE_SEP_RE = re.compile(
    r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$"
)
_HR_RE = re.compile(r"^\s*(?:(?:[-*_][ \t]*){3,}|={3,})\s*$")
_FENCE_LINE_RE = re.compile(r"^\s*(?:```|~~~)[\w+-]*[ \t]*$")
_INLINE_FENCE_RE = re.compile(r"```([^`\n]+)```")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")

_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(((?:https?://)[^)\s]+)\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(((?:https?://|mailto:|tel:)[^)\s]+)\)")
_MD_REL_LINK_RE = re.compile(r"\[([^\]]+)\]\((/[^)\s]*)\)")

_HTML_ANCHOR_RE = re.compile(
    r"<a\s+[^>]*href=[\"']([^\"']+)[\"'][^>]*>(.*?)</a>",
    re.IGNORECASE | re.DOTALL,
)
_HTML_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_HTML_CELL_END_RE = re.compile(r"</(?:td|th)\s*>", re.IGNORECASE)
_HTML_BLOCK_END_RE = re.compile(r"</(?:p|div|li|tr|h[1-6]|blockquote)\s*>", re.IGNORECASE)
_HTML_LI_START_RE = re.compile(r"<li(?:\s[^>]*)?>", re.IGNORECASE)
_HTML_FORMAT_TAG_RE = re.compile(
    r"</?(?:b|strong|i|em|u|s|del|strike|code|pre|p|div|span|ul|ol|li|"
    r"h[1-6]|table|thead|tbody|tfoot|tr|th|td|hr|blockquote|small|sup|sub|"
    r"font|mark|center|a)(?:\s[^>]*)?>",
    re.IGNORECASE,
)

_BARE_URL_RE = re.compile(r"https?://[^\s<>)\]\ue000]+")
_ESCAPED_MD_RE = re.compile(r"\\([*_~`#\[\]|>])")
_HEADING_RE = re.compile(r"^[ \t]{0,3}#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$")
_BLOCKQUOTE_RE = re.compile(r"^[ \t]{0,3}(?:>[ \t]?)+")
_CHECKBOX_RE = re.compile(r"^([ \t]*)[-*+][ \t]+\x5b[ xX]\x5d[ \t]+(?=\S)")
_BULLET_RE = re.compile(r"^([ \t]*)[-*+][ \t]+(?=\S)")

_BOLD_ITALIC_STAR_RE = re.compile(r"\*\*\*([^*\n]+?)\*\*\*")
_BOLD_ITALIC_UNDER_RE = re.compile(r"___([^_\n]+?)___")
_BOLD_INLINE_RE = re.compile(r"\*\*([^*\n]+?)\*\*")
_BOLD_MULTI_RE = re.compile(r"\*\*((?:(?!\n\n).)+?)\*\*", re.DOTALL)
_UNDER_BOLD_RE = re.compile(r"(?<!\w)__([^\s_](?:[^_\n]*?[^\s_])?)__(?!\w)")
_STRIKE_RE = re.compile(r"~~([^~\n]+?)~~")
_ITALIC_STAR_RE = re.compile(r"(?<!\w)\*([^\s*](?:[^*\n]*?[^\s*])?)\*(?!\w)")
_ITALIC_UNDER_RE = re.compile(r"(?<!\w)_([^\s_](?:[^_\n]*?[^\s_])?)_(?!\w)")

_INLINE_SPACES_RE = re.compile(r"[ \t]{2,}")
_TRAILING_URL_PUNCT = ".,;:!?"


def _format_link(label: str, url: str) -> str:
    clean_label = label.strip()
    clean_url = url.strip()
    if not clean_label or clean_label == clean_url:
        return clean_url
    return f"{clean_label} ({clean_url})"


def _format_bullet(indent: str) -> str:
    expanded_len = len(indent.expandtabs(4))
    prefix = "  " if expanded_len >= 4 else ""
    return f"{prefix}\u2022 "


def _collapse_inline_spaces(line: str) -> str:
    stripped_right = line.rstrip()
    if not stripped_right:
        return ""
    lead_len = len(stripped_right) - len(stripped_right.lstrip(" \t"))
    lead = stripped_right[:lead_len]
    body = _INLINE_SPACES_RE.sub(" ", stripped_right[lead_len:])
    return lead + body


def sanitize_plain_text(text: str | None) -> str:
    """Convert Markdown and simple HTML formatting into clean, idempotent plain text."""
    if not text:
        return ""
    s = str(text).replace("\r\n", "\n").replace("\r", "\n")
    s = s.replace("&nbsp;", " ")

    # 1. Strip safe HTML formatting tags while preserving text and links
    s = _HTML_ANCHOR_RE.sub(lambda m: _format_link(m.group(2), m.group(1)), s)
    s = _HTML_BR_RE.sub("\n", s)
    s = _HTML_CELL_END_RE.sub(" | ", s)
    s = _HTML_BLOCK_END_RE.sub("\n", s)
    s = _HTML_LI_START_RE.sub("\u2022 ", s)
    s = _HTML_FORMAT_TAG_RE.sub("", s)

    # 2. Unwrap inline fenced code and inline backticks
    s = _INLINE_FENCE_RE.sub(r"\1", s)
    s = _INLINE_CODE_RE.sub(r"\1", s)

    # 3. Convert Markdown images and links
    s = _MD_IMAGE_RE.sub(lambda m: _format_link(m.group(1), m.group(2)), s)
    s = _MD_LINK_RE.sub(lambda m: _format_link(m.group(1), m.group(2)), s)
    s = _MD_REL_LINK_RE.sub(r"\1", s)

    # 4. Protect bare URLs so underscores/stars inside URLs are never altered
    urls: list[str] = []

    def _stash_url(match: re.Match[str]) -> str:
        raw_url = match.group(0)
        trailing = ""
        while raw_url and raw_url[-1] in _TRAILING_URL_PUNCT:
            trailing = raw_url[-1] + trailing
            raw_url = raw_url[:-1]
        token = f"{_URL_PLACEHOLDER_PREFIX}{len(urls)}{_URL_PLACEHOLDER_SUFFIX}"
        urls.append(raw_url)
        return token + trailing

    s = _BARE_URL_RE.sub(_stash_url, s)

    # 5. Unescape backslash-escaped Markdown punctuation (keeps Windows paths intact)
    s = _ESCAPED_MD_RE.sub(r"\1", s)

    # 6. Process line-level constructs: fences, tables, rules, headings, quotes, bullets
    cleaned_lines: list[str] = []
    for line in s.split("\n"):
        if _FENCE_LINE_RE.match(line):
            continue
        if _TABLE_SEP_RE.match(line) or _HR_RE.match(line):
            continue
        line = _BLOCKQUOTE_RE.sub("", line)
        line = _HEADING_RE.sub(r"\1", line)

        stripped = line.strip()
        if stripped.startswith("|") and "|" in stripped[1:]:
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            line = " | ".join(c for c in cells if c)
        else:
            line = _CHECKBOX_RE.sub(lambda m: _format_bullet(m.group(1)), line)
            line = _BULLET_RE.sub(lambda m: _format_bullet(m.group(1)), line)
        cleaned_lines.append(line.rstrip())

    s = "\n".join(cleaned_lines)

    # 7. Strip inline emphasis/strikethrough (iterated for nested markers)
    for _ in range(5):
        prev = s
        s = _BOLD_ITALIC_STAR_RE.sub(r"\1", s)
        s = _BOLD_ITALIC_UNDER_RE.sub(r"\1", s)
        s = _BOLD_INLINE_RE.sub(r"\1", s)
        s = _BOLD_MULTI_RE.sub(r"\1", s)
        s = _UNDER_BOLD_RE.sub(r"\1", s)
        s = _STRIKE_RE.sub(r"\1", s)
        s = _ITALIC_STAR_RE.sub(r"\1", s)
        s = _ITALIC_UNDER_RE.sub(r"\1", s)
        if s == prev:
            break

    # 8. Remove dangling/unclosed Markdown marker tokens (keep single * for math and ~ for approx)
    s = s.replace("**", "")
    s = s.replace("~~", "")
    s = s.replace("`", "")

    # 9. Restore protected URLs
    for idx, url in enumerate(urls):
        s = s.replace(f"{_URL_PLACEHOLDER_PREFIX}{idx}{_URL_PLACEHOLDER_SUFFIX}", url)

    # 10. Normalize spacing and blank lines
    final_lines = [_collapse_inline_spaces(line) for line in s.split("\n")]
    s = "\n".join(final_lines)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()
