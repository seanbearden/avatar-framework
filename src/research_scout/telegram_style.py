"""Presentation for the Telegram Bot API, shared by chat and background jobs."""

from __future__ import annotations

from typing import Any

MAX_MESSAGE_CHARS = 4096
MAX_CAPTION_CHARS = 1024


def split_message(text: str) -> list[str]:
    """Keep long replies in order, breaking at lines or words when possible."""
    text = text.strip() or "(empty reply)"
    parts = []
    while len(text) > MAX_MESSAGE_CHARS:
        head = text[: MAX_MESSAGE_CHARS + 1]
        cut = head.rfind("\n")
        if cut < MAX_MESSAGE_CHARS // 2:
            cut = max(cut, head.rfind(" "))
        if cut < MAX_MESSAGE_CHARS // 2:
            cut = MAX_MESSAGE_CHARS
        parts.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    return [*parts, text] if text else parts


def _bold_heading(text: str, heading: str) -> list[dict[str, str | int]]:
    if heading.strip() and (text == heading or text.startswith(heading + "\n")):
        # Telegram measures entity spans in UTF-16 code units, even for Python's one-character emoji.
        return [{"type": "bold", "offset": 0, "length": len(heading.encode("utf-16-le")) // 2}]
    return []


def message_fields(text: str, *, heading: str = "") -> dict[str, Any]:
    """One message or edit. Only an explicit heading is styled; text is always literal."""
    text = text[:MAX_MESSAGE_CHARS]
    # Telegram fetches preview URLs on its servers, even when nobody taps the link.
    fields: dict[str, Any] = {"text": text, "link_preview_options": {"is_disabled": True}}
    if entities := _bold_heading(text, heading):
        fields["entities"] = entities
    return fields


def caption_fields(text: str, *, heading: str = "") -> dict[str, Any]:
    text = text[:MAX_CAPTION_CHARS]
    fields: dict[str, Any] = {"caption": text}
    if entities := _bold_heading(text, heading):
        fields["caption_entities"] = entities
    return fields


def notice_text(title: str, body: str, url: str) -> str:
    """Title, body, link. If space runs out, keep the link intact when it fits."""
    words = "\n\n".join(part for part in (title, body) if part)
    if not words:
        return url if len(url) <= MAX_MESSAGE_CHARS else "(link too long)"
    if url and len(url) + 2 < MAX_MESSAGE_CHARS:
        room = MAX_MESSAGE_CHARS - len(url) - 2
        tail = "\n\n" + url
    else:
        room = MAX_MESSAGE_CHARS
        tail = ""
    if len(words) > room:
        words = words[: room - 1].rstrip() + "…"
    return words + tail
