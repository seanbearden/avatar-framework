"""Is a quoted passage really in the text? The one part of a vetter's verdict code can check.

The vetter lists claims, and for each a passage it says it copied from the item or from the
evidence. A model's summary of a text can say more than the text does; a passage that is in
the text cannot. So the check is deliberately dumb: the quote's words, in order, must occur in
the text's words. Case, spacing, punctuation and markup do not count (the same folding the
evidence fingerprint uses, details.py), because a README's `**bold**` and a PDF's ligatures
are not what a quote is about. Nothing here judges whether the passage supports the claim:
that is still the vetter's opinion. What it rules out is a claim with nothing behind it.

A quote may leave words out with "..." between two stretches; each stretch must be found, in
order. Short stretches would match anywhere, so a quote needs MIN_WORDS words in all and each
stretch MIN_STRETCH.
"""

from __future__ import annotations

import re
import unicodedata

MIN_WORDS = 4
MIN_STRETCH = 2
MAX_CHARS = 400
_WORD = re.compile(r"[^\W_]+")
_GAP = re.compile(r"\[\s*(?:\.\.\.|…)\s*\]|\.\.\.+|…")


def words(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFKC", text).casefold())


def _index(haystack: str) -> str:
    return " " + " ".join(words(haystack)) + " "


def found(quote: str, text: str, *, indexed: str | None = None) -> bool:
    """True when the quote's words occur in the text's words, in order, stretch by stretch."""
    quote = quote.strip()
    if not quote or len(quote) > MAX_CHARS:
        return False
    stretches = [w for w in (words(part) for part in _GAP.split(quote)) if w]
    if sum(len(s) for s in stretches) < MIN_WORDS or any(len(s) < MIN_STRETCH for s in stretches):
        return False
    hay = indexed if indexed is not None else _index(text)
    at = 0
    for s in stretches:
        at = hay.find(" " + " ".join(s) + " ", at)
        if at < 0:
            return False
        at += sum(len(w) + 1 for w in s)  # the next stretch starts after this one
    return True


def check(quotes: list[str], text: str) -> list[bool]:
    """`found` for each quote against one text, which is folded only once."""
    hay = _index(text)
    return [found(q, text, indexed=hay) for q in quotes]
