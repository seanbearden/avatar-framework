"""Fits the brief into a prompt without losing its end.

The brief is the digest, then what the avatar's jobs do and where they stand, then, on a call, the
last turns of the owner's chat. Cutting it at a length lost the end first, so on a day with a long digest
the avatar could not say whether its Moltbook job was running (seen live, 2026-12-27).
"""

from __future__ import annotations

from .fence import clean, short

JOBS_HEAD = "## What my jobs do"
LIMIT = 12_000
DIGEST_MIN = 4_000  # the digest keeps at least this much
END_MIN = 3_000  # and so do the last parts, where a call has his recent chat
CUT = "\n(The rest of the digest is left out here; the owner can read it with /digest.)\n\n"


def fit(brief: str, limit: int = LIMIT) -> str:
    """The brief in at most `limit` characters: the digest is shortened, what follows it is kept.
    It goes into a system prompt with titles strangers wrote, so none may close its fence."""
    brief = clean(brief)
    if len(brief) <= limit:
        return brief
    # The last one: a title quoted in the digest could hold the same words.
    at = brief.rfind(f"\n{JOBS_HEAD}\n")
    if at < 0:
        return short(brief, limit)
    rest, room = brief[at + 1 :], limit - DIGEST_MIN
    if len(rest) > room:
        rest = short(rest, room - END_MIN) + "\n" + rest[1 - END_MIN :]
    head = brief[: at + 1][: limit - len(rest) - len(CUT)]
    return head.rsplit("\n", 1)[0] + CUT + rest
