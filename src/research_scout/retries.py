"""What a retry is told, for the two loops that write code (skillsmith.py, workshop_agent.py).

A retry only helps if something about it differs from the try before. Each one is therefore given
the draft that failed, not only the error, so it repairs that draft instead of guessing a new one.
When the same failure comes back it is told so and asked for a different approach, and when the
very same draft comes back the loop stops: running it again would show nothing new.
"""

from __future__ import annotations

import re

from . import fence

MAX_DRAFT_CHARS = 30_000

HEAD = "Your previous attempt did not work:"
SAME_AGAIN = (
    "This is the same failure as the attempt before it, so that repair did not touch the cause. "
    "Work out why it still fails and take a different approach."
)
REPEATED_DRAFT = "it sent the same draft again after being told what was wrong"

# What differs between two runs of the same failure: times, addresses, scratch paths, line numbers.
_NOISE = re.compile(
    r"\b\d+(?:\.\d+)?\s?(?:s|ms|seconds)\b|0x[0-9a-f]+|/tmp/\S+|(?<=:)\d+(?=:)|(?<=line )\d+", re.I
)


def same_failure(a: str, b: str) -> bool:
    """Whether two failures say the same thing, apart from what changes on every run."""

    def key(text: str) -> str:
        return " ".join(_NOISE.sub("#", text).split())

    return bool(a.strip()) and key(a) == key(b)


def note(problem: str, draft: str, *, again: bool, about: str) -> str:
    """The part of a prompt that carries the last attempt. `about` says what the draft is and how
    to answer it. The draft was written after reading strangers' text, so it is fenced too."""
    shown = fence.clean(draft[:MAX_DRAFT_CHARS], ("untrusted",))
    if len(draft) > MAX_DRAFT_CHARS:
        shown += "\n(cut here: the rest is not shown)"
    parts = [f"{HEAD}\n{problem}"]
    if again:
        parts.append(SAME_AGAIN)
    parts.append(f"{about}\n<untrusted>\n{shown}\n</untrusted>")
    return "\n" + "\n\n".join(parts) + "\n"
