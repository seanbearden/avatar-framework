"""What kind of outage an error is, told from its words. Standard library only.

An account out of credit does not mend by itself, so the owner is told at once and nothing is tried a
hundred times. A refused key is the same. A service that asks for less, or is down, usually is
back by the next run, so it is told when it lasts (outage.py, audit.py)."""

from __future__ import annotations

import re
from typing import Literal

Kind = Literal["", "credit", "key", "rate", "down"]

# What stands before a status code: in a provider's words, in ours (errtext.py) and in those of
# httpx, "Server error '502 Bad Gateway' for url ...".
_CODE = r"((error code|http|answered):? |(client|server) error ')"

# In this order: a spend cap can come as a 429 and an empty account as a 400, so the words are
# asked before the status (https://platform.claude.com/docs/en/api/errors, read 2026-12-24).
_KINDS: tuple[tuple[Kind, re.Pattern[str]], ...] = (
    (
        "credit",
        re.compile(
            r"credit balance|billing_error|insufficient[_ ](credit|quota|funds|balance)"
            rf"|{_CODE}402\b|payment required|usage limits?\b"
            r"|spend(ing)?[_ -](limit|cap)|out of credit",
            re.I,
        ),
    ),
    (
        "key",
        re.compile(
            r"authentication_?error|permission_error|PermissionDenied|invalid x-api-key"
            r"|could not resolve authentication method"  # the SDK's own, when no key is set
            rf"|{_CODE}40[13]\b",
            re.I,
        ),
    ),
    (
        "rate",
        re.compile(
            r"rate_?limit|too many requests|resource_?exhausted"
            rf"|{_CODE}429\b",
            re.I,
        ),
    ),
    (
        "down",
        re.compile(
            r"overloaded|APIConnectionError|APITimeoutError|InternalServerError|timed? ?out"
            r"|Connect(ion)?(Error|Timeout)|ReadTimeout|RemoteProtocolError|ReadError|api_error"
            rf"|{_CODE}5\d\d\b",
            re.I,
        ),
    ),
)
_TIMEOUT = re.compile(r"(?<!Connect)Timeout|timed? ?out", re.I)
# The avatar's own spending caps are not an outage, whatever words they use.
_OWN_CAP = re.compile(r"^\s*(BudgetExceeded\b|budget:)")
STREAK = "failures in a row"  # how the judges' steps say that they gave up (pipeline.py)


def classify(error: BaseException | str) -> Kind:
    """What kind of outage an error is, or "" when it is not one (or cannot be told)."""
    text = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
    if _OWN_CAP.search(text):
        return ""
    return next((kind for kind, words in _KINDS if words.search(text)), "")


def timed_out(error: BaseException | str) -> bool:
    """The question went out and no answer came in time. It may have been answered, and billed."""
    text = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
    return _TIMEOUT.search(text) is not None


def ask_again_in(error: BaseException, otherwise: float, most: float = 60.0) -> float:
    """Seconds to leave a busy service alone before the same request: what it asked for in its
    Retry-After, at most `most`, and `otherwise` when it did not say."""
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    said = str(headers.get("retry-after") or "")
    return min(float(said), most) if re.fullmatch(r"\d+(\.\d+)?", said) else otherwise


def failed_as(error: BaseException | str) -> str:
    """The outcome under which a judge's failed call is written down (library escalations). An
    outage says nothing about the item, so it does not send the item behind the others. A
    timeout may: an item too long to judge times out every time and would hold up the rest."""
    text = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
    return "no_answer" if classify(text) and not timed_out(text) else "error"
