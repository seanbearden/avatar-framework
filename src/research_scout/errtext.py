"""Error text that is safe to log, store and show.

What an error says about itself can hold what must not be written down. An HTTP client quotes
the request it could not make: the address, sometimes a header. Here an address can be the
secret itself (the name of an ntfy topic is the topic's only lock, and a Telegram Bot API
address carries the bot token), and a header carries a token. The delivery job prints its
result to the job log and keeps its last runs in the bucket for the audit (flow.py), so
whatever an error says ends up in both. On 2026-12-21 a rate-limited poll of the rating topic
put that topic's name into the job log this way.

Two rules. The type's name always stays, because it is what a reader of the log needs first.

* An error raised by an HTTP client is told by its type and, when it has a response, by the
  status code. Never by its words: they are the client's account of our request.
* Any other error is told by its own words, with every address cut out of them.

The second rule works on text, so it is a net and not a proof. It removes everything that
starts like an address (`scheme://`) up to the next white space. It cannot see an address
written without a scheme, one with a space in it, or a secret that is not in an address. Code
that puts a secret into an address should not raise an error that quotes it in the first place
(feedback.py, notebook.py).

Standard library only, and nothing here knows which addresses are secret: all of them go.
"""

from __future__ import annotations

import re

REMOVED = "(address removed)"

# A scheme, "://", and everything up to the next white space, less closing punctuation at the
# very end, which belongs to the sentence around it. Nothing inside an address ends it: a
# bracket, a quote and a comma are all allowed in one, and a cut there would leave the rest of
# it in the text. A bare "https://" in quotes is not an address and stays. The scheme is bounded
# so that a long run of letters without "://" costs a few steps a letter, not the run's length.
_URL = re.compile(r"[a-z][a-z0-9+.\-]{0,31}://\S*[^\s'\"`<>()\[\]{}.,;:!?]", re.IGNORECASE)

# Packages whose errors describe a request: the client used here with what it is built on, and
# the one under the bucket client.
_HTTP_CLIENTS = frozenset({"httpx", "httpcore", "h11", "h2", "requests", "urllib3"})

_SCAN = 8_000  # how much of a text is looked at; the rest is dropped unread


def without_urls(text: str) -> str:
    """`text` with every address replaced by a fixed marker."""
    return _URL.sub(REMOVED, text)


def plain(text: str, limit: int = 300) -> str:
    """Words that came from somewhere else (an error, a server's answer, a file in a bucket) as
    they may be logged, stored and shown: without any address, on one line, and at most `limit`
    characters."""
    return " ".join(without_urls(text[:_SCAN]).split())[:limit]


def _from_http_client(exc: BaseException) -> bool:
    """Whether the error's class, or one it is built on, belongs to an HTTP client."""
    return any(c.__module__.partition(".")[0] in _HTTP_CLIENTS for c in type(exc).__mro__)


def error_text(exc: BaseException, limit: int = 300) -> str:
    """The error as `TypeName: words` for a log line or a stored result: on one line, at most
    `limit` characters, and by the two rules above."""
    name = type(exc).__name__
    if _from_http_client(exc):
        code = getattr(getattr(exc, "response", None), "status_code", None)
        told = isinstance(code, int) and not isinstance(code, bool)
        words = f"HTTP {code}" if told else ""
    else:
        words = plain(str(exc), limit)
    return (f"{name}: {words}" if words else name)[:limit]
