"""Rating from the notification: one tap on the phone becomes a rating in the library.

Each pushed item carries three buttons: Useful, Not useful, Knew it. A tap makes the phone
post one short line to a second, private ntfy topic (AVATAR_NTFY_FEEDBACK_TOPIC). Nothing of
ours listens on the internet: the next delivery run reads that topic and records what it
finds. So a rating lands at the next run, not instantly.

A line is only believed if all of these hold:

* it has the exact form `rate <item id> <kind> <signature>`;
* the kind is one of the three on the buttons;
* the item was actually pushed (a `sent` delivery event exists for it);
* when a signing key is set (AVATAR_FEEDBACK_KEY), the signature is the HMAC of the item id
  and kind under that key. The key never leaves the job; only signatures go to the phone.

The topic name is itself a secret, so the signature is a second lock: someone who learned the
topic still could not forge a rating, and with or without it nothing but a rating of an item
already sent can ever be written.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
from typing import Any, Protocol

import httpx

from .library import Library

CURSOR = "feedback:ntfy"
# What the three buttons say, and the rating each records. ntfy allows three actions.
BUTTONS: tuple[tuple[str, str], ...] = (
    ("Useful", "useful"),
    ("Not useful", "not_useful"),
    ("Knew it", "knew_it"),
)
KINDS = frozenset(kind for _, kind in BUTTONS)
_LINE = re.compile(r"^rate (\S{1,200}) ([a-z_]{1,20}) ([0-9a-f]{16}|-)$")


def sign(key: str, item_id: str, kind: str) -> str:
    """Signature a button carries. '-' when no key is configured."""
    if not key:
        return "-"
    mac = hmac.new(key.encode(), f"{item_id}\n{kind}".encode(), hashlib.sha256)
    return mac.hexdigest()[:16]


def line(key: str, item_id: str, kind: str) -> str:
    return f"rate {item_id} {kind} {sign(key, item_id, kind)}"


class Inbox(Protocol):
    def poll(self, since: str | None) -> list[tuple[str, str]]:
        """(message id, text) of messages after `since`, oldest first."""


class NtfyFeedback:
    """The private topic the buttons write to, and the buttons themselves."""

    def __init__(
        self,
        topic: str,
        *,
        server: str = "https://ntfy.sh",
        token: str | None = None,
        key: str = "",
        client: httpx.Client | None = None,
    ) -> None:
        if not topic:
            raise ValueError("no feedback topic (AVATAR_NTFY_FEEDBACK_TOPIC)")
        self.url = f"{server.rstrip('/')}/{topic}"
        self.token, self.key = token, key
        self._http = client or httpx.Client(timeout=20.0)

    @classmethod
    def from_env(cls, client: httpx.Client | None = None) -> NtfyFeedback | None:
        """The feedback topic from the environment, or None when it is not set up."""
        topic = os.environ.get("AVATAR_NTFY_FEEDBACK_TOPIC", "")
        if not topic:
            return None
        return cls(
            topic,
            server=os.environ.get("AVATAR_NTFY_SERVER", "https://ntfy.sh"),
            token=os.environ.get("AVATAR_NTFY_TOKEN") or None,
            key=os.environ.get("AVATAR_FEEDBACK_KEY", ""),
            client=client,
        )

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def actions(self, item_id: str) -> list[dict[str, Any]]:
        out = []
        for label, kind in BUTTONS:
            a: dict[str, Any] = {
                "action": "http",
                "label": label,
                "url": self.url,
                "method": "POST",
                "body": line(self.key, item_id, kind),
                "clear": True,
            }
            if self.token:
                a["headers"] = self._headers()
            out.append(a)
        return out

    def poll(self, since: str | None) -> list[tuple[str, str]]:
        r = self._http.get(
            self.url + "/json",
            params={"poll": "1", "since": since or "all"},
            headers=self._headers(),
        )
        if not r.is_success:
            # Not raise_for_status(): its message quotes the address, and the topic's name is
            # in it. Whoever catches this may log what it says.
            raise httpx.HTTPStatusError(
                f"ntfy answered {r.status_code}", request=r.request, response=r
            )
        out = []
        for raw in r.text.splitlines():
            if not raw.strip():
                continue
            m = json.loads(raw)
            if not isinstance(m, dict):  # a ValueError: what read_ratings survives
                raise ValueError("ntfy answered something that is not a message")
            if m.get("event") == "message":
                out.append((str(m["id"]), str(m.get("message", ""))))
        return out


def collect(lib: Library, inbox: Inbox, *, key: str = "") -> dict[str, Any]:
    """Read taps since the last run and record the valid ones as ratings.

    The cursor moves past every message read, valid or not, so a bad line is counted once and
    never looked at again. A second tap on the same item is a new rating: the latest one wins,
    which is how the owner changes his mind.
    """
    msgs = inbox.poll(lib.get_cursor(CURSOR))
    # Also a push whose answer never came, or whose run died: a tap on it shows that it arrived.
    sent = {
        r["item_id"]
        for r in lib.db.execute(
            "SELECT item_id FROM deliveries WHERE event IN ('claimed', 'sent', 'unknown')"
        )
    }
    out: dict[str, Any] = {"read": len(msgs), "rated": [], "rejected": {}}

    def reject(why: str) -> None:
        out["rejected"][why] = out["rejected"].get(why, 0) + 1

    last = None
    for mid, text in msgs:
        last = mid
        m = _LINE.match(text.strip())
        if m is None:
            reject("not a rating")
            continue
        item_id, kind, sig = m.groups()
        if kind not in KINDS:
            reject("unknown kind")
        elif not hmac.compare_digest(sig, sign(key, item_id, kind)):
            reject("bad signature")
        elif item_id not in sent:
            reject("item was never sent")
        else:
            lib.add_feedback(item_id, kind, note="from the notification")
            out["rated"].append((item_id, kind))
    if last is not None:
        lib.set_cursor(CURSOR, last)
    return out
