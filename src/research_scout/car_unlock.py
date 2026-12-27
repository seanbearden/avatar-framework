"""Unlock the owner's car by calling the avatar from any phone: a PIN on the keypad, then his voice
(docs/car.md, "Unlock by phone").

the owner, 2026-12-27: "What happens if my phone dies and I call the avatar from another phone number
and I ask it to open my Tesla doors?" He picked "PIN plus voice check" on a card that said: any
number, a secret PIN on the keypad, separate from the emergency code phrase, a few wrong tries
lock it, every unlock reported in Telegram, and both checks must pass.

Every other command to the car waits for his tap in Telegram (car_control.py). This is the one
exception he chose, and it does one thing: `door_unlock`.

How a call goes:

1. The caller presses `*`, the PIN, then `#`. The phone service stops the screening recording
   (the tones would be on it) and sends the digits to the chat service (`step: pin`).
2. The chat service, which alone holds the PIN's hash, checks it. Right: a single-use ticket
   for three minutes. Wrong: one strike; three strikes in 24 hours lock unlocking by phone for
   24 hours (a new PIN with `/carpin` opens it sooner). the owner is told in Telegram either way.
3. With a ticket, the phone service records 25 seconds of the caller's side and runs the voice
   check (voiceprint.py) against the voiceprint learned from his own calls. The audio is held in
   memory only and deleted at Telnyx.
4. It sends the ticket and the voice result (`step: unlock`). The chat service spends the ticket,
   and only on "match" sends `door_unlock` through the signing proxy, waking the car first if it
   sleeps. A "no_match" is a strike. the owner is told the outcome in Telegram.

So the phone service, which answers the public, can't unlock the car by itself: it never sees the
PIN's hash, and the chat service unlocks only with a ticket that a right PIN produced.

Lines kept in code: digits and PINs are never logged or stored in the clear (scrypt hash only);
the caller's number goes only into the owner's own Telegram message; the stop switch blocks unlocking;
caller ID and voice alone never unlock anything.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from .blobs import Blobs, read_json

PATH = "/phone/car_unlock"
MAX_BODY = 2048
MARK_PREFIX = "car/calls/"  # phone bucket: a call that typed the PIN (its recording isn't kept)
UNLOCK_OBJECT = "car/unlock.json"  # chat bucket: PIN hash, strikes, lock, live tickets
PIN_MIN, PIN_MAX = 6, 12
MAX_STRIKES = 3
STRIKE_WINDOW = timedelta(hours=24)
LOCK_FOR = timedelta(hours=24)
TICKET_MINUTES = 3
VOICE_SECONDS = 25  # how much of the caller's side the voice check hears
CALL_SECONDS = 240  # a call in unlock mode ends after this, whatever stage it is at
WAKE_TRIES, WAKE_PAUSE_S = 6, 8.0
POST_TIMEOUT_S = 100.0  # waking a sleeping car takes most of a minute
_SCRYPT = {"n": 2**14, "r": 8, "p": 1, "dklen": 32}

USAGE = (
    "/carpin 482915 sets the PIN for unlocking your car by phone (6 to 12 digits; I delete "
    "your message). /carpin shows where it stands, /carpin off turns it off."
)


# ---- the PIN (chat service) -------------------------------------------------------------------


def _hash(pin: str, salt: bytes) -> bytes:
    return hashlib.scrypt(pin.encode(), salt=salt, **_SCRYPT)


def weak(pin: str) -> bool:
    """One digit repeated, or a run up or down (123456, 987654)."""
    if len(set(pin)) == 1:
        return True
    steps = {(int(b) - int(a)) % 10 for a, b in zip(pin, pin[1:], strict=False)}
    return steps in ({1}, {9})


def _state(blobs: Blobs) -> dict[str, Any]:
    rec = read_json(blobs, UNLOCK_OBJECT)
    return rec if isinstance(rec, dict) else {}


def _save(blobs: Blobs, rec: dict[str, Any]) -> None:
    blobs.put(UNLOCK_OBJECT, json.dumps(rec).encode())


def _strikes(rec: dict[str, Any], now: datetime) -> list[str]:
    out = []
    for s in rec.get("strikes") or []:
        try:
            if now - datetime.fromisoformat(str(s)) < STRIKE_WINDOW:
                out.append(str(s))
        except ValueError:
            continue
    return out


def locked_until(rec: dict[str, Any], now: datetime) -> datetime | None:
    try:
        until = datetime.fromisoformat(str(rec.get("locked_until") or ""))
    except ValueError:
        return None
    return until if until > now else None


def pin_command(blobs: Blobs, words: str, now: datetime) -> str:
    """/carpin: set, show or turn off the PIN. The PIN itself is never echoed back."""
    words = words.strip()
    rec = _state(blobs)
    if not words:
        if not rec.get("hash"):
            return "Unlocking your car by phone is off. " + USAGE
        until = locked_until(rec, now)
        if until:
            return (
                "Unlocking by phone is locked after wrong tries until "
                f"{until.astimezone(UTC):%b %-d %H:%M} UTC. A new /carpin opens it now."
            )
        left = MAX_STRIKES - len(_strikes(rec, now))
        return (
            "Unlocking by phone is on: call the avatar from any phone, press star, your PIN, "
            f"then pound, and talk when it asks so it can check your voice. {left} wrong "
            "tries left before it locks for a day."
        )
    if words.lower() == "off":
        blobs.delete(UNLOCK_OBJECT)
        return "Unlocking your car by phone is off, and the PIN is deleted."
    if not re.fullmatch(rf"\d{{{PIN_MIN},{PIN_MAX}}}", words):
        return USAGE
    if weak(words):
        return "Pick a PIN that isn't one digit repeated or a run like 123456."
    salt = secrets.token_bytes(16)
    _save(
        blobs,
        {"hash": _hash(words, salt).hex(), "salt": salt.hex(), "set": now.isoformat()},
    )
    return (
        "PIN saved (only a hash is kept) and I deleted your message. Calling from any phone: "
        "press star, the PIN, then pound; then talk for about twenty seconds so I can check your "
        "voice. Both must pass. Three wrong tries lock it for a day."
    )


def _strike(blobs: Blobs, rec: dict[str, Any], now: datetime) -> int:
    """One wrong try. Returns how many are left; 0 means unlocking just locked."""
    strikes = [*_strikes(rec, now), now.isoformat()]
    rec["strikes"] = strikes
    left = max(MAX_STRIKES - len(strikes), 0)
    if not left:
        rec["locked_until"] = (now + LOCK_FOR).isoformat()
        rec["strikes"] = []
    _save(blobs, rec)
    return left


def check_pin(blobs: Blobs, pin: str, now: datetime) -> tuple[str, str, int]:
    """("ok", ticket, left) | ("wrong", "", left) | ("locked", "", 0) | ("off", "", 0)."""
    rec = _state(blobs)
    if not rec.get("hash"):
        return "off", "", 0
    if locked_until(rec, now):
        return "locked", "", 0
    try:
        want, salt = bytes.fromhex(rec["hash"]), bytes.fromhex(rec["salt"])
    except (KeyError, ValueError):
        return "off", "", 0
    if not (pin.isdigit() and hmac.compare_digest(_hash(pin, salt), want)):
        left = _strike(blobs, rec, now)
        return ("wrong" if left else "locked"), "", left
    ticket = secrets.token_hex(16)
    digest = hashlib.sha256(ticket.encode()).hexdigest()
    tickets = {k: v for k, v in (rec.get("tickets") or {}).items() if str(v) > now.isoformat()}
    tickets[digest] = (now + timedelta(minutes=TICKET_MINUTES)).isoformat()
    rec["tickets"] = tickets
    _save(blobs, rec)
    return "ok", ticket, MAX_STRIKES - len(_strikes(rec, now))


def spend_ticket(blobs: Blobs, ticket: str, now: datetime) -> bool:
    """A ticket from a right PIN, used once, within its three minutes."""
    rec = _state(blobs)
    digest = hashlib.sha256(str(ticket).encode()).hexdigest()
    tickets = dict(rec.get("tickets") or {})
    until = tickets.pop(digest, None)
    if until is None:
        return False
    rec["tickets"] = tickets
    _save(blobs, rec)
    return str(until) > now.isoformat()


# ---- the chat service's endpoint ---------------------------------------------------------------


def _reply(status: int, body: dict[str, Any], note: str) -> tuple[int, bytes, str]:
    return status, json.dumps(body).encode(), note


def handle(
    body: bytes,
    *,
    blobs: Blobs,
    unlock: Callable[[datetime], str] | None,
    tell: Callable[[str], None],
    stopped: Callable[[], bool] | None,
    now: datetime,
) -> tuple[int, bytes, str]:
    """POST /phone/car_unlock from the phone service. Returns status, JSON with what to say on
    the call, and a log line with no digits and no number."""
    try:
        data = json.loads(body)
        step = str(data["step"])
        caller = str(data.get("caller") or "an unknown number")[:20]
    except (ValueError, TypeError, KeyError):
        return _reply(400, {"ok": False}, "car unlock -> malformed")
    if step == "pin":
        result, ticket, left = check_pin(blobs, str(data.get("pin") or "")[: PIN_MAX + 4], now)
        ready = data.get("voice_ready") is True
        if result == "ok" and not ready:
            tell(
                f"Someone entered your car-unlock PIN right on the avatar's line ({caller}), but "
                "the voice check doesn't know your voice yet, so the car stays locked."
            )
            return _reply(200, {"ok": False, "result": "no_voice"}, "car unlock pin -> no voice")
        if result == "ok":
            tell(
                f"Your car-unlock PIN was entered right on the avatar's line ({caller}). "
                "Checking the voice now; the car unlocks only if it matches yours."
            )
            return _reply(
                200, {"ok": True, "result": "ok", "ticket": ticket}, "car unlock pin -> ok"
            )
        if result == "wrong":
            tell(
                f"A wrong car-unlock PIN was entered on the avatar's line ({caller}). "
                f"{left} more wrong {'try' if left == 1 else 'tries'} and it locks for a day."
            )
        elif result == "locked":
            tell(
                f"Car unlocking by phone is locked for a day after wrong tries (last from "
                f"{caller}). Nothing was unlocked. A new /carpin opens it sooner."
            )
        return _reply(200, {"ok": False, "result": result}, f"car unlock pin -> {result}")
    if step == "unlock":
        voice = data.get("voice") if isinstance(data.get("voice"), dict) else {}
        verdict = str(voice.get("result") or "none")
        if not spend_ticket(blobs, str(data.get("ticket") or ""), now):
            return _reply(200, {"ok": False, "result": "expired"}, "car unlock -> no ticket")
        if verdict != "match":
            if verdict == "no_match":
                _strike(blobs, _state(blobs), now)
            tell(
                f"The car-unlock PIN was right on the avatar's line ({caller}), but the voice "
                f"check said {verdict.replace('_', ' ')}, so the car stays locked."
            )
            return _reply(200, {"ok": False, "result": verdict}, f"car unlock -> voice {verdict}")
        if stopped is not None and stopped():
            tell(
                f"Right PIN and your voice from {caller}, but the stop switch is on: not unlocked."
            )
            return _reply(200, {"ok": False, "result": "stopped"}, "car unlock -> stopped")
        if unlock is None:
            return _reply(200, {"ok": False, "result": "no_car"}, "car unlock -> no car")
        said = unlock(now)
        done = said.startswith("Done")
        tell(
            ("Unlocked your car" if done else "Tried to unlock your car")
            + f" after a call from {caller}: right PIN and your voice matched. {said} "
            "Send /car lock to lock it again. If this wasn't you, lock it and send /carpin off."
        )
        return _reply(
            200, {"ok": done, "result": "done" if done else "failed", "said": said},
            f"car unlock -> {'done' if done else 'failed'}",
        )  # fmt: skip
    return _reply(400, {"ok": False}, "car unlock -> unknown step")


def unlock_waking(send: Callable[[str], str], pause: Callable[[float], None] = time.sleep) -> str:
    """`door_unlock`, and if the car sleeps, one wake-up and a few more tries."""
    said = send("unlock")
    if "asleep" not in said:
        return said
    send("wake")
    for _ in range(WAKE_TRIES):
        pause(WAKE_PAUSE_S)
        said = send("unlock")
        if "asleep" not in said:
            return said
    return "The car didn't wake up in time, so it wasn't unlocked."


# ---- the phone service's side -------------------------------------------------------------------


def poster(chat_url: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """POST to the chat service as this service's own Google account."""
    import google.auth.transport.requests
    import httpx
    from google.oauth2 import id_token

    audience = chat_url.rstrip("/")

    def post(payload: dict[str, Any]) -> dict[str, Any]:
        tok = id_token.fetch_id_token(google.auth.transport.requests.Request(), audience)
        resp = httpx.post(
            f"{audience}{PATH}",
            json=payload,
            headers={"Authorization": f"Bearer {tok}"},
            timeout=httpx.Timeout(POST_TIMEOUT_S, connect=5.0),
        )
        resp.raise_for_status()
        out = resp.json()
        return out if isinstance(out, dict) else {}

    return post


ENTER = "Car unlock. Enter your PIN, then press pound."
NO_VOICE = (
    "My voice check doesn't know your voice yet, so I can't unlock the car by phone. the owner "
    "has been told. Goodbye."
)
TALK = (
    "PIN accepted. Now talk to me for about twenty seconds, so I can check that it's your "
    "voice: say where you are and what happened."
)
SAID_BY_RESULT = {
    "wrong": "That PIN is wrong. Press star to try again.",
    "locked": "Unlocking by phone is locked right now. the owner has been told. Goodbye.",
    "off": "Unlocking by phone isn't set up. Goodbye.",
    "no_voice": NO_VOICE,
}
CHECKING = "Got it, checking."
MATCHED = "Your voice matched. Unlocking now; if the car is asleep this takes up to a minute."
NO_MATCH = "I couldn't confirm your voice, so I won't unlock the car. the owner has been told. Goodbye."
UNREACHABLE = "I can't reach the car service right now, so nothing was unlocked. Goodbye."


def end_after(result: str) -> bool:
    return result != "wrong"
