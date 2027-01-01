"""Rating in Telegram: one tap under an item becomes a rating in the library.

Whatever the avatar shows the owner in Telegram as a card carries three buttons: Useful, Not
useful, Knew it. A find is a card; so is each item under `/digest`. This is the Telegram
counterpart of the ntfy buttons in feedback.py, and it ends in the same place:
`Library.add_feedback`.

How a tap travels:

1. Whoever shows an item asks for its ticket (`ticket_for`): a random id that stands for the
   item. The library remembers which item (`rating_tickets`); the chat bucket holds only when
   the ticket expires (`ratings/tickets/<id>.json`). A button carries the ticket and the kind,
   19 of the 64 bytes Telegram allows for callback data, so neither the item's id nor anything
   about it rides on the button. An item has one live ticket at a time: shown twice, it is
   still rated once.
2. the owner taps. The chat service (chat_serve.py) has already checked that the tap came from the
   paired private chat. `take_tap` checks the ticket and writes one empty object whose name
   says everything: `ratings/taps/<ticket>/<time>-<kind>`. The chat service never opens the
   library and calls no model. The button he chose gets a tick and the others stay, so a later
   tap is how he changes his mind. When the ticket carries the avatar's forecast of his
   rating (`note_guess`, tailwag.py), the confirmation of the tap says it: "Noted: useful. My
   guess was 41%."
3. The next job that holds the library lists `ratings/taps/` once and records every tap it has
   not seen (`sync_taps`), oldest first, so the latest tap is the rating that stands. A rating
   lands at the next run, not instantly, as with ntfy.

A thumbs up or down on the card itself is the same tap as Useful or Not useful. Telegram says
only which message got the reaction, so whoever sends a card with rating buttons notes its
message id with its ticket (`note_message`, `ratings/cards/<message id>.json`), and
`take_reaction` turns the thumb into a tap. Any other emoji, a reaction on a message that is not
such a card, and a reaction taken back write nothing; a rating stands until another replaces it.

What can be written this way: a rating, of one of the three kinds, of an item the avatar
itself showed with a ticket. A tap for a ticket the library never issued is counted and
ignored, and so is anything in `ratings/taps/` that is not shaped like a tap. A ticket can also
stand for the result of something the avatar tried (follow.py); its rating is kept with the result
and never counts as a rating of the find.
"""

from __future__ import annotations

import json
import re
import secrets
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from .blobs import Blobs
from .clock import utc_iso
from .feedback import BUTTONS

if TYPE_CHECKING:
    from .library import Library

TICKETS = "ratings/tickets/"
TAPS = "ratings/taps/"
CARDS = "ratings/cards/"
# What a ticket stands for when it is the result of something it tried, not a find.
RESULT_PREFIX = "follow:"
# The same for a project of its own from the hobbies study (hobbies_desk.py).
HOBBY_PREFIX = "hobby:"
# The same for a blind card of the benchmark for judging finds (bench.py).
BENCH_PREFIX = "bench:"
# A card stays rateable this long. The chat bucket drops `ratings/` objects a little later
# (infra/chat.tf), so the list `sync_taps` reads stays short.
TICKET_TTL = timedelta(days=30)
# An item shown again reuses its ticket unless the ticket has less than this left.
REUSE_MARGIN = timedelta(days=14)
# callback_data is "<code>:<ticket>". The codes share Telegram's one callback namespace with
# the Kalshi buttons (kalshi_scout/tickets.py) and the time-saver's (timesaver.py).
CODES: dict[str, str] = {"ru": "useful", "rn": "not_useful", "rk": "knew_it"}
_CODE_OF = {kind: code for code, kind in CODES.items()}
TOASTS = {
    "useful": "Noted: useful",
    "not_useful": "Noted: not useful",
    "knew_it": "Noted: you knew it",
}
# Reactions that say the same as a button. "Knew it" has no emoji that plainly means it.
REACTIONS: dict[str, str] = {"👍": "useful", "👎": "not_useful"}
MAX_TAPS_PER_SYNC = 500
_TICKET = re.compile(r"[0-9a-f]{16}")
_GUESS = re.compile(r"\d{1,3}%")  # all a ticket may carry of the forecast: "41%"
_TAP = re.compile(r"^ratings/taps/([0-9a-f]{16})/(\d{13})-(ru|rn|rk)$")

Keyboard = list[list[dict[str, str]]]


# ---- the job's side: tickets and buttons --------------------------------------------------------


def ticket_for(lib: Library, chat_blobs: Blobs, item_id: str, now: datetime) -> str:
    """The item's live ticket, issued now if it has none with enough time left.

    The caller must save the library before the card goes out: a ticket the library does not
    know is a button whose taps are ignored."""
    row = lib.db.execute(
        "SELECT ticket FROM rating_tickets WHERE item_id = ? AND expires_at >= ? "
        "ORDER BY expires_at DESC LIMIT 1",
        (item_id, utc_iso(now + REUSE_MARGIN)),
    ).fetchone()
    if row is not None:
        return str(row["ticket"])
    tid = secrets.token_hex(8)
    expires = now + TICKET_TTL
    chat_blobs.put(
        f"{TICKETS}{tid}.json",
        json.dumps({"expires_at": utc_iso(expires)}).encode(),
        if_absent=True,
    )
    with lib.db:
        lib.db.execute(
            "INSERT INTO rating_tickets (ticket, item_id, issued_at, expires_at) VALUES (?,?,?,?)",
            (tid, item_id, utc_iso(now), utc_iso(expires)),
        )
    return tid


def note_guess(chat_blobs: Blobs, tid: str, guess: str) -> None:
    """Put the avatar's forecast of his rating (tailwag.py) on the item's ticket, so that the
    confirmation of his tap can say it. Nothing but a bare percentage is written, and a ticket
    that is not on file is left alone."""
    if not _GUESS.fullmatch(guess):
        return
    name = f"{TICKETS}{tid}.json"
    try:
        data = json.loads(chat_blobs.get(name) or b"")
    except ValueError:
        return
    if isinstance(data, dict) and "expires_at" in data and data.get("guess") != guess:
        chat_blobs.put(name, json.dumps({**data, "guess": guess}).encode())


def keyboard(tid: str, chosen: str | None = None) -> Keyboard:
    """One row of three buttons. `chosen` marks the rating already given."""
    return [
        [
            {
                "text": ("✓ " if kind == chosen else "") + label,
                "callback_data": f"{_CODE_OF[kind]}:{tid}",
            }
            for label, kind in BUTTONS
        ]
    ]


def note_message(chat_blobs: Blobs | None, message_id: Any, keys: Keyboard | None) -> None:
    """Remember which ticket the card just sent carries, so that a reaction on it can be read
    as a rating. A message without rating buttons is not noted. Never raises: the card has
    already gone out, and without this only the reactions on it are lost."""
    if chat_blobs is None or type(message_id) is not int:
        return
    buttons = (parse_callback(b.get("callback_data", "")) for row in keys or [] for b in row)
    tid = next((found[1] for found in buttons if found), None)
    if tid is None:
        return
    try:
        chat_blobs.put(f"{CARDS}{message_id}.json", json.dumps({"ticket": tid}).encode())
    except Exception as exc:  # noqa: BLE001
        print(f"ratings: card not noted: {type(exc).__name__}")


# ---- the chat service's side: one tap -----------------------------------------------------------


def parse_callback(data: str) -> tuple[str, str] | None:
    """(kind, ticket) when `data` is a rating button's, else None."""
    code, _, tid = data.partition(":")
    if code in CODES and _TICKET.fullmatch(tid):
        return CODES[code], tid
    return None


def take_tap(
    chat_blobs: Blobs, kind: str, tid: str, *, now: datetime | None = None
) -> tuple[str, Keyboard]:
    """the owner tapped a rating button. Returns the toast and the keyboard the card should now
    show; an empty keyboard takes the buttons away (the card can no longer be rated)."""
    now = now or datetime.now(UTC)
    raw = chat_blobs.get(f"{TICKETS}{tid}.json")
    try:
        ticket = json.loads(raw or b"")
        expires = datetime.fromisoformat(ticket["expires_at"])
    except (ValueError, KeyError, TypeError):
        return "That one is no longer on file", []
    if now >= expires:
        return "Too old to rate now", []
    stamp = int(now.timestamp() * 1000)
    chat_blobs.put(f"{TAPS}{tid}/{stamp:013d}-{_CODE_OF[kind]}", b"", if_absent=True)
    # The avatar's forecast of this rating, written before the card went out (`note_guess`).
    guess = str(ticket.get("guess", ""))
    said = f". My guess was {guess}." if _GUESS.fullmatch(guess) else ""
    return TOASTS[kind] + said, keyboard(tid, chosen=kind)


def parse_reaction(reaction: dict[str, Any]) -> str | None:
    """The rating that a `message_reaction` update adds, or None: another emoji, a reaction
    taken back, or both thumbs at once."""

    def kinds(key: str) -> set[str]:
        shown = reaction.get(key)
        return {
            REACTIONS[str(r.get("emoji"))]
            for r in (shown if isinstance(shown, list) else [])
            if isinstance(r, dict) and r.get("type") == "emoji" and str(r.get("emoji")) in REACTIONS
        }

    added = kinds("new_reaction") - kinds("old_reaction")
    return added.pop() if len(added) == 1 else None


def take_reaction(
    chat_blobs: Blobs, kind: str, message_id: int, *, now: datetime | None = None
) -> str | None:
    """the owner put a thumb on a message. What came of it, or None when it is not a rateable card."""
    try:
        tid = str(json.loads(chat_blobs.get(f"{CARDS}{message_id}.json") or b"")["ticket"])
    except (ValueError, KeyError, TypeError):
        return None
    return take_tap(chat_blobs, kind, tid, now=now)[0] if _TICKET.fullmatch(tid) else None


# ---- the job's side again: taps into the library ------------------------------------------------


def rate_result(lib: Library, follow_id: str, kind: str, at: str) -> str:
    """His rating of a result. Kept apart from the ratings of finds: it says something about
    the work done on a find, not about the pick."""
    row = lib.db.execute("SELECT rating FROM follows WHERE id = ?", (follow_id,)).fetchone()
    if row is None:
        return "the result is gone"
    if row["rating"] == kind:
        return "same as before"
    with lib.db:
        lib.db.execute(
            "UPDATE follows SET rating = ?, rated_at = ? WHERE id = ?", (kind, at, follow_id)
        )
    return "rated"


def rate_hobby(lib: Library, card: str, kind: str) -> str:
    """His rating of a project of its own. It goes to the hobbies study and nowhere else."""
    name = f"{HOBBY_PREFIX}rating:{card}"
    if lib.get_cursor(name) == kind:
        return "same as before"
    lib.set_cursor(name, kind)
    return "rated"


def rate_blind(lib: Library, name: str, kind: str) -> str:
    """His answer on a blind card (bench.py). It is the benchmark's and nothing else reads it: these
    finds were drawn at random, so as ratings they would say that his taste had changed."""
    bench, _, item_id = name.partition(":")
    with lib.db:
        cur = lib.db.execute(
            "UPDATE bench_cards SET rating = ? WHERE bench = ? AND item_id = ? AND earlier = 0",
            (kind, bench, item_id),
        )
    return "rated" if cur.rowcount else "the card is gone"


def sync_taps(lib: Library, chat_blobs: Blobs | None) -> dict[str, Any] | None:
    """Record the taps not seen before as ratings. None when there is no chat bucket.

    Every object read is written to `rating_taps` with what became of it, so it is looked at
    once. The same rating twice in a row is one rating: a second tap on the ticked button adds
    nothing."""
    if chat_blobs is None:
        return None

    seen = {r["name"] for r in lib.db.execute("SELECT name FROM rating_taps")}
    fresh = [n for n in chat_blobs.list(TAPS) if n not in seen]
    tickets = {
        r["ticket"]: r["item_id"]
        for r in lib.db.execute("SELECT ticket, item_id FROM rating_tickets")
    }
    out: dict[str, Any] = {"read": 0, "rated": [], "rejected": {}}
    taps: list[tuple[str, str, str | None, str | None]] = []  # (time, name, ticket, code)
    for name in fresh:
        m = _TAP.match(name)
        taps.append((m.group(2), name, m.group(1), m.group(3)) if m else ("", name, None, None))
    for stamp, name, tid, code in sorted(taps)[:MAX_TAPS_PER_SYNC]:
        out["read"] += 1
        kind = CODES.get(code or "")
        item_id = tickets.get(tid or "")
        tapped = utc_iso(datetime.fromtimestamp(int(stamp) / 1000, UTC)) if stamp else None
        if kind is None:
            outcome = "not a tap"
        elif item_id is None:
            outcome = "unknown ticket"
        elif item_id.startswith(RESULT_PREFIX):
            # The result of something it tried (follow.py), not a find.
            outcome = rate_result(lib, item_id.removeprefix(RESULT_PREFIX), kind, tapped or "")
        elif item_id.startswith(HOBBY_PREFIX):
            outcome = rate_hobby(lib, item_id.removeprefix(HOBBY_PREFIX), kind)
        elif item_id.startswith(BENCH_PREFIX):
            outcome = rate_blind(lib, item_id.removeprefix(BENCH_PREFIX), kind)
        elif lib.get_item(item_id) is None:
            outcome = "the item is gone"
        else:
            last = lib.db.execute(
                "SELECT kind FROM feedback WHERE item_id = ? ORDER BY id DESC LIMIT 1", (item_id,)
            ).fetchone()
            if last is not None and last["kind"] == kind:
                outcome = "same as before"
            else:
                lib.add_feedback(item_id, kind, note="from Telegram")
                out["rated"].append((item_id, kind))
                outcome = "rated"
        if outcome not in ("rated", "same as before"):
            out["rejected"][outcome] = out["rejected"].get(outcome, 0) + 1
        with lib.db:
            lib.db.execute(
                "INSERT INTO rating_taps (name, ticket, kind, tapped_at, outcome, seen_at) "
                "VALUES (?,?,?,?,?,?)",
                (name, tid, kind, tapped, outcome, utc_iso(datetime.now(UTC))),
            )
    return out
