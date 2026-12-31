"""The dates beside a find: when it was found, when its text was last fetched, how old it is.

One short line on every card and digest entry:

    Found Dec 27 · fetched Dec 30 · source 22 months old · old and unchanged: re-check

* **Found** is the day the scout first had the item.
* **Fetched** is the last time its own text came back: from the source that lists it, or when
  its README, paper or page was read for vetting or for the held pile. A fetch that failed does
  not count, and neither does another agent's word about a page. It is stored from 2026-12-30 on
  (`item_fetches`); an item without it says nothing.
* **Source** is the source's own age, from the date it carries, and for a repository the day it
  was last pushed to. Where the source gave no date the line says so.

The flag marks a find that may have gone stale: neither the source's own dates nor anything
fetched shows a change in the last `OLD_DAYS` days. It is only words on a card. It fetches
nothing, pays for nothing and moves nothing up or down the line.
"""

from __future__ import annotations

import re
import sqlite3
from datetime import UTC, date, datetime, tzinfo

from .clock import parse_ts, utc_iso
from .details import NO_DATE, PEERS, SCOUTING, fingerprint, kind_of
from .library import Library
from .models import Item

OLD_DAYS = 180
FLAG = "old and unchanged: re-check"
_DAY = re.compile(r"\d{4}-\d\d-\d\d")


def note_read(lib: Library, item: Item, detail: str, at: datetime) -> None:
    """The item's README, paper or page was fetched. Nothing is noted when no text came back."""
    if mark := fingerprint(detail):
        lib.note_fetch(item.id, utc_iso(at), kind=kind_of(detail), mark=mark)


def _dated(item: Item) -> bool:
    """Does `published` come from the source? A link another agent sent carries the day it was
    sent, and a page that gave a scouting round no date carries the day of the round."""
    if item.source == PEERS:
        return False
    return not (item.id.startswith(f"{SCOUTING}:") and NO_DATE in item.abstract)


def _day(text: object) -> datetime | None:
    found = _DAY.match(str(text or ""))
    return parse_ts(found[0]) if found else None


def _age(days: int) -> str:
    if days == 0:
        return "from today"
    if days < 60:
        return f"{days} day{'s' if days != 1 else ''} old"
    months = int(days / 30.44)
    return f"{months} months old" if months < 24 else f"{int(days / 365.25)} years old"


def line(lib: Library, item: Item, now: datetime, tz: tzinfo) -> str:
    """The line for a card or a digest entry, with days on the `tz` clock. "" when the library
    cannot say: a card without its dates beats no card."""
    try:
        found = lib.db.execute("SELECT first_seen FROM items WHERE id = ?", (item.id,)).fetchone()
        row = lib.db.execute("SELECT * FROM item_fetches WHERE item_id = ?", (item.id,)).fetchone()
    except sqlite3.Error:
        return ""
    today = now.astimezone(tz).date()

    def day(d: date) -> str:
        return f"{d:%b} {d.day}" + (f", {d.year}" if d.year != today.year else "")

    first = parse_ts(found["first_seen"]) if found else None
    fetched = parse_ts(row["fetched_at"]) if row else None
    parts = []
    if first and fetched and first.astimezone(tz).date() == fetched.astimezone(tz).date():
        parts.append(f"Found and fetched {day(first.astimezone(tz).date())}")
    else:
        if first:
            parts.append(f"Found {day(first.astimezone(tz).date())}")
        if fetched:
            parts.append(f"fetched {day(fetched.astimezone(tz).date())}")
    if not _dated(item):
        return " · ".join([*parts, "source gives no date"])

    age = (now - item.published).days
    source = f"source {_age(age)}" if age >= 0 else f"source dated {day(item.published.date())}"
    pushed = [
        d for d in (_day(row["updated"]) if row else None, _day(item.extra.get("pushed_at"))) if d
    ]
    updated = max(pushed, default=None)
    if updated and updated.date() > item.published.date():
        source += f", updated {day(updated.date())}"
    parts.append(source)
    if fetched and row:
        changes = [item.published.astimezone(UTC), updated, parse_ts(row["changed_at"])]
        if (now - max(c for c in changes if c)).days >= OLD_DAYS:
            parts.append(FLAG)
    return " · ".join(parts)
