"""One ledger for what the chat, the phone and the video calls spend in a day.

Each of the three keeps its own records in its own bucket and checked the avatar's daily cap
against the library's figure plus its own spending only, so together they could pass it: the
library's figure is as old as the last scout run, and none of them saw the other two.

The ledger is in the chat's bucket. The phone and the video service tell the chat service what
each call cost when it ends (`call_tools.PURSE`, over the signed path their tools already use)
and are told what the others have spent since the library's figure was written. They keep that
answer in their own bucket, and their `spent()` adds it to the avatar's day. The chat reads the
ledger directly.

What this does not do: hold a call's worst case while it runs (a call that starts during
another service's call does not see it), or touch a service's own cap. An answer that never
arrives leaves the last one in place, so the figure can be low but never invented.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable, Iterable
from datetime import UTC, datetime, timedelta
from typing import Any

from .blobs import Blobs, read_json
from .clock import ET

NAME = "purse"  # the name on the signed path (call_tools.handle)
PREFIX = "purse/"  # chat bucket: purse/YYYY-MM-DD/<where>-<session>.json
OTHERS_OBJECT = "purse/others.json"  # phone and video buckets: the chat service's last answer
WHERES = ("phone", "video")
MAX_RECORD_USD = 5.00  # no call costs more; a larger report is a fault, not a figure
# The scout job copies every service's records into the library and then writes the briefs, a
# few minutes apart. A record older than the brief by more than this is in the library's figure.
MERGED_AFTER = timedelta(hours=1)
LOOK_EVERY = timedelta(minutes=1)
_SESSION = re.compile(r"[^A-Za-z0-9_-]")


def day_of(now: datetime) -> str:
    return f"{now.astimezone(ET):%Y-%m-%d}"


def _when(raw: Any) -> datetime | None:
    try:
        at = datetime.fromisoformat(str(raw))
    except ValueError:
        return None
    return at if at.tzinfo else at.replace(tzinfo=UTC)


def fresh(records: Iterable[dict[str, Any]], brief_ts: Any, now: datetime) -> list[dict[str, Any]]:
    """The records the library's figure in today's brief cannot hold yet. With no brief from
    today the figure counts as zero, so every record is kept."""
    written = _when(brief_ts)
    if written is None or day_of(written) != day_of(now):
        return list(records)
    cut = written - MERGED_AFTER
    out = []
    for rec in records:
        at = _when(rec.get("ts"))
        if at is None or at > cut:
            out.append(rec)
    return out


def total(records: Iterable[dict[str, Any]]) -> float:
    out = 0.0
    for rec in records:
        try:
            out += max(0.0, float(rec.get("usd", 0)))
        except (TypeError, ValueError):
            continue
    return round(out, 6)


# ---- the chat service's side ------------------------------------------------------------------


def records(blobs: Blobs, now: datetime) -> list[dict[str, Any]]:
    out = []
    for name in blobs.list(f"{PREFIX}{day_of(now)}/"):
        rec = read_json(blobs, name)
        if isinstance(rec, dict) and rec.get("where") in WHERES:
            out.append(rec)
    return out


def calls_day(blobs: Blobs, brief_ts: Any, now: datetime) -> float:
    """What the phone and the video calls have reported today, beyond the library's figure."""
    return total(fresh(records(blobs, now), brief_ts, now))


def report(
    blobs: Blobs,
    args: Any,
    now: datetime,
    *,
    brief_ts: Any,
    chat_today: Iterable[dict[str, Any]],
) -> tuple[bool, float]:
    """Keep one call's cost, if the report carries one, and answer what everything else has
    spent today beyond the library's figure: the chat, and the other service's calls."""
    where = args.get("where") if isinstance(args, dict) else None
    if where not in WHERES:
        return False, 0.0
    session = _SESSION.sub("", str(args.get("session", "")))[:80]
    kept = False
    if session and "usd" in args:
        try:
            usd = float(args["usd"])
        except (TypeError, ValueError):
            usd = -1.0
        if 0.0 <= usd <= MAX_RECORD_USD:
            rec = {"where": where, "usd": round(usd, 6), "ts": now.astimezone(UTC).isoformat()}
            blobs.put(f"{PREFIX}{day_of(now)}/{where}-{session}.json", json.dumps(rec).encode())
            kept = True
    theirs = [r for r in records(blobs, now) if r.get("where") != where]
    others = total(fresh(theirs, brief_ts, now)) + total(fresh(chat_today, brief_ts, now))
    return kept, round(others, 6)


# ---- the phone's and the video service's side -------------------------------------------------


def others_day(blobs: Blobs, now: datetime) -> float:
    """The chat service's last answer, if it is from today: what the rest of the avatar has
    spent beyond the library's figure."""
    rec = read_json(blobs, OTHERS_OBJECT)
    if not isinstance(rec, dict) or rec.get("day") != day_of(now):
        return 0.0
    try:
        return max(0.0, float(rec.get("usd", 0)))
    except (TypeError, ValueError):
        return 0.0


class Teller:
    """Tells the chat service what a call cost and keeps its answer. Never in the call's way:
    each report runs on its own thread, and a failure is one log line."""

    def __init__(
        self,
        post: Callable[[dict[str, Any]], Any],
        where: str,
        blobs: Blobs,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.post, self.where, self.blobs, self.clock = post, where, blobs, clock
        self._looked: datetime | None = None

    def tell(self, session: str = "", usd: float | None = None) -> threading.Thread | None:
        """Report a finished call, or with no arguments only ask for the others' spending (at
        most once in `LOOK_EVERY`)."""
        if usd is None:
            at = self.clock()
            if self._looked is not None and at - self._looked < LOOK_EVERY:
                return None
            self._looked = at
        worker = threading.Thread(target=self.now, args=(session, usd), daemon=True)
        worker.start()
        return worker

    def now(self, session: str = "", usd: float | None = None) -> bool:
        args: dict[str, Any] = {"where": self.where}
        if session and usd is not None:
            args |= {"session": session, "usd": usd}
        try:
            resp = self.post({"name": NAME, "args": args})
            if resp.status_code != 200:
                raise RuntimeError(f"status {resp.status_code}")
            others = float(resp.json()["others"])
        except Exception as exc:  # noqa: BLE001 - the last answer stays in place
            print(f"purse ({self.where}) -> not told: {type(exc).__name__}")
            return False
        at = self.clock()
        rec = {"day": day_of(at), "usd": round(max(0.0, others), 6), "ts": at.isoformat()}
        self.blobs.put(OTHERS_OBJECT, json.dumps(rec).encode())
        print(f"purse ({self.where}) -> told")
        return True
