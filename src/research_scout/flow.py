"""The flow in numbers, and whether it has stopped.

The scout reads, the triage model scores, the vetter reads a few, a few of those are sent to
the owner, and he rates some of them. Every one of those steps can report success while nothing
comes out of the far end. This module counts what passed each step, over the last day and the
last seven, and says when nothing was sent, with the reason as far as the records show it.

Three things use it. The digest and the chat brief show the counts (`lines`), so a day with
nothing sent is the first thing he reads; under them stands how the avatar's own forecasts of
his ratings have done (tailwag.py) and last week's scoreboard (scoreboard.py). The audit turns
silence into a problem, which is pushed once when it appears (`silence`):

* nothing was sent to him in the last day, and
* nothing was sent to him and nothing was posted in public for three days, and
* the notebook is on, the owner has not stopped it, and nothing was posted there for three days.

Everything is read from the library. A delivery run that sends nothing leaves no trace there,
so the delivery job keeps its own short account of its runs in the bucket and the scout job
copies it into a cursor before the audit (job.py). That account is what gives the reason:
nothing was waiting, every run fell in quiet hours, every send failed, the job did not run.

A silence is called a problem only where something is expected to go out (`delivery_on`):
the settings say that delivery is switched on, or the delivery job itself ran with delivery on
in the last day. And not on the first day this is looked at, when "the last day" may be older
than the deployment.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from .allowance import line as allowance_line
from .clock import parse_ts, utc_iso
from .errtext import plain
from .goal import line as goal_line
from .library import Library, on_trial
from .scoreboard import line as scoreboard_line
from .shares import line as shares_line
from .tailwag import line as forecast_line
from .taste import line as taste_line

DAY = timedelta(days=1)
WEEK = timedelta(days=7)
QUIET_AFTER = timedelta(days=1)  # nothing sent to him for this long is a problem
SILENT_AFTER = timedelta(days=3)  # nothing sent and nothing posted for this long is another
# The scout job, and so the audit, runs once a day at about the same time. With this much
# slack "a day" is the next daily run and "three days" the third, not the one after.
SLACK = timedelta(hours=1)
DELIVERY_CURSOR = "flow:delivery"  # the delivery job's recent runs, as JSON (job.py fills it)
NOTEBOOK_CURSOR = "flow:notebook_on_since"  # set by the notebook job; empty while it is off
WATCH_CURSOR = "flow:watching_since"  # when the scout job first looked for silence
MAX_REPORTS = 12  # runs kept in the delivery job's account: four days at three runs a day
_TEXT = 160  # longest reason or error kept from a run

NOTHING_WAITING = "nothing was waiting to be sent"
_NOTHING_TO_SEND = frozenset(
    {
        "nothing vetted is waiting",  # delivery.plan
        "nothing new for the feed",  # feed.run_feed
        "today's feed already went out",  # feed.not_due
        "the feed is off",
        "",
    }
)


# ---- the counts --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Counts:
    """What passed each step in a stretch of time. Every number counts items once."""

    read: int  # seen by the scout for the first time
    triaged: int  # scored by the triage model
    vetted: int  # read by the vetter, a second look at a held item included
    finds: int  # sent to him as finds
    cards: int  # shown to him in the quiet feed
    sent: int  # either of the two
    rated: int  # rated by him
    useful: int  # of those, rated useful (his latest rating of each)


def _judged(lib: Library, judge: str, since: str, until: str) -> set[str]:
    """Items this judge judged in the stretch. A model on trial does not count."""
    return {
        r["item_id"]
        for r in lib.db.execute(
            "SELECT item_id, payload FROM judgements WHERE judge = ? AND created_at >= ? "
            "AND created_at < ?",
            (judge, since, until),
        )
        if not on_trial(r["payload"])
    }


def counts(lib: Library, since: datetime, until: datetime) -> Counts:
    a, b = utc_iso(since), utc_iso(until)
    q = lib.db.execute
    read = q(
        "SELECT COUNT(*) FROM items WHERE first_seen >= ? AND first_seen < ?", (a, b)
    ).fetchone()[0]
    finds = {
        r[0]
        for r in q(
            "SELECT DISTINCT item_id FROM deliveries WHERE event = 'sent' AND ts >= ? AND ts < ?",
            (a, b),
        )
    }
    cards = {
        r[0]
        for r in q(
            "SELECT DISTINCT item_id FROM feed_cards WHERE state = 'sent' AND ts >= ? AND ts < ?",
            (a, b),
        )
    }
    rating: dict[str, str] = {}
    for r in q("SELECT item_id, kind FROM feedback WHERE ts >= ? AND ts < ? ORDER BY id", (a, b)):
        rating[r["item_id"]] = r["kind"]
    return Counts(
        read=int(read),
        triaged=len(_judged(lib, "triage", a, b)),
        vetted=len(_judged(lib, "vet", a, b)),
        finds=len(finds),
        cards=len(cards),
        sent=len(finds | cards),
        rated=len(rating),
        useful=sum(kind == "useful" for kind in rating.values()),
    )


def count_line(label: str, c: Counts) -> str:
    return (
        f"{label}: read {c.read:,}, triaged {c.triaged:,}, vetted {c.vetted:,}, "
        f"sent {c.sent:,}, rated {c.rated:,}, useful {c.useful:,}."
    )


# ---- the delivery job's own account of its runs ------------------------------------------------


def _said(value: object) -> str:
    """A reason or an error as it is kept and shown: without any address (an address can be a
    secret: errtext.py), on one line, and cut short. Used on the way into the account and again
    on the way out, because the account is a file in a bucket and may hold anything."""
    return plain(str(value), _TEXT)


def report_of(result: dict[str, Any], now: datetime) -> dict[str, Any]:
    """One run of the delivery job, as it goes into its account: counts and reasons only.
    `result` is what the run returned (job.run_delivery_job), or {"error": ...} when it died."""
    out: dict[str, Any] = {"ts": utc_iso(now)}
    if result.get("enabled") is False:
        return out | {"enabled": False}
    if result.get("error"):
        return out | {"error": _said(result["error"])}
    out["sent"] = len(result.get("sent") or [])
    out["failed"] = len(result.get("failed") or [])
    if result.get("why"):
        out["why"] = _said(result["why"])
    feed = result.get("feed")
    if isinstance(feed, dict):
        out["feed"] = {"sent": int(feed.get("sent") or 0)}
        for key in ("why", "error"):
            if feed.get(key):
                out["feed"][key] = _said(feed[key])
    return out


def _runs(
    account: str, extra: dict[str, Any] | None = None
) -> list[tuple[datetime, dict[str, Any]]]:
    """The runs in an account, oldest first, each with its time. Anything that is not a run
    with a time is left out, so a damaged account reads as a shorter one."""
    try:
        runs = json.loads(account) if account.strip() else []
    except ValueError:
        runs = []
    if not isinstance(runs, list):
        runs = []
    if extra is not None:
        runs.append(extra)
    out = []
    for r in runs:
        at = parse_ts(r.get("ts")) if isinstance(r, dict) else None
        if at is not None:
            out.append((at, r))
    return sorted(out, key=lambda pair: pair[0])


def add_report(account: str, report: dict[str, Any]) -> str:
    """The account with one more run, as JSON. Only the last MAX_REPORTS runs are kept."""
    return json.dumps([r for _, r in _runs(account, report)[-MAX_REPORTS:]], sort_keys=True)


def reports(lib: Library, since: datetime | None = None) -> list[tuple[datetime, dict[str, Any]]]:
    """The delivery job's runs on record in the library, oldest first, each with its time."""
    return [
        (at, r)
        for at, r in _runs(lib.get_cursor(DELIVERY_CURSOR) or "")
        if since is None or at >= since
    ]


def remember_reports(lib: Library, account: str) -> None:
    """Copy the delivery job's account from the bucket into the library, for the audit and
    the digest of this run (the scout job calls this before either is written)."""
    lib.set_cursor(
        DELIVERY_CURSOR, json.dumps([r for _, r in _runs(account)][-MAX_REPORTS:], sort_keys=True)
    )


def watch(lib: Library, now: datetime) -> None:
    """Note when silence was first looked for, once. Until a day has passed since then, a
    day with nothing sent is not called a problem."""
    if lib.get_cursor(WATCH_CURSOR) is None:
        lib.set_cursor(WATCH_CURSOR, utc_iso(now))


def _n(value: object) -> int:
    """A count from the account, or 0 for anything that is not one (the account is a file in
    a bucket, and reading it must never fail a run)."""
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def cause(runs: list[dict[str, Any]]) -> str | None:
    """Why nothing was sent, from the delivery job's runs of that time: one of a few fixed
    phrases, because it goes into a problem that is pushed once and must read the same from
    one day to the next. None when the job left no run to go by.

    Called only when nothing is known to have been sent. A run that tried a send then says
    that every try failed or was not confirmed: the job counts a send that timed out with its
    failures, though it may have arrived."""
    if not runs:
        return None
    ran = [r for r in runs if r.get("enabled") is not False]
    if not ran:
        return "delivery is switched off"
    if all(r.get("error") for r in ran):
        return "the delivery job failed"
    if any(_n(r.get("failed")) for r in ran):
        return "every send failed or was not confirmed"
    feeds = [r["feed"] for r in ran if isinstance(r.get("feed"), dict)]
    if any(f.get("error") for f in feeds):
        return "the quiet feed failed"
    whys = {str(r.get("why") or "") for r in ran if not r.get("error")}
    if whys == {"quiet hours"}:
        return "every delivery run fell in quiet hours"
    if whys and all(w.startswith("daily limit reached") for w in whys):
        return "the daily limit was already used up"
    feed_whys = {str(f.get("why") or "") for f in feeds}
    feed_whys = {w for w in feed_whys if not w.startswith("before ")}  # too early in the day
    if whys <= _NOTHING_TO_SEND and feed_whys <= _NOTHING_TO_SEND:
        return NOTHING_WAITING
    return "the delivery job ran and sent nothing"


# ---- for the digest and the brief --------------------------------------------------------------


def lines(lib: Library, now: datetime) -> list[str]:
    """The counts for the last day and the last seven, and a plain line when the last day
    sent nothing. A statement, not an alarm: the audit decides what is a problem."""
    day = counts(lib, now - DAY, now)
    out = [
        "## In numbers",
        "",
        "- " + count_line("Last day", day),
        "- " + count_line("Last 7 days", counts(lib, now - WEEK, now)),
    ]
    if day.sent == 0:
        why = cause([r for at, r in reports(lib, now - DAY) if at <= now])
        out.append("- Nothing was sent to you in the last day" + (f": {why}." if why else "."))
    # How its own forecasts of his ratings have done against the base rate (tailwag.py).
    if forecasts := forecast_line(lib):
        out.append(f"- {forecasts}")
    # A second forecaster, replayed on the same cards (taste.py).
    if trial := taste_line(lib):
        out.append(f"- {trial}")
    # What each lane did with the slots of his attention it took, last week (scoreboard.py).
    if board := scoreboard_line(lib, now):
        out.append(f"- {board}")
    # What the lanes' records then did to the order of the feed (shares.py).
    if weights := shares_line(lib, now):
        out.append(f"- {weights}")
    # What his useful ratings earned it in dollars, and the looks that has paid for
    # (allowance.py).
    if dollars := allowance_line(lib, now):
        out.append(f"- {dollars}")
    # The goal it set itself for the week, and how last week's ended (goal.py).
    if aim := goal_line(lib, now):
        out.append(f"- {aim}")
    # What it did without asking, and which kinds of proposal may go in that way (trust.py).
    if alone := alone_line(lib, now):
        out.append(f"- {alone}")
    return [*out, ""]


def alone_line(lib: Library, now: datetime) -> str | None:
    """One line on acting without asking, and only when there is something to say: a change
    made alone in the last week, or a kind that is unlocked. The rows are trust.py's. The
    line is made here because that module is built on the proposer, which the digest must
    not need."""
    rows = {str(r["kind"]): r for r in lib.db.execute("SELECT * FROM trust_standing ORDER BY id")}
    week = [
        r
        for r in lib.db.execute("SELECT * FROM trust_decisions WHERE outcome = 'alone'")
        if (parse_ts(r["decided_at"]) or now) > now - WEEK
    ]
    unlocked = sorted(k for k, r in rows.items() if r["unlocked"] and r["eligible"])
    earned = sorted(k for k, r in rows.items() if r["unlocked"] and not r["eligible"])
    if not week and not unlocked and not earned:
        return None
    parts = []
    if week:
        undone = sum(1 for r in week if r["undone_at"])
        changes = "1 setting change" if len(week) == 1 else f"{len(week)} setting changes"
        parts.append(f"{changes} made without asking in the last 7 days, {undone} undone")
    if unlocked:
        parts.append(f"unlocked: {', '.join(unlocked)}")
    if earned:
        parts.append(f"record enough, not on your list: {', '.join(earned)}")
    return "Acting without asking: " + "; ".join(parts) + " (/score has the record)."


# ---- for the audit -----------------------------------------------------------------------------


@dataclass
class Silence:
    """What the audit says about the flow: its lines, and the problems among them."""

    lines: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


def _latest(lib: Library, sql: str) -> datetime | None:
    row = lib.db.execute(sql).fetchone()
    return parse_ts(row[0]) if row and row[0] else None


def _ago(now: datetime, then: datetime | None) -> str:
    if then is None:
        return "never"
    hours = round(max(0.0, (now - then).total_seconds() / 3600))
    if hours < 1:
        return "under an hour ago"
    if hours < 48:
        return f"{hours} hour{'s' if hours != 1 else ''} ago"
    return f"{round(hours / 24)} days ago"


def _run_line(now: datetime, at: datetime, r: dict[str, Any]) -> str:
    if r.get("enabled") is False:
        return f"  - {_ago(now, at)}: delivery is switched off"
    if r.get("error"):
        return f"  - {_ago(now, at)}: failed: {_said(r['error'])}"
    line = f"  - {_ago(now, at)}: sent {r.get('sent', 0)}, failed {r.get('failed', 0)}"
    if r.get("why"):
        line += f" ({_said(r['why'])})"
    feed = r.get("feed")
    if isinstance(feed, dict):
        line += f"; quiet feed: sent {feed.get('sent', 0)}"
        if feed.get("error"):
            line += f", stopped by an error: {_said(feed['error'])}"
        elif feed.get("why"):
            line += f" ({_said(feed['why'])})"
    return line


def delivery_on(
    expected: bool | None,
    account: list[tuple[datetime, dict[str, Any]]],
    recent: list[tuple[datetime, dict[str, Any]]],
) -> bool | None:
    """Is anything expected to go out? True, False, or None when nothing says.

    `expected` is the settings as the caller read them, `account` the delivery job's runs on
    record and `recent` those of the last day. The job's own word comes first: a run of the
    last day that had delivery on means it is on, whatever the caller read. Then the settings.
    Where nobody read them, the last run on record decides, however old it is: a job that ran
    with delivery on and then stopped reporting is the stall this is here to catch."""
    if expected is True or any(r.get("enabled") is not False for _, r in recent):
        return True
    if expected is False:
        return False
    if account:
        return account[-1][1].get("enabled") is not False
    return None


def _notebook_silent(lib: Library, now: datetime, last: datetime | None) -> bool:
    """Is the notebook on and not stopped, with no post for three days? From 2026-12-19 to 12-22
    it ran every hour, reported success and posted nothing, and nothing said so."""
    since = parse_ts(lib.get_cursor(NOTEBOOK_CURSOR) or "")
    if since is None:
        return False
    row = lib.db.execute(
        "SELECT event FROM notebook_events WHERE event IN ('stop','resume') ORDER BY id DESC LIMIT 1"
    ).fetchone()
    if row is not None and row["event"] == "stop":
        return False
    return now - max(since, last or since) >= SILENT_AFTER - SLACK


def silence(lib: Library, now: datetime, *, expected: bool | None = None) -> Silence:
    """The flow for the audit. `expected` is whether delivery is switched on, as far as the
    caller knows (the scout job reads the delivery settings; None when nobody said)."""
    out = Silence()
    day = counts(lib, now - DAY, now)
    out.lines += [
        "- " + count_line("Last day", day),
        "- " + count_line("Last 7 days", counts(lib, now - WEEK, now)),
    ]
    last_find = _latest(lib, "SELECT MAX(ts) FROM deliveries WHERE event = 'sent'")
    last_card = _latest(lib, "SELECT MAX(ts) FROM feed_cards WHERE state = 'sent'")
    out.lines.append(
        f"- Last find sent to you: {_ago(now, last_find)}. "
        f"Last quiet-feed card: {_ago(now, last_card)}."
    )
    posts = [
        _latest(lib, "SELECT MAX(ts) FROM notebook_events WHERE event = 'posted'"),
        _latest(lib, "SELECT MAX(created_at) FROM moltbook_posts WHERE status = 'posted'"),
        _latest(lib, "SELECT MAX(created_at) FROM moltbook_replies WHERE status = 'posted'"),
    ]
    last_post = max((p for p in posts if p is not None), default=None)
    out.lines.append(f"- Last public post (notebook or Moltbook): {_ago(now, last_post)}.")

    if _notebook_silent(lib, now, posts[0]):
        out.flags.append("Nothing was posted on Bluesky for three days.")

    account = [(at, r) for at, r in reports(lib) if at <= now]
    recent = [(at, r) for at, r in account if at >= now - DAY]
    if recent:
        out.lines.append(f"- The delivery job reported {len(recent)} run(s) in the last day:")
        out.lines += [_run_line(now, at, r) for at, r in recent]
    elif account:
        out.lines.append(
            "- The delivery job did not report in the last day. Its last run on record was "
            f"{_ago(now, account[-1][0])}."
        )
    else:
        out.lines.append("- The delivery job has never reported a run.")

    since = parse_ts(lib.get_cursor(WATCH_CURSOR) or "")
    watched = (now - since) if since is not None else timedelta(0)
    on = delivery_on(expected, account, recent)
    if on is None:
        out.lines.append(
            "- Nothing says that delivery is switched on here, so silence is not counted as a "
            "problem."
        )
        return out
    if on is False:
        out.lines.append(
            "- Delivery is switched off, so nothing is sent to you and silence is not counted "
            "as a problem."
        )
        return out
    sent_last = max((t for t in (last_find, last_card) if t is not None), default=None)
    if day.sent == 0 and watched < QUIET_AFTER - SLACK:
        out.lines.append(
            "- Nothing was sent in the last day. This is the first day the audit looks, so it "
            "is not yet counted as a problem."
        )
    elif day.sent == 0:
        why = cause([r for _, r in recent]) or "the delivery job did not report in"
        out.flags.append(f"Nothing was sent to you in the last day: {why}.")
    quiet_for = SILENT_AFTER - SLACK
    if (
        watched >= quiet_for
        and (sent_last is None or now - sent_last >= quiet_for)
        and (last_post is None or now - last_post >= quiet_for)
    ):
        out.flags.append("Nothing was sent to you or posted in public for three days.")
    return out
