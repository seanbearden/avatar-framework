"""The few ways this package writes, reads and cuts time, in one place.

Every timestamp in the library is UTC in ISO 8601, so that comparing two as text is comparing
them in time. Days for budgets and daily limits start at midnight Eastern (`ET`). the owner's own
clock is not here, because this file is in the public copy: a module that needs it (his
evenings, times he is shown) defines it.

The agents that run alone on the owner's devices (pi_agent.py, box_agent.py, net_agent.py,
reader_agent.py) may not import this: each is shipped as a single file.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")


def utc_iso(t: datetime) -> str:
    """The time as the library stores it."""
    return t.astimezone(UTC).isoformat()


def parse_ts(ts: object) -> datetime | None:
    """A stored or received timestamp as an aware time, or None if it is not one. One without
    an offset is UTC."""
    try:
        t = datetime.fromisoformat(str(ts))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def day_start(now: datetime) -> datetime:
    """Midnight Eastern of the day `now` falls in."""
    return now.astimezone(ET).replace(hour=0, minute=0, second=0, microsecond=0)


def since_last_report(last: str | None, now: datetime, hour: int) -> str:
    """Where a report that goes out once a day after `hour` Eastern begins: just after the
    last one (`last`, its stored time) when that was yesterday's, else at yesterday's hour,
    because a day without a report had nothing to tell by then. So an evening is never lost."""
    yesterday = day_start(day_start(now) - timedelta(hours=12)).replace(hour=hour)
    if last and (at := datetime.fromisoformat(last)) >= yesterday:
        return utc_iso(at + timedelta(microseconds=1))  # its own run's events have its time
    return utc_iso(yesterday)


def day_and_month(now: datetime) -> tuple[datetime, datetime]:
    """The starts, Eastern, of the day and of the month `now` falls in: what caps count from."""
    day = day_start(now)
    return day, day.replace(day=1)


def week_span(week: str) -> str:
    """A week named by its first day, in words: "Mon Dec 21 to Sun Dec 27"."""
    first = date.fromisoformat(week)
    last = first + timedelta(days=6)
    return f"{first:%a %b} {first.day} to {last:%a %b} {last.day}"
