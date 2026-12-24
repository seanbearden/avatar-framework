"""A lane that has had nothing for the owner in two weeks slows down to once a week.

The watch lanes ride along with every scout run, whether or not they ever bring anything. Here a
lane earns its daily run: as long as it had something for him (a push) in the last `QUIET_DAYS`
days it runs as before. After that it runs on `WEEKLY_DAY` only, and the first time it brings
something again it is back to its old pace the same day. Nothing is switched off, so a lane that
was only early is not lost, and the count starts on the first day the lane is seen here.

Only the lanes in `LANES` are paced. The lab and the chart forecasts are measurements that need
their regular readings, and the threat watch is there for the day it has something to say.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from typing import Any

from .clock import ET
from .library import Library

LANES = frozenset({"funding", "education", "community", "coauthors", "opportunities"})
QUIET_DAYS = 14
# Every run of this weekday, Eastern. Late in the week, because the community and coauthor lanes
# bring their week on or after a Monday (config/community.yaml, config/coauthors.yaml).
WEEKLY_DAY = 4  # Friday
CURSOR = "pace:"


def _since(lib: Library, lane: str, today: date) -> date:
    """The last day the lane had something for him, or the first day it was seen here."""
    try:
        return date.fromisoformat(json.loads(lib.get_cursor(CURSOR + lane) or "")["since"])
    except (ValueError, KeyError, TypeError):
        _keep(lib, lane, today)
        return today


def _keep(lib: Library, lane: str, day: date) -> None:
    lib.set_cursor(CURSOR + lane, json.dumps({"since": day.isoformat()}))


def resting(lib: Library, lane: str, now: datetime) -> str:
    """Why the lane sits this run out, or "" when it runs."""
    if lane not in LANES:
        return ""
    today = now.astimezone(ET).date()
    since = _since(lib, lane, today)
    if today - since < timedelta(days=QUIET_DAYS) or today.weekday() == WEEKLY_DAY:
        return ""
    return f"weekly for now: nothing for the owner since {since.isoformat()}"


def ran(lib: Library, lane: str, out: dict[str, Any], now: datetime) -> None:
    """Note that the lane had something for him this run."""
    if lane in LANES and out.get("push"):
        _keep(lib, lane, now.astimezone(ET).date())
