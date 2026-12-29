"""One goal a week, set from its weakest number.

The scoreboard says what each lane did with the slots it took (scoreboard.py). From the same
slots the avatar sets itself one goal for the running week: more cards that the owner rates useful,
in one lane, than that lane brings him in an average week. The lane is one of the two that
bring him the fewest. This module picks it, says what is done for it that week and nowhere
else, and says the Monday after whether the avatar got there. It calls no model.

The number
    A week is the scoreboard's week. The record is the last `window_weeks` weeks that have
    ended and have had their day of grace, counting those in which a card was shown: W of
    them. For a lane L, u(L) is the number of its cards shown in those weeks that he rated
    useful, so u(L) / W is what the lane brings him in an average week. A count of useful
    cards cannot be raised by showing fewer cards, which a rate per slot can.

The goal
    More than that average, in the running week: n(L) = floor(u(L) / W) + 1 cards of the lane,
    shown in that week, that he rates useful. For a lane that brings him less than one a week
    that is one card, and for a lane that brings him three and a half it is four.

    The first rule (`useful-weeks@1`) asked for one card in every case. In the first week it
    was live every lane with something in line had a card he rated useful by the week's
    fourth day, so that goal would have been met before anything was done for it, or was no
    goal at all.

Which lane
    The lanes are the problems of the interest file. A lane is open to the week's goal when
    it has something in line (a card waiting for the feed, or an item the vetter has not
    read), when its useful cards of the running week are still short of n(L), and when it
    was not the goal in the last `rest_weeks` weeks. A goal for a lane with nothing in line
    would be a sentence and no more, and the rest keeps one lane from holding the goal for
    good.

    The open lanes are put in order: fewest useful cards in the record first, then a draw.
    The first two are the week's pair, and a second draw makes one of them the goal. The
    other is its twin: nothing is done for it. Both draws are a hash of the week and the
    lanes' names, so no run can steer them and every run gets the same answer.

    The second draw is what makes "it got there" mean something. The lane with the lowest
    count is partly a lane that had bad luck, so it does better the week after whatever is
    done, and a goal that always took the lowest lane would look like it worked. The twin
    was picked by the same rule, has its own n, and is left alone. If the trying changes
    nothing, then in a week in which only one of the two gets there the draw has made that
    one the goal with chance one half, given everything before that week, whatever the two
    lanes' own chances are. `/score` counts those weeks.

The chance that is named
    With nothing done, say the lane's useful cards come at a rate of m a week, evenly through
    the week, so that a share f of a week brings a Poisson number of them with mean m * f.
    Before any record nothing is said about m beyond Jeffreys' prior for a rate, which is
    proportional to m ** -0.5. After u useful cards in W weeks that makes

        m ~ Gamma(shape u + 1/2, rate W),    with the mean (u + 1/2) / W.

    A goal is set when a share s of its week is gone and the lane has k useful cards of that
    week so far: one day of seven on a Monday. The number X still to come is Poisson with
    mean m * (1 - s), and with m as uncertain as above X is negative binomial:

        P(X = x) = G(a + x) / (G(a) * x!) * p ** a * (1 - p) ** x,
        a = u + 1/2,    p = W / (W + 1 - s),    G the gamma function.

    The chance named is that of the n - k cards the goal still needs, q = P(X >= n - k).
    Read it as a description of the record, named before anything is done. The lanes are
    not pulled toward one another: where a few lanes bring him many cards a week and others
    none, the average lane describes neither kind (docs/want.md has the comparison). It is
    off where his weeks differ more than a Poisson count does, and a little low for two more
    reasons: a card of the days gone that he rates later counts for the goal, and the lane
    has something in line today. The twins are the comparison that needs none of this.

What is done for the goal
    Two things, both bounded, both written down, both over once the lane has its n useful
    cards or the week ends.

    Looks. Of the extra looks by the vetter that his ratings earned (allowance.py), every
    other one goes to the goal's lane first, `looks` of them a week at most, counting from
    the look after the goal was set (`goal_looks`). They are paid from the same allowance.

    The last slot. In up to `slots` evening feeds of the week the feed's last slot (shares.py)
    shows one more card of the goal's lane: its best waiting card that is not in that feed
    already (`goal_slots`). The slot is the one that otherwise goes to the lane he has seen
    nothing from for the longest, so the feed gets no longer.

    Neither is taken from the twin: where the look or the slot would have gone to the twin's
    lane by the usual rule, it still does.

What he is told
    The closing message of the first feed after a goal is set says it, in one sentence, and
    the first feed after a goal is judged says how it ended. `/score` gives the goal, the
    record behind it, what was done so far, the twin, last week's outcome and the count over
    all goals. The digest has one line that names no lane. Cards say nothing about the goal.

What it cannot tell
    He knows the goal's lane, so a rating there may be kinder than one elsewhere: what the
    twins measure is the trying and the telling together. A look or a slot that goes to the
    goal comes out of what the other lanes would have had, the twin's own turn excepted. One
    goal a week is one coin toss a week at best, so it takes many weeks before the count says
    anything (docs/want.md has the simulation). And the number of weeks in which only one of
    the two got there is not fixed in advance, so the coin's percentage is a close guide, not
    an exact one. A goal that is met says nothing about what its cards pushed out: the
    scoreboard charges the lane for every slot, the goal's included. A lane with nothing in
    line gets no goal, though it is the weakest of all: nothing here can find it a card.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, tzinfo
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .clock import parse_ts, utc_iso
from .library import Library
from .scoreboard import Slot, lane_name, slots, week_of
from .shares import due

MODEL = "above-average@1"
PRIOR_CARDS = 0.5  # Jeffreys' prior for a rate: half a card in no time at all
WEEK = timedelta(days=7)
SET_DAYS = 3  # a goal is set up to this many days after the week's Sunday: by Wednesday
FRESH = timedelta(days=8)  # an outcome older than this is no longer told as last week's


class GoalConfig(BaseModel):
    """`goal:` in config/delivery.yaml."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    # How many weeks back a lane's record is counted.
    window_weeks: int = Field(default=8, ge=1, le=52)
    # What is done for the goal's lane in its week, at most: last slots of evening feeds...
    slots: int = Field(default=3, ge=0, le=7)
    # ...and looks by the vetter, every other one of those the allowance pays for.
    looks: int = Field(default=6, ge=0, le=60)
    # A lane that was the goal is not open to one again for this many weeks.
    rest_weeks: int = Field(default=2, ge=0, le=12)
    # Whether a draw between the two lowest lanes sets the goal and leaves the other alone.
    # Off, the goal is the lowest lane and nothing shows what a week brings without trying.
    twin: bool = True


def _span(tz: tzinfo, week: date) -> tuple[datetime, datetime]:
    """The week that starts on `week`, on his clock: its first moment and the first after."""
    last = week + WEEK
    return (
        datetime(week.year, week.month, week.day, tzinfo=tz),
        datetime(last.year, last.month, last.day, tzinfo=tz),
    )


# ---- the number and the choice ---------------------------------------------------------------


@dataclass(frozen=True)
class Standing:
    """A lane's record over the weeks counted."""

    lane: str
    weeks: int  # weeks in which he rated at least one of its cards useful
    useful: int  # its cards he rated useful
    shown: int  # its cards that were shown


def standings(
    shown: Sequence[Slot], lanes: Sequence[str], tz: tzinfo, last: date, window: int
) -> tuple[int, dict[str, Standing]]:
    """(W, the record of every lane in `lanes`) over the `window` weeks that end with the week
    starting on `last`. W counts the weeks in which any card was shown, of whatever lane: a
    week without cards says nothing about a lane."""
    first = last - WEEK * (window - 1)
    weeks: set[date] = set()
    hit: dict[str, set[date]] = {}
    useful: dict[str, int] = {}
    cards: dict[str, int] = {}
    for s in shown:
        week = week_of(s.at.astimezone(tz).date())
        if not first <= week <= last:
            continue
        weeks.add(week)
        cards[s.lane] = cards.get(s.lane, 0) + 1
        if s.useful:
            useful[s.lane] = useful.get(s.lane, 0) + 1
            hit.setdefault(s.lane, set()).add(week)
    return len(weeks), {
        lane: Standing(lane, len(hit.get(lane, ())), useful.get(lane, 0), cards.get(lane, 0))
        for lane in lanes
    }


def need(useful: int, weeks: int) -> int:
    """n above: the useful cards of a week that are more than the lane's average week."""
    return useful // max(1, weeks) + 1


def chance(useful: int, weeks: int, more: int, gone: float = 0.0) -> float:
    """q above: what a lane's record of `useful` cards in `weeks` weeks gives as the chance of
    at least `more` useful cards in the rest of a week, the share `gone` of it being over."""
    if more <= 0:
        return 1.0
    left = 1.0 - gone
    if left <= 0 or weeks <= 0:
        return 0.0
    a = useful + PRIOR_CARDS
    p = weeks / (weeks + left)
    log_p, log_rest = math.log(p), math.log1p(-p)
    fewer = sum(
        math.exp(
            math.lgamma(a + x) - math.lgamma(a) - math.lgamma(x + 1) + a * log_p + x * log_rest
        )
        for x in range(more)
    )
    return min(1.0, max(0.0, 1.0 - fewer))


def draw(*parts: str) -> int:
    """A number nobody chose: the same for the same words, and no use in guessing it."""
    return int.from_bytes(hashlib.sha256("\x1f".join(parts).encode()).digest()[:8], "big")


def order(week: str, record: Mapping[str, Standing], open_to: Collection[str]) -> list[str]:
    """The lanes a goal can be set for, the one with the lowest number first."""
    return sorted(
        open_to,
        key=lambda x: (record[x].useful, draw("order", week, x), x),
    )


def pick(
    week: str, record: Mapping[str, Standing], open_to: Collection[str], twin: bool = True
) -> tuple[str | None, str | None]:
    """(the goal's lane, its twin) for the week that starts on `week`. Without `twin`, or with
    one open lane, the first of the order and no twin. (None, None) when no lane is open."""
    line = order(week, record, open_to)
    if not line:
        return None, None
    if not twin or len(line) < 2:
        return line[0], None
    a, b = sorted(line[:2])  # by name: which of the two it is does not hang on their numbers
    if draw("goal", week, a, b) % 2:
        a, b = b, a
    return a, b


def coin(b: int, d: int) -> float:
    """The chance that a fair coin gives b or more heads in d tosses."""
    return sum(math.comb(d, k) for k in range(b, d + 1)) / (1 << d)


# ---- a goal on file --------------------------------------------------------------------------


@dataclass(frozen=True)
class Tally:
    """What a lane's cards of one week came to."""

    shown: int = 0
    rated: int = 0
    useful: int = 0


@dataclass(frozen=True)
class Goal:
    """A row of `weekly_goals`. `lane` is None for a week in which no goal could be set."""

    week: str
    lane: str | None
    twin: str | None
    why: str
    weeks: int
    useful: int  # the lane's useful cards in those weeks
    need: int  # the useful cards of its week that meet the goal
    had: int  # of those, the ones it had when the goal was set
    chance: float
    twin_useful: int
    twin_need: int
    twin_had: int
    twin_chance: float
    open_lanes: int
    idle: tuple[str, ...]
    slots_cap: int
    looks_cap: int
    starts_at: datetime
    ends_at: datetime
    set_at: datetime
    said: bool
    dropped_at: datetime | None
    judged_at: datetime | None
    mine: Tally  # the lane's cards of the week, as judged
    aimed: int
    looks: int
    met: bool
    theirs: Tally  # the twin's
    twin_met: bool
    told: bool


def _goal(r: Any) -> Goal:
    def n(key: str) -> int:
        return int(r[key] or 0)

    never = datetime.min.replace(tzinfo=UTC)
    return Goal(
        week=str(r["week"]),
        lane=None if r["lane"] is None else str(r["lane"]),
        twin=None if r["twin"] is None else str(r["twin"]),
        why=str(r["why"]),
        weeks=n("weeks"),
        useful=n("useful"),
        need=n("need") or 1,  # a row of the first rule, which asked for one card
        had=n("had"),
        chance=float(r["chance"] or 0.0),
        twin_useful=n("twin_useful"),
        twin_need=n("twin_need") or 1,
        twin_had=n("twin_had"),
        twin_chance=float(r["twin_chance"] or 0.0),
        open_lanes=n("open_lanes"),
        idle=tuple(str(x) for x in json.loads(r["idle"] or "[]")),
        slots_cap=n("slots_cap"),
        looks_cap=n("looks_cap"),
        starts_at=parse_ts(r["starts_at"]) or never,
        ends_at=parse_ts(r["ends_at"]) or never,
        set_at=parse_ts(r["set_at"]) or never,
        said=r["said_at"] is not None,
        dropped_at=parse_ts(r["dropped_at"]) if r["dropped_at"] is not None else None,
        judged_at=parse_ts(r["judged_at"]) if r["judged_at"] is not None else None,
        mine=Tally(n("shown"), n("rated"), n("got")),
        aimed=n("aimed"),
        looks=n("looks"),
        met=bool(r["met"]),
        theirs=Tally(n("twin_shown"), n("twin_rated"), n("twin_got")),
        twin_met=bool(r["twin_met"]),
        told=r["told_at"] is not None,
    )


def on_file(lib: Library, week: str | None = None) -> Goal | None:
    """The row of `week`, or the newest row."""
    if week is None:
        row = lib.db.execute("SELECT * FROM weekly_goals ORDER BY week DESC LIMIT 1").fetchone()
    else:
        row = lib.db.execute("SELECT * FROM weekly_goals WHERE week = ?", (week,)).fetchone()
    return None if row is None else _goal(row)


def running(lib: Library, now: datetime) -> Goal | None:
    """The goal whose week `now` falls in, from the moment it was set. None when that week
    has no goal, or its goal was dropped."""
    at = utc_iso(now)
    row = lib.db.execute(
        "SELECT * FROM weekly_goals WHERE lane IS NOT NULL AND dropped_at IS NULL "
        "AND set_at <= ? AND ends_at > ? ORDER BY week DESC LIMIT 1",
        (at, at),
    ).fetchone()
    return None if row is None else _goal(row)


def last_judged(lib: Library, now: datetime) -> Goal | None:
    """The newest goal that was judged, while that is news."""
    row = lib.db.execute(
        "SELECT * FROM weekly_goals WHERE lane IS NOT NULL AND judged_at <= ? "
        "AND dropped_at IS NULL ORDER BY week DESC LIMIT 1",
        (utc_iso(now),),
    ).fetchone()
    if row is None:
        return None
    g = _goal(row)
    return g if g.judged_at is not None and now - g.judged_at <= FRESH else None


def tally(shown: Sequence[Slot], lane: str | None, first: datetime, last: datetime) -> Tally:
    """A lane's cards shown from `first` up to, and not including, `last`."""
    mine = [s for s in shown if s.lane == lane and first <= s.at < last]
    return Tally(len(mine), sum(s.rated for s in mine), sum(s.useful for s in mine))


def slots_used(lib: Library, week: str) -> int:
    """Cards that came in through the goal's slot in the feeds of a week and went out. One
    whose send ended in doubt counts: it may have arrived."""
    row = lib.db.execute(
        "SELECT COUNT(*) AS n FROM goal_slots g WHERE g.week = ? AND EXISTS ("
        "SELECT 1 FROM feed_cards f WHERE f.item_id = g.item_id AND f.day = g.day "
        "AND f.state IN ('sent', 'unknown'))",
        (week,),
    ).fetchone()
    return int(row["n"])


def looks_made(lib: Library, week: str) -> int:
    row = lib.db.execute("SELECT COUNT(*) AS n FROM goal_looks WHERE week = ?", (week,)).fetchone()
    return int(row["n"])


# ---- setting and judging ---------------------------------------------------------------------


def make(
    lib: Library,
    cfg: GoalConfig,
    lanes: Sequence[str],
    in_line: Collection[str],
    tz: tzinfo,
    now: datetime,
) -> Goal | None:
    """Set the running week's goal, once. `lanes` are the problems of the interest file and
    `in_line` the lanes that have something waiting. Returns the row written, or None when
    nothing was: the week has its goal, it is still Sunday (the week before has not had its
    day of grace, and its Saturday cards are still being rated), or the days for setting one
    are over. A week in which no goal could be set gets a row that says why, and while those
    days last the next run tries again."""
    today = now.astimezone(tz).date()
    this = week_of(today)
    last = due(tz, now)
    if last != this - WEEK:
        return None
    before = on_file(lib, this.isoformat())
    late = (today - this).days > SET_DAYS
    if before is not None and (before.lane is not None or late):
        return None
    first, end = _span(tz, this)
    shown = slots(lib, now)
    weeks, record = standings(shown, lanes, tz, last, cfg.window_weeks)
    had = Counter(s.lane for s in shown if s.useful and first <= s.at < end)
    wanted = {x: need(record[x].useful, weeks) for x in lanes}
    since = (this - WEEK * cfg.rest_weeks).isoformat()
    resting = {
        str(r["lane"])
        for r in lib.db.execute(
            "SELECT lane FROM weekly_goals WHERE lane IS NOT NULL AND week >= ? AND week < ?",
            (since, this.isoformat()),
        )
    }
    idle = sorted(x for x in lanes if x not in in_line)
    open_to = [x for x in lanes if x in in_line and had[x] < wanted[x] and x not in resting]
    lane: str | None = None
    twin: str | None = None
    if late:
        why = "the week was more than half over before a scout run could set one"
    elif not lanes:
        why = "the interest file names no problem"
    elif not weeks:
        why = "no card has been shown in the weeks it counts, so there is no number yet"
    elif not open_to:
        why = (
            "no lane is open to one: each has nothing in line, is past its average week "
            "already, or had the goal in the last weeks"
        )
    else:
        why = ""
        lane, twin = pick(this.isoformat(), record, open_to, cfg.twin)
    gone = (today - this).days / 7  # the days of the week whose evening feed is behind it

    def numbers(x: str | None) -> tuple[int | None, int | None, int | None, int | None, Any]:
        if x is None:
            return None, None, None, None, None
        s = record[x]
        named = chance(s.useful, weeks, wanted[x] - had[x], gone)
        return s.weeks, s.useful, wanted[x], had[x], round(named, 4)

    with lib.db:
        lib.db.execute(
            "DELETE FROM weekly_goals WHERE week = ? AND lane IS NULL", (this.isoformat(),)
        )
        cur = lib.db.execute(
            "INSERT INTO weekly_goals (week, lane, twin, why, weeks, hits, useful, need, had, "
            "chance, twin_hits, twin_useful, twin_need, twin_had, twin_chance, open_lanes, "
            "idle, slots_cap, looks_cap, starts_at, ends_at, set_at, model) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(week) DO NOTHING",
            (this.isoformat(), lane, twin, why, weeks)
            + numbers(lane)
            + numbers(twin)
            + (len(open_to), json.dumps(idle), cfg.slots, cfg.looks, utc_iso(first), utc_iso(end))
            + (utc_iso(now), MODEL),
        )
    return on_file(lib, this.isoformat()) if cur.rowcount else None


def judge(lib: Library, tz: tzinfo, now: datetime) -> list[Goal]:
    """Say how every goal ended whose week is over and has had its day of grace, once: by his
    ratings as they stand now, which is what the week's board is made from in the same run.
    Returns the goals judged, oldest first."""
    last = due(tz, now).isoformat()
    open_rows = [
        _goal(r)
        for r in lib.db.execute(
            "SELECT * FROM weekly_goals WHERE lane IS NOT NULL AND judged_at IS NULL "
            "AND dropped_at IS NULL AND week <= ? ORDER BY week",
            (last,),
        )
    ]
    if not open_rows:
        return []
    shown = slots(lib, now)
    judged = []
    for g in open_rows:
        mine = tally(shown, g.lane, g.starts_at, g.ends_at)
        theirs = tally(shown, g.twin, g.starts_at, g.ends_at) if g.twin is not None else Tally()
        with lib.db:
            cur = lib.db.execute(
                "UPDATE weekly_goals SET judged_at = ?, shown = ?, rated = ?, got = ?, "
                "aimed = ?, looks = ?, met = ?, twin_shown = ?, twin_rated = ?, twin_got = ?, "
                "twin_met = ? WHERE week = ? AND judged_at IS NULL AND dropped_at IS NULL",
                (utc_iso(now), mine.shown, mine.rated, mine.useful, slots_used(lib, g.week))
                + (looks_made(lib, g.week), int(mine.useful >= g.need), theirs.shown)
                + (theirs.rated, theirs.useful, int(theirs.useful >= g.twin_need), g.week),
            )
        if cur.rowcount and (saved := on_file(lib, g.week)) is not None:
            judged.append(saved)
    return judged


def drop(lib: Library, now: datetime) -> int:
    """The goal was switched off: nothing more is done for a goal that is still open, and it
    is left out of the count over all goals. Returns how many goals that ended."""
    with lib.db:
        cur = lib.db.execute(
            "UPDATE weekly_goals SET dropped_at = ? WHERE lane IS NOT NULL "
            "AND judged_at IS NULL AND dropped_at IS NULL",
            (utc_iso(now),),
        )
    return int(cur.rowcount or 0)


# ---- what is done for it ---------------------------------------------------------------------


@dataclass
class Aim:
    """The goal while something can still be done for it."""

    week: str
    lane: str
    twin: str | None
    slots_left: int  # evening feeds whose last slot it may still take
    looks_cap: int
    looks: int  # looks made for it so far
    looks_all: int  # every look the allowance paid for since the goal was set

    def look_due(self) -> bool:
        """Whether the next look is the goal's: every other one, the first one first."""
        return self.looks < self.looks_cap and 2 * self.looks <= self.looks_all


def aim(lib: Library, now: datetime) -> Aim | None:
    """The running goal, for the feed and for the looks. None when there is none, and from
    the moment he has rated as many cards of its lane useful this week as it asked for: it
    got there."""
    g = running(lib, now)
    if g is None or g.lane is None:
        return None
    if tally(slots(lib, now), g.lane, g.starts_at, g.ends_at).useful >= g.need:
        return None
    since = lib.db.execute("SELECT looked_at FROM earned_looks ORDER BY id")
    paid = sum(1 for r in since if (parse_ts(r["looked_at"]) or g.set_at) > g.set_at)
    return Aim(
        week=g.week,
        lane=g.lane,
        twin=g.twin,
        slots_left=max(0, g.slots_cap - slots_used(lib, g.week)),
        looks_cap=g.looks_cap,
        looks=looks_made(lib, g.week),
        looks_all=paid,
    )


def note_slots(
    lib: Library,
    *,
    day: str,
    week: str | None,
    cards: Sequence[tuple[str, str, int]],
    now: datetime,
) -> None:
    """Write down the cards that came into the feed of `day` through the goal's slot, each as
    (item, lane, place in the judges' line). A day's rows replace those of an earlier claim of
    the same day, so this is called for every feed, also with no such card."""
    with lib.db:
        lib.db.execute("DELETE FROM goal_slots WHERE day = ?", (day,))
        if week is not None:
            lib.db.executemany(
                "INSERT INTO goal_slots (week, day, item_id, lane, place, made_at) "
                "VALUES (?,?,?,?,?,?)",
                [(week, day, item_id, lane, place, utc_iso(now)) for item_id, lane, place in cards],
            )


def note_look(
    lib: Library,
    *,
    week: str,
    run_id: str,
    item_id: str,
    lane: str,
    verdict: str | None,
    now: datetime,
) -> None:
    """Write down a look that went to the goal's lane ahead of the looks' own rule."""
    with lib.db:
        lib.db.execute(
            "INSERT INTO goal_looks (week, looked_at, run_id, item_id, lane, verdict) "
            "VALUES (?,?,?,?,?,?)",
            (week, utc_iso(now), run_id, item_id, lane, verdict),
        )


# ---- what he reads ---------------------------------------------------------------------------


def _pct(p: float) -> str:
    n = round(100 * p)
    if n < 1:
        return "under 1%"
    if n > 99:
        return "over 99%"
    return f"about {n}%"


def _n(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _day(t: datetime, tz: tzinfo) -> str:
    at = t.astimezone(tz)
    return f"{at:%a %b} {at.day}"


def _week_words(week: str) -> str:
    first = date.fromisoformat(week)
    last = first + timedelta(days=6)
    return f"{first:%b} {first.day} to {last:%b} {last.day}"


def _seen_words(t: Tally, whose: str = "its") -> str:
    if not t.shown:
        return f"none of {whose} cards shown"
    return f"{whose} cards: {t.shown} shown, {t.rated} rated, {t.useful} useful"


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def _some(n: int, word: str) -> str:
    """What a goal asks for: "one card", "4 cards"."""
    return f"one {word}" if n == 1 else f"{n} {word}s"


def _last(weeks: int) -> str:
    """The weeks a record covers, in words."""
    return "the last week with cards" if weeks == 1 else f"the last {weeks} weeks with cards"


def _average(useful: int, weeks: int) -> str:
    """A lane's useful cards in an average week of its record."""
    return f"{useful / max(1, weeks):.1f}"


def say(lib: Library, now: datetime) -> list[str]:
    """What the closing message of a feed adds: how the last goal ended, once, and the goal
    of the running week, once. The lane is named: the feed goes to his own chat."""
    out: list[str] = []
    done = last_judged(lib, now)
    if done is not None and not done.told and done.lane is not None:
        end = "I got there" if done.met else "I did not get there"
        if done.need > 1:  # a goal of one card is met or not; of more, by how many
            end += f", with {done.mine.useful}"
        out.append(
            f"Last week's goal was {_some(done.need, 'item')} on {lane_name(done.lane)} "
            f"that you rate useful: {end}."
        )
    g = running(lib, now)
    if g is not None and not g.said and g.lane is not None:
        aim_ = (
            f"This week I am trying to find {_some(g.need, 'item')} on {lane_name(g.lane)} "
            "that you rate useful."
        )
        if g.need > 1:
            aim_ += f" An average week of it brings you {_average(g.useful, g.weeks)}."
        out.append(aim_)
    return out


def said(lib: Library, now: datetime) -> None:
    """The closing message with `say`'s sentences went out."""
    done, g = last_judged(lib, now), running(lib, now)
    with lib.db:
        if done is not None and not done.told:
            lib.db.execute(
                "UPDATE weekly_goals SET told_at = ? WHERE week = ?", (utc_iso(now), done.week)
            )
        if g is not None and not g.said:
            lib.db.execute(
                "UPDATE weekly_goals SET said_at = ? WHERE week = ?", (utc_iso(now), g.week)
            )


@dataclass(frozen=True)
class Count:
    """Every goal that has been judged, and of those the ones that had a twin."""

    goals: int
    met: int
    pairs: int
    pair_met: int  # goals with a twin that were met
    twin_met: int  # their twins that got there with nothing done
    said: float  # what the records gave for those goals, added up
    twin_said: float  # and for their twins
    only_goal: int  # weeks in which the goal's lane got there and its twin did not
    only_twin: int  # and the other way round


def count(lib: Library) -> Count:
    rows = [
        _goal(r)
        for r in lib.db.execute(
            "SELECT * FROM weekly_goals WHERE lane IS NOT NULL AND judged_at IS NOT NULL "
            "AND dropped_at IS NULL ORDER BY week"
        )
    ]
    pairs = [g for g in rows if g.twin is not None]
    return Count(
        goals=len(rows),
        met=sum(g.met for g in rows),
        pairs=len(pairs),
        pair_met=sum(g.met for g in pairs),
        twin_met=sum(g.twin_met for g in pairs),
        said=sum(g.chance for g in pairs),
        twin_said=sum(g.twin_chance for g in pairs),
        only_goal=sum(g.met and not g.twin_met for g in pairs),
        only_twin=sum(g.twin_met and not g.met for g in pairs),
    )


def _running_words(lib: Library, g: Goal, tz: tzinfo, now: datetime) -> list[str]:
    assert g.lane is not None
    if g.open_lanes < 2:
        among = "It is the only lane a goal could be set for"
    elif g.twin is None:
        among = f"That is the lowest of the {g.open_lanes} lanes a goal could be set for"
    elif g.open_lanes == 2:
        among = "It and its twin are the two lanes a goal could be set for"
    else:
        among = (
            f"That is one of the two lowest among the {g.open_lanes} lanes a goal could be set for"
        )
    if g.useful:
        record = (
            f"more than the {_average(g.useful, g.weeks)} it brings you in an average week "
            f"({_n(g.useful, 'useful card')} in {_last(g.weeks)})"
        )
    else:
        record = f"it brought you none in {_last(g.weeks)}"
    had = f" It had {g.had} of them when the goal was set." if g.had else ""
    lines = [
        f"This week's goal, set {_day(g.set_at, tz)}",
        f"{_cap(_some(g.need, 'card'))} on {lane_name(g.lane)} that you rate useful: {record}."
        f"{had} {among}. By that record it gets there {_pct(g.chance)} of the time with "
        "nothing done for it.",
        "What is done for it: every other extra look by the vetter goes to this lane first, "
        f"up to {g.looks_cap} this week, and the last card of up to "
        f"{_n(g.slots_cap, 'evening feed')} is one more of its waiting cards. Both stop once "
        f"you have rated {_some(g.need, 'card')} of it useful.",
    ]
    mine = tally(slots(lib, now), g.lane, g.starts_at, g.ends_at)
    so_far = (
        f"So far: {_n(looks_made(lib, g.week), 'look')} for it and "
        f"{_n(slots_used(lib, g.week), 'card')} through the last slot. "
        f"{_cap(_seen_words(mine))}."
    )
    if mine.useful >= g.need:
        so_far += " It got there, so nothing more is done for it this week."
    lines.append(so_far)
    if g.twin is not None:
        lines.append(
            f"Its twin, with nothing done for it: {lane_name(g.twin)}, which needs "
            f"{_some(g.twin_need, 'card')} ({_average(g.twin_useful, g.weeks)} in an average "
            f"week, {_pct(g.twin_chance)}). A draw decided which of the two is the goal, so "
            "the twin shows what a week brings without the trying."
        )
    if g.idle:
        names = ", ".join(lane_name(x) for x in g.idle)
        lines.append(f"No goal could be set for {names}: nothing of theirs was in line.")
    return lines


def _judged_words(g: Goal) -> list[str]:
    assert g.lane is not None

    def asked(n: int) -> str:
        return "" if n == 1 else f", where {n} useful cards were asked for"

    end = "got there" if g.met else "did not get there"
    seen = _seen_words(g.mine)
    through = f" ({g.aimed} through the goal's slot)" if g.aimed else ""
    lines = [
        f"The goal of {_week_words(g.week)}",
        f"{lane_name(g.lane)}: {end}{asked(g.need)}. {_cap(seen)}{through}; "
        f"{_n(g.looks, 'look')} made for it. Its record had said {_pct(g.chance)}.",
    ]
    if g.twin is not None:
        twin_end = "got there" if g.twin_met else "did not get there"
        lines.append(
            f"Its twin {lane_name(g.twin)}, with nothing done for it: {twin_end}"
            f"{asked(g.twin_need)} ({_seen_words(g.theirs)}). Its record had said "
            f"{_pct(g.twin_chance)}."
        )
    return lines


def _count_words(c: Count) -> list[str]:
    if not c.goals:
        return []
    lines = ["Goals so far", f"{c.met} of {_n(c.goals, 'goal')} met."]
    if not c.pairs:
        return lines
    lines[-1] += (
        f" Of the {c.pairs} that had a twin, {c.pair_met} met, and {c.twin_met} of the twins "
        f"got there with nothing done. By their records alone, {c.said:.1f} and "
        f"{c.twin_said:.1f} were to be expected."
    )
    d = c.only_goal + c.only_twin
    if not d:
        lines.append(
            "In no week yet did only one of the two get there, so nothing so far tells the "
            "trying from luck."
        )
    else:
        lines.append(
            f"In {_n(d, 'week')} only one of the two got there, and in {c.only_goal} of them "
            "it was the goal's lane. If the trying changed nothing, each such week would be "
            f"a coin toss, and a fair coin gives {c.only_goal} or more of {d} "
            f"{_pct(coin(c.only_goal, d))} of the time."
        )
    return lines


def text(lib: Library, tz: tzinfo, now: datetime) -> str:
    """The part of `/score` about the goal: the running week's, the one that waits for its
    count, how the last one ended, and the count over all of them. "" before the first."""
    parts: list[list[str]] = []
    this = week_of(now.astimezone(tz).date()).isoformat()
    g = on_file(lib, this)
    if g is not None and g.lane is not None and g.dropped_at is None:
        parts.append(_running_words(lib, g, tz, now))
    elif g is not None and g.dropped_at is not None:
        parts.append(
            ["This week's goal", f"Dropped {_day(g.dropped_at, tz)}: the goal was switched off."]
        )
    elif g is not None:
        parts.append(["This week's goal", f"None: {g.why}."])
    for r in lib.db.execute(
        "SELECT * FROM weekly_goals WHERE lane IS NOT NULL AND judged_at IS NULL "
        "AND dropped_at IS NULL AND week < ? ORDER BY week",
        (this,),
    ):
        waits = _goal(r)
        assert waits.lane is not None
        parts.append(
            [
                f"The goal of {_week_words(waits.week)}",
                f"{lane_name(waits.lane)}: counted by the first scout run from Monday on, "
                "once Saturday's cards have had a day to be rated.",
            ]
        )
    done = last_judged(lib, now)
    if done is not None:
        parts.append(_judged_words(done))
    if tail := _count_words(count(lib)):
        parts.append(tail)
    return "\n\n".join("\n".join(p) for p in parts)


def line(lib: Library, now: datetime) -> str | None:
    """One line for the digest and /status. It names no lane. None when there is neither a
    running goal nor a fresh outcome."""
    parts: list[str] = []
    g = running(lib, now)
    if g is not None and g.lane is not None:
        mine = tally(slots(lib, now), g.lane, g.starts_at, g.ends_at)
        where = "one of the two weakest lanes" if g.twin is not None else "the weakest lane"
        seen = _seen_words(mine, "that lane's")
        parts.append(
            f"Goal of the week: {_some(g.need, 'card')} you rate useful in {where}; so far {seen}."
        )
    done = last_judged(lib, now)
    if done is not None:
        parts.append(f"Last week's goal was {'met' if done.met else 'missed'}.")
    if not parts:
        return None
    return " ".join(parts) + " (/score has the lanes.)"


def run(
    lib: Library,
    cfg: GoalConfig,
    lanes: Sequence[str],
    in_line: Collection[str],
    tz: tzinfo,
    now: datetime,
) -> dict[str, Any]:
    """The scout job's part, in the scoreboard's step: say how the goal of a week that is
    over ended, set the running week's, and say what `/score` adds. The summary names no
    lane: it goes into the job's log."""
    if not cfg.enabled:
        return {"summary": {"enabled": False, "dropped": drop(lib, now)}, "text": ""}
    judged = judge(lib, tz, now)
    made = make(lib, cfg, lanes, in_line, tz, now)
    summary: dict[str, Any] = {"set": made is not None and made.lane is not None}
    if made is not None:
        summary["open"] = made.open_lanes
        summary["idle"] = len(made.idle)
        summary["twin"] = made.twin is not None
        if made.lane is None:
            summary["why"] = made.why
    if judged:
        summary["judged"] = [{"week": g.week, "met": g.met, "twin_met": g.twin_met} for g in judged]
    return {"summary": summary, "text": text(lib, tz, now)}
