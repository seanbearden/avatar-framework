"""What a lane earns: its place in the feed's line follows its record.

The feed has more cards waiting than it may show, and the judges decide the order: by label,
then by score (feed.py). The judges do not know which lanes the owner gets the most out of. His
ratings do. This module lets a lane's record move its cards up or down that line, a little and
within limits, and it keeps one slot of the feed for the lane he has seen nothing from for the
longest. A lane and a slot are what scoreboard.py says they are.

The lift
    For a lane L, with S(L, k) the slots it has had for cards that wore label k and U_L what
    he confirmed of all its slots,

        lift(L) = (U_L - sum over k of S(L, k) * e(k)) / (S_L + prior * V / V0),
        e(k)    = (U_k + m * b) / (S_k + m),    b = (U + 1) / (S + 2),

    where the counts in e and b are those of the other lanes and m is the scoreboard's
    `prior_strength`. In words: what he confirmed of the lane's cards, minus what cards with
    the same labels confirmed in the other lanes, per slot. `prior` slots that confirmed
    exactly what was expected are counted into every lane, which keeps a lane with a short
    record near zero. A slot of w weeks ago counts 0.5 ** (w / half_life_weeks) in every sum.

    V / V0 says how much the comparison suffers from the other side being short. V is the
    variance of U_L minus what was expected for a lane that is no different from the others,
    and V0 is the part of it that his ratings of the lane's own cards give (`lifts` has the
    terms). With many such cards in the other lanes V / V0 is 1. For a lane that has most of
    the slots it is large, because that lane is set against the few cards of the others, and
    its weight must not swing on their handful of ratings. Together this is the shrinking of
    a difference between two samples: with n = S_L * V0 / V, which is close to 1 / (1 / S_L +
    1 / S_others), the lift is the plain difference per slot times n / (n + prior).

    The lane is set against cards with its own labels because that is the part a label does
    not already say. The scoreboard's number sets a card against the card it pushed out,
    which mostly wore a lower label, so by that number a lane would earn for being vetted and
    not for being wanted (docs/want.md has the simulation).

The weight
    w(L) = exp(gain * lift(L)), kept within [1 / cap, cap]. The scout run that makes a week's
    board makes the weights with it (`lane_weights`). They hold until the next ones are made,
    and for `STALE` at most.

The order
    A card at place p of the line counts as standing at p / w, w being its lane's weight, and
    the feed shows the cards with the lowest such numbers; of two that are level, the one the
    judges put first. A weight of 2 halves the place of every card of a lane and a weight of
    one half doubles it. So a lane's first cards hardly move, and its cards near the cut move
    in or out. A card that comes in stood further down than the card it pushes out, so a
    slot goes only to a lane with a larger weight. With every weight at 1 this is the judges'
    order. Update cards are not part of it (they come first, as before), and neither are the
    day's finds. Whatever is chosen is shown in the judges' order.

The last slot
    `explore` slots of a full feed are filled last and differently: with the best waiting
    card of the lane he has seen nothing from for the longest, among the lanes that have a
    card waiting and no card among today's finds or in today's feed so far. Of two such lanes
    the one whose card stands higher in line goes first. When every lane with a card waiting
    has been seen today, the slot goes to the next card of the weighted order. So no lane
    with a card in line falls silent, whatever the judges and its weight say of it, and its
    record keeps growing. A feed cut short because he rated nothing keeps no such slot, and
    in no feed do these slots take more than half of the cards behind the updates.

What is written down
    `lane_weights`: each week's weights with the sums behind them. `feed_shares`: per feed
    and lane, the cards the judges' order alone gave it, the cards the weighted order gave
    it, and the cards it had in the feed as it was claimed. `explore_slots`: each card that
    came in through the last slot. `/score` says from these which lanes gained or lost slots,
    and the scout job's log says how many slots moved, without the lanes.
    A card the last slot brought in for the week's goal (goal.py) is in `explore_slots` too,
    and `/score` says those apart from the ones the slot's own rule brought in.

What it cannot tell
    A weight is made from a handful of ratings. Lanes that are no different get different
    weights by chance, and those move slots too; `/score` says how far chance alone moves a
    weight, and with several lanes and a look every week one of them is outside that range
    often. The lift is the average over the cards of a lane that were shown, not the worth of
    its next card: a weight above 1 shows cards from further down the lane's line, the
    average then falls and the weight with it, which stops the lane, but later than the best
    cut would. A card he did not rate confirmed nothing, as on the scoreboard, so a lane he
    reads and does not rate loses weight. And no weight can do more than double a lane's
    standing: a lane the judges put far down the line stays out, and the last slot is its way
    in. The arithmetic and a simulation of it: docs/want.md.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta, tzinfo
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .clock import parse_ts, utc_iso
from .library import Library
from .scoreboard import GRACE, Slot, lane_name, slots, week_of

MODEL = "own-label-lift@1"
STALE = timedelta(days=15)  # weights older than this are not used: every lane counts 1 again
MARGIN = 50  # cards the feed looks at beyond the last place a weight can reach
NEVER = datetime.min.replace(tzinfo=UTC)


class SharesConfig(BaseModel):
    """`shares:` in config/delivery.yaml."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    # How strongly a weight follows a lift: w = exp(gain * lift). At 6, a lane that confirms
    # 0.1 more per slot than its labels predict gets a weight of 1.8. 0 turns the weights off.
    gain: float = Field(default=6.0, ge=0.0, le=50.0)
    # Slots that confirmed exactly what was expected, counted into every lane's record, and
    # more of them when the other lanes have had few cards with the lane's labels. It is
    # (variance of one rating) / (how far lanes are believed to differ) ** 2: 60 stands for
    # lanes whose lifts scatter by about 0.06 around zero.
    prior: float = Field(default=60.0, gt=0.0, le=10000.0)
    cap: float = Field(default=2.0, ge=1.0, le=4.0)  # no weight leaves [1 / cap, cap]
    half_life_weeks: float = Field(default=8.0, gt=0.0, le=520.0)
    # Slots of a full feed that go to the lane he has seen nothing from for the longest.
    explore: int = Field(default=1, ge=0, le=3)


def _end(tz: tzinfo, week: date) -> datetime:
    """The moment the week that starts on `week` is over, on his clock."""
    last = week + timedelta(days=7)
    return datetime(last.year, last.month, last.day, tzinfo=tz)


# ---- the weights of a week -------------------------------------------------------------------


@dataclass(frozen=True)
class LaneWeight:
    week: str  # the last week counted: its first day on the owner's clock
    lane: str
    slots: float  # the lane's slots up to the end of that week, old ones fading
    useful: float  # of those, confirmed useful
    expected: float  # what cards with the same labels confirmed in the other lanes
    sd: float  # one standard deviation of useful - expected for a lane that is no different
    lift: float
    weight: float
    spread: float  # by chance alone such a lane's weight lies within [1 / spread, spread]


def lifts(
    shown: Sequence[Slot], cfg: SharesConfig, m: float, tz: tzinfo, week: date
) -> list[LaneWeight]:
    """The lift and the weight of every lane that has had a slot, from the slots shown up to
    the end of the week that starts on `week`. `shown` carries his say on each (`slots` of
    scoreboard.py); `m` is the scoreboard's prior strength. With fewer than two lanes there
    is nothing to set a lane against, and no weights.

    V, how far useful - expected moves by chance for a lane that is no different, has three
    parts. In all of them a rating of a card with label k varies by p (1 - p), p being the
    label's rate over every lane: that is what "no different" says.

    V0, his ratings of the lane's own cards: a slot that counts f adds f * f * p (1 - p).

    V1, his ratings of the other lanes' cards, because expected is a sum over those. Write
    a(k) = S(L, k) / (S_k + m) and c = m * (sum of the a) / (S + 2), with the other lanes'
    counts. A useful card of theirs with label k then adds a(k) + c to expected: a(k) through
    its own label's e, and c through b, which stands in every e. So a slot of theirs that
    counts f adds (a(k) + c) ** 2 * f * f * p (1 - p). For a lane with most of the slots
    this is the larger part by far.

    V2, the labels. e(k) leans on b with m of its S_k + m slots, and a label's own rate is
    not b. If the labels' rates scatter around b as a prior worth m slots says, by a variance
    of b (1 - b) / (m + 1), expected is off by m * m * b (1 - b) / (m + 1) times the sum over
    k of (a(k) - (sum of the a) * S_k / (S + 2)) ** 2. It has m in front where V0 and V1 have
    the slots, so it is worth a card or two and counts while the record is short. It is the
    larger the more a lane's labels are mixed differently from the others'.

    The prior counts V / V0 times, so a lane set against few cards moves little."""
    end = _end(tz, week)
    cells: dict[tuple[str, str], list[float]] = {}  # (lane, label): useful, slots, squares
    for slot in shown:
        if slot.at >= end:
            continue
        age = (week - week_of(slot.at.astimezone(tz).date())).days / 7
        f = 0.5 ** (age / cfg.half_life_weeks)
        if f * f == 0:  # too old to contribute to the variance
            continue
        cell = cells.setdefault((slot.lane, slot.label), [0.0, 0.0, 0.0])
        cell[0] += f * slot.useful
        cell[1] += f
        cell[2] += f * f
    lanes = sorted({lane for lane, _ in cells})
    labels = sorted({label for _, label in cells})
    if len(lanes) < 2:
        return []
    nothing = [0.0, 0.0, 0.0]
    # Over every lane: the rate of each label, and so what one rating of such a card varies by.
    whole = {k: [sum(cells.get((x, k), nothing)[i] for x in lanes) for i in (0, 1)] for k in labels}
    b_all = (sum(u for u, _ in whole.values()) + 1) / (sum(s for _, s in whole.values()) + 2)
    varies = {}
    for k, (u, s) in whole.items():
        p = (u + m * b_all) / (s + m)
        varies[k] = p * (1 - p)  # p is never 0 or 1
    apart = m * m * b_all * (1 - b_all) / (m + 1)
    out: list[LaneWeight] = []
    for lane in lanes:
        # The other lanes' cards by label: useful, slots, squares.
        rest = {
            k: [sum(cells.get((x, k), nothing)[i] for x in lanes if x != lane) for i in range(3)]
            for k in labels
        }
        behind = sum(s for _, s, _ in rest.values())
        b = (sum(u for u, _, _ in rest.values()) + 1) / (behind + 2)
        a = {k: cells.get((lane, k), nothing)[1] / (rest[k][1] + m) for k in labels}
        a_sum = sum(a.values())
        c = m * a_sum / (behind + 2)
        useful = given = expected = own = theirs = labelled = 0.0
        for k in labels:
            u, s, squares = cells.get((lane, k), nothing)
            u_k, s_k, squares_k = rest[k]
            e = (u_k + m * b) / (s_k + m)
            useful, given, expected = useful + u, given + s, expected + s * e
            own += squares * varies[k]  # V0
            theirs += (a[k] + c) ** 2 * squares_k * varies[k]  # V1
            labelled += apart * (a[k] - a_sum * s_k / (behind + 2)) ** 2  # V2
        var = own + theirs + labelled
        if own == 0:
            continue
        counted = given + cfg.prior * var / own
        lift = (useful - expected) / counted
        sd_lift = math.sqrt(var) / counted
        out.append(
            LaneWeight(
                week=week.isoformat(),
                lane=lane,
                slots=round(given, 4),
                useful=round(useful, 4),
                expected=round(expected, 4),
                sd=round(math.sqrt(var), 4),
                lift=round(lift, 5),
                weight=min(cfg.cap, max(1 / cfg.cap, round(math.exp(cfg.gain * lift), 4))),
                spread=round(min(cfg.cap, math.exp(2 * cfg.gain * sd_lift)), 4),
            )
        )
    return out


def due(tz: tzinfo, now: datetime) -> date:
    """The latest week that has ended and has had its day of grace: the week whose board the
    scoreboard makes in the same run."""
    week = week_of(now.astimezone(tz).date()) - timedelta(days=7)
    if _end(tz, week) + GRACE > now:
        week -= timedelta(days=7)
    return week


def make(lib: Library, cfg: SharesConfig, m: float, tz: tzinfo, now: datetime) -> list[LaneWeight]:
    """Make the weights that go with the latest week's board, once. Returns the rows written:
    none when they were on file already, or when fewer than two lanes have had a slot."""
    week = due(tz, now)
    on_file = lib.db.execute(
        "SELECT 1 FROM lane_weights WHERE week = ? LIMIT 1", (week.isoformat(),)
    ).fetchone()
    if on_file is not None:
        return []
    rows = lifts(slots(lib, now), cfg, m, tz, week)
    with lib.db:
        lib.db.executemany(
            "INSERT INTO lane_weights (week, lane, slots, useful, expected, sd, lift, weight, "
            "spread, made_at, model) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [
                (r.week, r.lane, r.slots, r.useful, r.expected, r.sd, r.lift, r.weight)
                + (r.spread, utc_iso(now), MODEL)
                for r in rows
            ],
        )
    return rows


def latest(lib: Library) -> tuple[list[LaneWeight], datetime | None]:
    """The newest weights on file, by lane, and when they were made."""
    last = lib.db.execute("SELECT MAX(week) AS week FROM lane_weights").fetchone()
    if last is None or last["week"] is None:
        return [], None
    found = list(
        lib.db.execute("SELECT * FROM lane_weights WHERE week = ? ORDER BY lane", (last["week"],))
    )
    rows = [
        LaneWeight(
            r["week"],
            r["lane"],
            r["slots"],
            r["useful"],
            r["expected"],
            r["sd"],
            r["lift"],
            r["weight"],
            r["spread"],
        )
        for r in found
    ]
    made = [t for t in (parse_ts(r["made_at"]) for r in found) if t is not None]
    return rows, max(made) if made else None


def in_force(lib: Library, now: datetime) -> dict[str, float]:
    """The weight of each lane as the feed uses it now. A lane that is not named counts 1.
    Empty before the first weights, and once the newest ones are older than `STALE`: the
    scout job stopped making them, and an old record should not go on ruling the feed."""
    rows, made = latest(lib)
    if made is None or now - made > STALE:
        return {}
    return {r.lane: r.weight for r in rows}


# ---- the feed's cards ------------------------------------------------------------------------


@dataclass(frozen=True)
class Choice:
    """Which cards of a line are shown, and how the lanes came by them. A card is named by its
    place in the line, the top being 0."""

    picks: tuple[int, ...]  # in the judges' order
    explored: tuple[int, ...]  # of those, the ones only the last slot brought in
    by_judges: dict[str, int]  # cards per lane under the judges' order alone
    by_weight: dict[str, int]  # and under the weighted order alone
    aimed: tuple[int, ...] = ()  # of the picks, the one the week's goal put in the last slot


def reach(cfg: SharesConfig, n: int) -> int:
    """How far down the line the feed has to look to choose n cards. The n-th lowest p / w is
    at most n * cap (the first n places, each at the lowest weight), and a card that counts
    as standing there stands at n * cap * cap at most. `MARGIN` more are for the last slot."""
    return math.ceil(n * cfg.cap * cfg.cap) + MARGIN


def choose(
    lanes: Sequence[str],
    n: int,
    weights: Mapping[str, float],
    *,
    explore: int = 0,
    last_seen: Mapping[str, datetime] | None = None,
    today: datetime | None = None,
    aim: str | None = None,
    spare: str | None = None,
    extra: int = 0,
) -> Choice:
    """Choose n cards from a line. `lanes` names the lane of each card in line, best first.
    `last_seen` says when each lane last had a card shown, and a lane seen at or after `today`
    (the start of the feed's day) counts as seen today. At most half of the n cards come by
    the last slot, so a feed of one card shows the first of the weighted order.

    `aim` is the lane of the week's goal (goal.py). One last slot of the feed then shows one
    more card of that lane, its best waiting card that is not in the feed so far, in place of
    the card the rule above gives the slot. It does not when the slot's own card is of the
    lane `spare`, the goal's twin, which keeps every turn it has. The last `extra` cards of
    the line are there for the goal alone: nothing else chooses them, and the rest is chosen
    as if they were not in line."""
    body = len(lanes) - max(0, min(extra, len(lanes)))
    n = max(0, min(n, body))
    in_order = sorted(range(body), key=lambda i: ((i + 1) / weights.get(lanes[i], 1.0), i))
    seen_at = dict(last_seen or {})
    picked = in_order[: n - max(0, min(explore, n // 2))]
    aimed: list[int] = []
    while len(picked) < n:
        taken = set(picked)
        first: dict[str, int] = {}  # each lane's best waiting card
        for i, lane in enumerate(lanes[:body]):
            if i not in taken:
                first.setdefault(lane, i)
        seen = {lanes[i] for i in picked}
        if today is not None:
            seen |= {lane for lane, at in seen_at.items() if at >= today}
        unseen = [lane for lane in first if lane not in seen]
        if unseen:
            pick = first[min(unseen, key=lambda x: (seen_at.get(x, NEVER), first[x]))]
        else:
            pick = next(i for i in in_order if i not in taken)
        if aim is not None and not aimed and lanes[pick] != spare:
            mine = next((i for i, x in enumerate(lanes) if x == aim and i not in taken), None)
            if mine is not None and mine != pick:
                pick = mine
                aimed.append(mine)
        picked.append(pick)
    by_weight = in_order[:n]
    return Choice(
        picks=tuple(sorted(picked)),
        explored=tuple(sorted(set(picked) - set(by_weight))),
        by_judges=dict(Counter(lanes[:n])),
        by_weight=dict(Counter(lanes[i] for i in by_weight)),
        aimed=tuple(aimed),
    )


def last_seen(lib: Library, now: datetime) -> dict[str, datetime]:
    """When each lane last had a card shown: a find, or a card of a feed."""
    out: dict[str, datetime] = {}
    for slot in slots(lib, now):
        if slot.lane not in out or slot.at > out[slot.lane]:
            out[slot.lane] = slot.at
    return out


def note(
    lib: Library,
    *,
    day: str,
    lanes: Sequence[str],
    items: Sequence[str],
    choice: Choice,
    weights: Mapping[str, float],
    seen: Mapping[str, datetime],
    now: datetime,
    places: Mapping[int, int] | None = None,
) -> None:
    """Write down what the weights and the last slot did to the feed of `day`, as it was
    claimed. `lanes` and `items` name the line `choice` was made from. A day's rows replace
    the ones of an earlier claim of the same day, which is a feed Telegram refused whole.
    `places` gives the place in the judges' line of a card that stands elsewhere in `lanes`:
    one that was fetched from further down for the week's goal."""
    at = dict(places or {})
    shown = Counter(lanes[i] for i in choice.picks)
    explored = Counter(lanes[i] for i in choice.explored)
    made = utc_iso(now)
    with lib.db:
        lib.db.execute("DELETE FROM feed_shares WHERE day = ?", (day,))
        lib.db.execute("DELETE FROM explore_slots WHERE day = ?", (day,))
        lib.db.executemany(
            "INSERT INTO feed_shares (day, lane, weight, by_judges, by_weight, shown, explored, "
            "made_at) VALUES (?,?,?,?,?,?,?,?)",
            [
                (day, lane, weights.get(lane, 1.0), choice.by_judges.get(lane, 0))
                + (choice.by_weight.get(lane, 0), shown.get(lane, 0), explored.get(lane, 0), made)
                for lane in sorted(set(choice.by_judges) | set(choice.by_weight) | set(shown))
            ],
        )
        lib.db.executemany(
            "INSERT INTO explore_slots (day, item_id, lane, place, unseen_since, made_at) "
            "VALUES (?,?,?,?,?,?)",
            [
                (day, items[i], lanes[i], at.get(i, i + 1))
                + (utc_iso(seen[lanes[i]]) if lanes[i] in seen else None, made)
                for i in choice.explored
            ],
        )


# ---- what he reads ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Moves:
    """What the weights and the last slot did to the feeds of some days."""

    feeds: int
    by_lane: dict[str, int]  # slots a lane gained (+) or lost (-) by the weights
    explored: dict[str, int]  # cards a lane got through the last slot, by the slot's own rule
    explored_useful: int  # of all those cards, the ones he rated useful
    # The cards the last slot brought in for the week's goal instead (goal.py), and how many
    # of those he rated useful. They are no lane he had seen nothing from, so they are said
    # apart.
    aimed: dict[str, int] = field(default_factory=dict)
    aimed_useful: int = 0

    @property
    def moved(self) -> int:
        return sum(n for n in self.by_lane.values() if n > 0)


def _tally(lib: Library, rows: Iterable[Any]) -> Moves:
    by_lane: Counter[str] = Counter()
    days: set[str] = set()
    for r in rows:
        days.add(r["day"])
        by_lane[r["lane"]] += r["by_weight"] - r["by_judges"]
    # Each card the last slot brought in is in `explore_slots`. One that came for the week's
    # goal is in `goal_slots` as well (goal.py, which this module cannot import: it imports
    # this one). Such a card is counted apart: its lane was not the one he had seen nothing
    # from for the longest, and what he made of it says nothing about that rule.
    explored: Counter[str] = Counter()
    aimed: Counter[str] = Counter()
    items: dict[bool, set[str]] = {False: set(), True: set()}
    for day in sorted(days):
        goals = {
            r["item_id"]
            for r in lib.db.execute("SELECT item_id FROM goal_slots WHERE day = ?", (day,))
        }
        for r in lib.db.execute("SELECT item_id, lane FROM explore_slots WHERE day = ?", (day,)):
            for_goal = r["item_id"] in goals
            (aimed if for_goal else explored)[r["lane"]] += 1
            items[for_goal].add(r["item_id"])
    said = {
        r["item_id"]: r["kind"]
        for r in lib.db.execute("SELECT item_id, kind FROM feedback ORDER BY id")
    }
    return Moves(
        feeds=len(days),
        by_lane={lane: n for lane, n in by_lane.items() if n},
        explored=dict(explored),
        explored_useful=sum(1 for i in items[False] if said.get(i) == "useful"),
        aimed=dict(aimed),
        aimed_useful=sum(1 for i in items[True] if said.get(i) == "useful"),
    )


def moves(lib: Library, first: date, last: date) -> Moves:
    """The feeds from `first` up to, and not including, `last` (days on his clock)."""
    span = (first.isoformat(), last.isoformat())
    return _tally(lib, lib.db.execute("SELECT * FROM feed_shares WHERE day >= ? AND day < ?", span))


def moves_since(lib: Library, made: datetime) -> Moves:
    """The feeds claimed at or after `made`."""
    near = (made.astimezone(UTC).date() - timedelta(days=1)).isoformat()  # his day or UTC's
    rows = lib.db.execute("SELECT * FROM feed_shares WHERE day >= ?", (near,))
    return _tally(lib, [r for r in rows if (parse_ts(r["made_at"]) or NEVER) >= made])


def _two_weeks(lib: Library, tz: tzinfo, now: datetime) -> tuple[Moves, Moves]:
    """What the weights and the last slot did to last week's feeds, and to this week's so
    far. A week is his: Sunday to Saturday on his clock."""
    this_week = week_of(now.astimezone(tz).date())
    week = timedelta(days=7)
    return moves(lib, this_week - week, this_week), moves(lib, this_week, this_week + week)


def _moved_words(name: str, m: Moves) -> list[str]:
    """One or two sentences on a week's feeds; none when no feed was written down."""
    if not m.feeds:
        return []
    out = []
    if m.moved:
        gains = sorted(m.by_lane.items(), key=lambda kv: (-kv[1], kv[0]))
        each = ", ".join(f"{lane_name(lane)} {n:+d}" for lane, n in gains)
        out.append(f"{name} the weights moved {m.moved} slot{'s' if m.moved != 1 else ''}: {each}.")
    else:
        out.append(f"{name} the weights moved no slot.")
    if n := sum(m.explored.values()):
        each = ", ".join(f"{lane_name(lane)} {k}" for lane, k in sorted(m.explored.items()))
        out.append(
            f"The last slot brought in {n} card{'s' if n != 1 else ''} the line would have left "
            f"out, from the lane you had seen nothing from for the longest ({each}); you rated "
            f"{m.explored_useful} of them useful."
        )
    if n := sum(m.aimed.values()):
        each = ", ".join(f"{lane_name(lane)} {k}" for lane, k in sorted(m.aimed.items()))
        out.append(
            f"For the week's goal the last slot brought in {n} card{'s' if n != 1 else ''} the "
            f"line would have left out ({each}); you rated {m.aimed_useful} of them useful."
        )
    return out


def text(lib: Library, tz: tzinfo, now: datetime) -> str:
    """The part of `/score` about the weights: the ones on file, how far chance alone moves
    one, and what they and the last slot did to the feeds of last week and of this one. ""
    before the first weights."""
    rows, made = latest(lib)
    if not rows or made is None:
        return ""
    at = made.astimezone(tz)
    head = f"Lane weights, made {at:%a %b} {at.day}"
    if now - made > STALE:
        head += " (too old to be used: every lane counts 1 until new ones are made)"
    lines = [
        head,
        "A weight divides the place of a lane's cards in the feed's line, so 2 halves it. It "
        "follows what you confirmed of the lane's cards against the other lanes' cards with "
        "the same label; older weeks count less.",
    ]
    for r in sorted(rows, key=lambda r: (-r.weight, r.lane)):
        lines.append(
            f"{lane_name(r.lane)}: {r.weight:.2f}. {r.useful:.0f} useful of {r.slots:.0f} "
            f"slots, its labels said {r.expected:.1f}."
        )
    middle = sorted(rows, key=lambda r: (r.slots, r.lane))[len(rows) // 2]
    lines.append(
        f"By chance alone the weight of a lane with {middle.slots:.0f} slots lies between "
        f"{1 / middle.spread:.2f} and {middle.spread:.2f}, about 19 times in 20."
    )
    last, this = _two_weeks(lib, tz, now)
    told = _moved_words("Last week", last) + _moved_words("This week so far", this)
    return "\n".join(lines + ([""] + told if told else []))


def line(lib: Library, now: datetime) -> str | None:
    """One line for the digest and /status: how far apart the weights in force are, and how
    many slots they have moved in the feeds claimed since they were made. None when no
    weights are in force."""
    rows, made = latest(lib)
    if not rows or made is None or now - made > STALE:
        return None
    m = moves_since(lib, made)
    moved = f"{m.moved} slot{'s' if m.moved != 1 else ''}" if m.moved else "no slot"
    return (
        f"Lane weights run from {min(r.weight for r in rows):.2f} to "
        f"{max(r.weight for r in rows):.2f}. They have moved {moved} of the feed since they "
        "were made (/score has the lanes)."
    )


def run(lib: Library, cfg: SharesConfig, m: float, tz: tzinfo, now: datetime) -> dict[str, Any]:
    """The scout job's part, in the scoreboard's step: make the weights that are due, and say
    what `/score` adds about them. The summary names no lane: it goes into the job's log."""
    if not cfg.enabled:
        return {"summary": {"enabled": False}, "text": ""}
    made = make(lib, cfg, m, tz, now)
    rows, _ = latest(lib)
    summary: dict[str, Any] = {"made": bool(made), "lanes": len(rows)}
    if rows:
        summary["week"] = rows[0].week
        summary["lowest"] = min(r.weight for r in rows)
        summary["highest"] = max(r.weight for r in rows)
    # What the weights did, as `/score` says it but in counts: the feeds written down last
    # week and this week so far, and the slots the weights moved in them. So a run's log
    # shows whether they move a slot at all. Before the first weights none can move, and
    # both counts of slots are 0.
    last, this = _two_weeks(lib, tz, now)
    summary["feeds"] = {"last_week": last.feeds, "this_week": this.feeds}
    summary["moved"] = {"last_week": last.moved, "this_week": this.moved}
    return {"summary": summary, "text": text(lib, tz, now)}
