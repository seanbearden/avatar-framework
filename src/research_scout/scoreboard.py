"""The scoreboard: what each lane did with the slots of the owner's attention it took.

Dollars are not what the avatar runs short of. His attention is. A slot is one card put in
front of him unasked: a find, or a card of the evening feed. Once a week this module adds up,
lane by lane, how many slots a lane took, what he confirmed of them, and how that compares with
the cards those slots could have gone to instead.

Lane
    One of the problems in config/interests.yaml: the `problem_id` of the judgement that put
    an item in line (the vetter's for a find or a vetted card, triage's for a card nobody
    vetted), and "" when it matched none. Lanes compete for the same slots. (The watch lanes
    of job.py send briefs and no cards, so they take no slot.)

Confirmed value
    1 when his latest rating of the item, made after the card was shown and before the board
    is made, says "useful". 0 otherwise: "not useful", "knew it", "wrong", and no rating at
    all. A card he did not rate spent a slot and confirmed nothing.

The card it pushed out
    When the feed is claimed, more cards are usually waiting than it may show. Take a lane
    out of that day and its n slots go to the n best waiting cards of the other lanes. So for
    every card of the day (the day's finds included) the feed writes down one of those: the
    k-th card of a lane is set against the k-th waiting card that is not of that lane. It is
    written with the feed's claim, before he rates anything (`slots`, rows only added). When
    nothing of another lane was waiting, the slot pushed nothing out and is set against 0.

What a waiting card was expected to confirm
    It was never shown, so its value is an estimate, made from the past only. With S_k slots
    so far given to cards that wore its label k (worth a look / promising, thin evidence / not
    vetted), U_k of them confirmed, and U of S over all labels,

        e = (U_k + m * b) / (S_k + m),    b = (U + 1) / (S + 2),

    with `prior_strength` m. It is the forecast of tailwag.py counted per slot instead of per
    rating (model `label-slots@1`). A slot enters these counts 20 hours after it was shown,
    so that he has had the evening and the next day to rate it, and the counts leave out the
    lane whose card is being compared, so that no lane is measured against its own record.

Difference reward
    For a lane L,  D_L = sum over its slots of (confirmed value - e of the card pushed out).
    It is the total he confirmed minus what the total is expected to have been without the
    lane (Wolpert and Tumer 2001). A lane whose cards are no better than the ones they pushed
    out gets about zero, however many slots it took. A lane whose cards beat them gets more.

How sure a lane's number is
    Two things are uncertain in it. His ratings: n cards that are each useful with probability
    p add up with a variance of n p (1 - p). And e: it comes from a record of S_k slots, so it
    is itself known only to about sd(e) = sqrt(e (1 - e) / (S_k + m + 1)), and the same e
    stands behind every slot of the lane whose pushed-out card wore that label. Those errors
    do not average out over the lane's slots: they add up. So

        Var(D_L)  ~  n p (1 - p)  +  sum over labels k of (sum of sd(e) over its slots)^2.

    Each row of `slots` keeps sd(e) and S_k for that reason, and the board's line on chance
    uses both terms.

The week
    Sunday to Saturday on the owner's clock. The board of a week is made by the first scout run
    from Monday on, so that Saturday evening's cards have had a day to be rated, and it is
    made once (`lane_weeks`): a rating that arrives later does not rewrite it. What he reads
    (`/score` in Telegram, a line in the digest and in `/status`, one push when a board is
    made) is written by the scout job, so it is as fresh as the last scout run.

What it cannot tell
    The cards after `/digest` and the long read are offers, so they take no slot here. A find
    and a silent card count as one slot each, though a find also makes a sound. A waiting card
    ranked below the cards that were shown, so the record of its label flatters it, and D
    errs against every lane: by about the same amount per slot for lanes of similar size, and
    by more for a lane with many slots, whose cards push out ones from further down the line
    than a label can tell. So the zero of the scale sits a little too high, and a lane just
    under it may be just over. The lanes' numbers are not independent either: each lane's
    record is part of what the others are measured against, so a plain test between two
    lanes fires too often. And one week of one lane is a handful of cards. The board
    therefore says how far a lane's number moves by chance and gives no verdict between
    lanes. The arithmetic and a simulation of it: docs/want.md.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, tzinfo
from typing import Any

from pydantic import BaseModel, Field

from .library import Library, on_trial
from .tailwag import label_of

MODEL = "label-slots@1"
NO_LANE = ""
ALL = "*"  # the row of a week that adds up every lane
# A slot counts in the record once he has had this long to rate it. Under a day, so that
# yesterday evening's feed is in the record when today's is claimed, whichever ran a minute
# earlier.
MATURE = timedelta(hours=20)
GRACE = timedelta(hours=24)  # a week's board is made this long after the week has ended
MAX_WEEKS = 8  # how far back a missed board is still made
STALE = timedelta(days=8)  # the digest carries a board's line this long after it was made
REPORT_CURSOR = "scoreboard:report"  # what /score says, as the last scout run wrote it


class ScoreboardConfig(BaseModel):
    """`scoreboard:` in config/delivery.yaml."""

    enabled: bool = True
    # Slots of one label before that label's own record weighs as much as the overall rate.
    prior_strength: float = Field(default=8.0, gt=0.0, le=1000.0)
    # How many waiting cards the feed looks at when it writes down what today's cards pushed
    # out.
    bench: int = Field(default=100, ge=1, le=500)


def _iso(t: datetime) -> str:
    return t.astimezone(UTC).isoformat()


def _when(ts: object) -> datetime | None:
    try:
        t = datetime.fromisoformat(str(ts))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=UTC)


# ---- the slots he was shown ------------------------------------------------------------------


@dataclass(frozen=True)
class Slot:
    """One card that was put in front of him, and what he had said of it by some moment."""

    item_id: str
    surface: str  # "find" or "feed"
    at: datetime
    lane: str
    label: str
    rated: bool
    useful: bool
    pushed_out: float | None  # e of the card it pushed out; None when that was not recorded
    pushed_sd: float = 0.0  # how sure that e is (its standard deviation)
    pushed_label: str = ""  # the label of the card it pushed out, "" when there was none


def _judged(lib: Library, item_id: str, judge: str) -> tuple[str, object]:
    """(lane, verdict) from the judge's latest say on an item. A model on trial is not the
    judge (`on_trial`), so what it said is passed over."""
    rows = lib.db.execute(
        "SELECT problem_id, payload FROM judgements WHERE item_id = ? AND judge = ? "
        "ORDER BY id DESC",
        (item_id, judge),
    )
    for r in rows:
        if on_trial(r["payload"]):
            continue
        try:
            said = json.loads(r["payload"] or "{}")
        except ValueError:
            said = {}
        verdict = said.get("verdict") if isinstance(said, dict) else None
        return str(r["problem_id"] or NO_LANE), verdict
    return NO_LANE, None


def _as_shown(lib: Library, item_id: str, kind: str) -> tuple[str, str]:
    """(lane, label) of a card that has no row in `slots`: one from before this module, or one
    whose record could not be written. Rebuilt from what the judges last said."""
    if kind == "triaged":
        return _judged(lib, item_id, "triage")[0], "triaged"
    lane, verdict = _judged(lib, item_id, "vet")
    return lane, "surface" if kind == "update" else label_of(verdict)


def _finds(lib: Library) -> dict[str, tuple[str, bool]]:
    """Per item sent as a find: the time of that send as the library holds it, and whether
    the send is known to have arrived ('sent') or only may have ('unknown'). An item has one
    such row at most: a send in doubt is not tried again, and a find is sent once
    (delivery.py)."""
    return {
        r["item_id"]: (str(r["ts"]), r["event"] == "sent")
        for r in lib.db.execute(
            "SELECT item_id, event, ts FROM deliveries WHERE event IN ('sent', 'unknown')"
        )
    }


def slots(lib: Library, until: datetime) -> list[Slot]:
    """Every card shown to him up to `until`, oldest first, with his say on it by then.

    A find is an item with a 'sent' delivery; a feed card is a sent row of `feed_cards` other
    than the long read, which is an offer at the end of the feed and not a card. A send that
    ended in doubt ('unknown') is a slot only when he then rated the item, which shows that it
    arrived. His say on a card is his latest rating of the item made from the moment it was
    shown until the item was shown again (an update card), or until `until`."""
    noted: dict[tuple[str, str, str], Any] = {}
    for r in lib.db.execute("SELECT * FROM slots ORDER BY id"):
        noted[(r["item_id"], r["surface"], r["shown_at"])] = r
    # at, item, surface, kind, ts, known to have arrived, place among the cards of that moment
    shown: list[tuple[datetime, str, str, str, str, bool, int]] = []
    for item_id, (ts, sure) in _finds(lib).items():
        at = _when(ts)
        if at is not None and at <= until:
            shown.append((at, item_id, "find", "find", ts, sure, 0))
    for r in lib.db.execute(
        "SELECT id, item_id, kind, state, ts FROM feed_cards "
        "WHERE state IN ('sent', 'unknown') AND kind != 'long_read' ORDER BY id"
    ):
        at = _when(r["ts"])
        if at is not None and at <= until:
            sure = r["state"] == "sent"
            shown.append((at, r["item_id"], "feed", str(r["kind"]), str(r["ts"]), sure, r["id"]))
    shown.sort(key=lambda s: (s[0], s[2] != "find", s[6], s[1]))  # a feed in its own order
    said: dict[str, list[tuple[datetime, str]]] = {}
    for r in lib.db.execute("SELECT item_id, ts, kind FROM feedback ORDER BY id"):
        when = _when(r["ts"])
        if when is not None and when <= until:
            said.setdefault(r["item_id"], []).append((when, str(r["kind"])))
    again: dict[str, list[datetime]] = {}
    for at, item_id, *_ in shown:
        again.setdefault(item_id, []).append(at)
    out: list[Slot] = []
    for at, item_id, surface, kind, ts, sure, _ in shown:
        later = [t for t in again[item_id] if t > at]
        end = min(later) if later else None
        mine = [
            k for when, k in said.get(item_id, []) if when >= at and (end is None or when < end)
        ]
        if not sure and not mine:
            continue  # it may never have arrived, and nothing says that it did
        row = noted.get((item_id, surface, ts))
        pushed, pushed_sd, pushed_label = None, 0.0, ""
        if row is not None:
            lane, label, pushed = str(row["lane"]), str(row["label"]), row["e_displaced"]
            pushed_sd, pushed_label = float(row["e_sd"] or 0.0), str(row["displaced_label"] or "")
        else:
            lane, label = _as_shown(lib, item_id, kind)
        out.append(
            Slot(
                item_id,
                surface,
                at,
                lane,
                label,
                rated=bool(mine),
                useful=bool(mine) and mine[-1] == "useful",
                pushed_out=None if pushed is None else float(pushed),
                pushed_sd=pushed_sd,
                pushed_label=pushed_label,
            )
        )
    return out


# ---- what a waiting card is expected to confirm ----------------------------------------------


@dataclass(frozen=True)
class Record:
    """Slots given and confirmed so far, by lane and label: (useful, slots)."""

    cells: dict[tuple[str, str], tuple[int, int]]

    def counts(self, label: str | None = None, *, without: str | None = None) -> tuple[int, int]:
        """(useful, slots) of one label, or of every label, with one lane left out."""
        useful = given = 0
        for (lane, lab), (u, s) in self.cells.items():
            if (without is None or lane != without) and (label is None or lab == label):
                useful, given = useful + u, given + s
        return useful, given

    def estimate(self, label: str, m: float, *, without: str | None = None) -> float:
        """e above: what one slot given to a card with this label is expected to confirm."""
        u, s = self.counts(without=without)
        u_k, s_k = self.counts(label, without=without)
        return (u_k + m * (u + 1) / (s + 2)) / (s_k + m)

    def spread(self, label: str, m: float, *, without: str | None = None) -> tuple[float, int]:
        """(sd, S_k): how sure that estimate is, and how many slots stand behind it. e is the
        mean of a Beta distribution with S_k + m observations, counting the prior's; this is
        its standard deviation."""
        e = self.estimate(label, m, without=without)
        s_k = self.counts(label, without=without)[1]
        return math.sqrt(e * (1 - e) / (s_k + m + 1)), s_k


def record(lib: Library, now: datetime) -> Record:
    """The record as of `now`: every slot that was shown at least `MATURE` ago."""
    cells: dict[tuple[str, str], tuple[int, int]] = {}
    for s in slots(lib, now):
        if s.at > now - MATURE:
            continue
        u, n = cells.get((s.lane, s.label), (0, 0))
        cells[(s.lane, s.label)] = (u + int(s.useful), n + 1)
    return Record(cells)


# ---- written down when the feed is claimed ---------------------------------------------------


@dataclass(frozen=True)
class InLine:
    """A card in line: one of today's, or one that is waiting behind the cut."""

    item_id: str
    lane: str
    label: str


def note(
    lib: Library,
    cfg: ScoreboardConfig,
    *,
    now: datetime,
    day_start: datetime,
    shown_at: str,
    cards: Sequence[InLine],
    waiting: Sequence[InLine],
    cut: bool,
) -> int:
    """Write down what each of today's cards pushed out. Called by the feed once its cards
    are claimed: `cards` are those, in order, `shown_at` the time of their claim as the feed
    wrote it, `waiting` what is still in line behind them, best first, and `cut` whether that
    list was cut short.

    The finds sent since `day_start` (the start of the feed's day on his clock) get their row
    here too: they came off the top of the same line. Returns how many rows were written."""
    if not cfg.enabled:
        return 0
    rec = record(lib, now)
    have = {r["item_id"] for r in lib.db.execute("SELECT item_id FROM slots WHERE surface='find'")}
    today: list[tuple[InLine, str, str, bool]] = []  # card, surface, shown_at, write a row
    for item_id, (ts, _) in sorted(_finds(lib).items(), key=lambda f: (f[1][0], f[0])):
        at = _when(ts)
        if at is None or at < day_start:
            continue
        lane, verdict = _judged(lib, item_id, "vet")
        # A find that already has its row (the day's feed is being claimed a second time, after
        # Telegram refused its first card) still counts toward its lane's cards of the day.
        today.append((InLine(item_id, lane, label_of(verdict)), "find", ts, item_id not in have))
    today += [(card, "feed", shown_at, True) for card in cards]
    taken: dict[str, int] = {}
    rows = []
    for card, surface, at_text, write in today:
        k = taken.get(card.lane, 0)
        taken[card.lane] = k + 1
        if not write:
            continue
        others = [w for w in waiting if w.lane != card.lane]
        out = others[k] if k < len(others) else None
        e: float | None
        sd: float | None
        behind: int | None = None
        if out is not None:
            e = round(rec.estimate(out.label, cfg.prior_strength, without=card.lane), 4)
            spread, behind = rec.spread(out.label, cfg.prior_strength, without=card.lane)
            sd = round(spread, 4)
        else:
            # Nothing of another lane was waiting, unless the line was cut before its end.
            e = sd = None if cut else 0.0
        rows.append(
            (
                card.item_id,
                surface,
                at_text,
                card.lane,
                card.label,
                out.item_id if out else None,
                out.lane if out else None,
                out.label if out else None,
                e,
                sd,
                behind,
                len(waiting),
                _iso(now),
                MODEL,
            )
        )
    with lib.db:
        lib.db.executemany(
            "INSERT INTO slots (item_id, surface, shown_at, lane, label, displaced_item, "
            "displaced_lane, displaced_label, e_displaced, e_sd, e_n, waiting, made_at, model) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
    return len(rows)


# ---- the board of a week ---------------------------------------------------------------------


@dataclass(frozen=True)
class LaneWeek:
    week: str
    lane: str
    slots: int
    rated: int
    useful: int
    recorded: int
    pushed_out: float
    diff: float
    diff_sq: float
    pushed_out_sd: float = 0.0  # how sure `pushed_out` is, and with it `diff`

    @property
    def per_slot(self) -> float:
        """Confirmed value per slot."""
        return self.useful / self.slots if self.slots else 0.0


def week_of(day: date) -> date:
    """The Sunday that starts the week a day falls in."""
    return day - timedelta(days=(day.weekday() + 1) % 7)


def _bounds(tz: tzinfo, start: date) -> tuple[datetime, datetime]:
    first = datetime(start.year, start.month, start.day, tzinfo=tz)
    last = start + timedelta(days=7)
    return first, datetime(last.year, last.month, last.day, tzinfo=tz)


def tally(lib: Library, tz: tzinfo, start: date, until: datetime) -> list[LaneWeek]:
    """The board of the week that starts on `start`, with his ratings up to `until`: one row
    per lane that took a slot, and before them the row of all lanes together. Empty when no
    card was shown that week."""
    first, last = _bounds(tz, start)
    mine: dict[str, list[Slot]] = {}
    for s in slots(lib, until):
        if first <= s.at < last:
            mine.setdefault(s.lane, []).append(s)
    if not mine:
        return []

    def row(lane: str, group: list[Slot]) -> LaneWeek:
        told = [s for s in group if s.pushed_out is not None]
        diffs = [int(s.useful) - float(s.pushed_out or 0.0) for s in told]
        # One estimate stands behind every slot whose pushed-out card wore the same label, so
        # within a label the uncertainties add up; across labels they add in squares.
        unsure: dict[str, float] = {}
        for s in told:
            unsure[s.pushed_label] = unsure.get(s.pushed_label, 0.0) + s.pushed_sd
        return LaneWeek(
            week=start.isoformat(),
            lane=lane,
            slots=len(group),
            rated=sum(s.rated for s in group),
            useful=sum(s.useful for s in group),
            recorded=len(told),
            pushed_out=round(sum(float(s.pushed_out or 0.0) for s in told), 4),
            diff=round(sum(diffs), 4),
            diff_sq=round(sum(d * d for d in diffs), 4),
            pushed_out_sd=round(math.sqrt(sum(x * x for x in unsure.values())), 4),
        )

    lanes = [row(lane, group) for lane, group in mine.items()]
    lanes.sort(key=lambda r: (-r.diff, -r.useful, r.lane))
    return [row(ALL, [s for group in mine.values() for s in group]), *lanes]


def close_weeks(lib: Library, tz: tzinfo, now: datetime) -> list[str]:
    """Make the board of every week that has ended, has had its day of grace and has no board
    yet (the last `MAX_WEEKS` at most). Returns the weeks made, oldest first."""
    today = now.astimezone(tz).date()
    made = {r["week"] for r in lib.db.execute("SELECT DISTINCT week FROM lane_weeks")}
    out: list[str] = []
    start = week_of(today) - timedelta(days=7 * MAX_WEEKS)
    while True:
        _, last = _bounds(tz, start)
        if last + GRACE > now:
            break
        if start.isoformat() not in made:
            rows = tally(lib, tz, start, now)
            if rows:
                with lib.db:
                    lib.db.executemany(
                        "INSERT INTO lane_weeks (week, lane, slots, rated, useful, recorded, "
                        "pushed_out, diff, diff_sq, pushed_out_sd, made_at) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        [
                            (r.week, r.lane, r.slots, r.rated, r.useful, r.recorded)
                            + (r.pushed_out, r.diff, r.diff_sq, r.pushed_out_sd, _iso(now))
                            for r in rows
                        ],
                    )
                out.append(start.isoformat())
        start += timedelta(days=7)
    return out


def board(lib: Library, week: str | None = None) -> list[LaneWeek]:
    """A board on file, as it was made: the latest, or the one of `week`. The row of all lanes
    comes first."""
    if week is None:
        last = lib.db.execute("SELECT MAX(week) AS week FROM lane_weeks").fetchone()
        week = last["week"] if last is not None else None
    if week is None:
        return []
    rows = [
        LaneWeek(
            r["week"],
            r["lane"],
            r["slots"],
            r["rated"],
            r["useful"],
            r["recorded"],
            r["pushed_out"],
            r["diff"],
            r["diff_sq"],
            r["pushed_out_sd"],
        )
        for r in lib.db.execute("SELECT * FROM lane_weeks WHERE week = ? ORDER BY id", (week,))
    ]
    return sorted(rows, key=lambda r: (r.lane != ALL, -r.diff, -r.useful, r.lane))


# ---- what he reads ---------------------------------------------------------------------------


def lane_name(lane: str) -> str:
    return lane if lane != NO_LANE else "no problem matched"


def _signed(x: float) -> str:
    return f"{0.0 if abs(x) < 0.05 else x:+.1f}"  # never "-0.0"


def _span(week: str) -> str:
    first = date.fromisoformat(week)
    last = first + timedelta(days=6)
    return f"{first:%a %b} {first.day} to {last:%a %b} {last.day}"


def by_chance(total: LaneWeek, lanes: Sequence[LaneWeek]) -> tuple[int, float] | None:
    """(n, x): by chance alone a lane's number over n slots moves by about x either way. A
    lane's number runs over its slots with a record of what they pushed out, so those are the
    slots counted here, and a lane without any is left out. x is two standard deviations of
    the middle lane's number: n cards that are each useful at the week's overall rate, and
    what its pushed-out cards were expected to bring, which is known only as well as the
    record behind it (`pushed_out_sd`). None when there is nothing to say it of."""
    told = sorted((r for r in lanes if r.recorded), key=lambda r: (r.recorded, r.lane))
    if not told or not total.slots:
        return None
    middle = told[len(told) // 2]
    p = (total.useful + 1) / (total.slots + 2)
    n = middle.recorded
    return n, 2 * math.sqrt(n * p * (1 - p) + middle.pushed_out_sd**2)


def _cards(n: int) -> str:
    return f"{n} card{'s' if n != 1 else ''}"


def _chance_words(total: LaneWeek, lanes: Sequence[LaneWeek]) -> str:
    """The sentence that goes with every list of lanes: how far a lane's number moves with
    nothing behind it. "" when there are not two lanes with a number to compare."""
    chance = by_chance(total, lanes)
    if chance is None or sum(1 for r in lanes if r.recorded) < 2:
        return ""
    n, x = chance
    return (
        "One week is little. By chance alone a lane's number over "
        f"{_cards(n).replace('card', 'slot')} moves by about {x:.1f} either way."
    )


def text(rows: Sequence[LaneWeek], *, so_far: bool = False) -> str:
    """A board in words, for Telegram. `so_far` marks a week that is still running."""
    if not rows:
        return ""
    total, lanes = rows[0], list(rows[1:])
    head = (
        f"This week so far ({_span(total.week)})"
        if so_far
        else f"Scoreboard, week of {_span(total.week)}"
    )
    lines = [
        head,
        f"{_cards(total.slots)} shown, {total.rated} rated, {total.useful} useful: "
        f"{total.per_slot:.2f} confirmed per slot.",
    ]
    if lanes:
        lines += [
            "",
            "By lane: useful cards of its slots, then those against what the cards it pushed "
            "out were expected to bring.",
        ]
    for r in lanes:
        if not r.recorded:
            against = "no record of what it pushed out"
        elif r.recorded < r.slots:
            against = f"{_signed(r.diff)} over {r.recorded} of them"
        else:
            against = _signed(r.diff)
        lines.append(
            f"{lane_name(r.lane)}: {r.useful} of {r.slots} ({r.per_slot:.2f} per slot), {against}"
        )
    tail = []
    if total.recorded:
        over = (
            f" over {total.recorded} of the {total.slots} slots"
            if total.recorded < total.slots
            else ""
        )
        tail.append(f"All lanes together: {_signed(total.diff)}{over}.")
    if chance := _chance_words(total, lanes):
        tail.append(chance)
    return "\n".join(lines + ([""] + tail if tail else []))


def line(lib: Library, now: datetime | None = None) -> str | None:
    """One line for the digest and /status: the latest board, or None when there is none. With
    `now`, also None once that board is older than `STALE`: no card went out the week after,
    or the scoreboard was switched off, and last week's line would be an old one. A best and a
    worst lane are never named without how far a lane moves by chance."""
    rows = board(lib)
    if not rows:
        return None
    total, lanes = rows[0], [r for r in rows[1:] if r.recorded]
    if now is not None:
        made = lib.db.execute(
            "SELECT MAX(made_at) AS at FROM lane_weeks WHERE week = ?", (total.week,)
        ).fetchone()
        at = _when(made["at"])
        if at is None or now - at > STALE:
            return None
    out = (
        f"Scoreboard, week of {_span(total.week)}: {total.useful} of {_cards(total.slots)} "
        f"useful ({total.per_slot:.2f} per slot)."
    )
    if len(lanes) > 1:
        best, worst = lanes[0], lanes[-1]
        out += (
            f" Best against what its cards pushed out: {lane_name(best.lane)} "
            f"({_signed(best.diff)}). Worst: {lane_name(worst.lane)} ({_signed(worst.diff)}). "
            f"{_chance_words(total, lanes)}"
        )
    return out


def report(lib: Library, tz: tzinfo, now: datetime, more: Sequence[str] = ()) -> str:
    """What `/score` says: the latest board, then the running week, then `more` (what the
    lanes earned by it, shares.py), and when it was counted."""
    parts = [text(board(lib))]
    parts.append(text(tally(lib, tz, week_of(now.astimezone(tz).date()), now), so_far=True))
    said = [p for p in (*parts, *more) if p]
    if not said:
        return (
            "No scoreboard yet. The first one is made on the Monday after a week in which cards "
            "went out."
        )
    at = now.astimezone(tz)
    clock = at.strftime("%I:%M %p").lstrip("0")
    said.append(f"Counted by the scout run of {at:%a %b} {at.day}, {clock}.")
    return "\n\n".join(said)


def report_on_file(lib: Library) -> str:
    """What the last scout run wrote for `/score` ("" before the first)."""
    return lib.get_cursor(REPORT_CURSOR) or ""


def run(
    lib: Library, cfg: ScoreboardConfig, tz: tzinfo, now: datetime, more: Sequence[str] = ()
) -> dict[str, Any]:
    """The scout job's step: make the boards that are due and write what `/score` says, with
    `more` after the boards. Same contract as the watch lanes: {"summary", "push"}, with a
    push only when a board was made in this run. The summary names no lane: it goes into the
    job's log."""
    if not cfg.enabled:
        lib.set_cursor(REPORT_CURSOR, "")
        return {"summary": {"enabled": False}}
    made = close_weeks(lib, tz, now)
    lib.set_cursor(REPORT_CURSOR, report(lib, tz, now, more))
    running = tally(lib, tz, week_of(now.astimezone(tz).date()), now)
    out: dict[str, Any] = {"summary": {"made": made}}
    if running:
        out["summary"]["this_week"] = {
            "slots": running[0].slots,
            "rated": running[0].rated,
            "useful": running[0].useful,
            "recorded": running[0].recorded,
        }
    if made:
        total = board(lib, made[-1])[0]
        out["push"] = (
            f"Scoreboard, week of {_span(total.week)}",
            f"{_cards(total.slots)} shown, {total.rated} rated, {total.useful} useful: "
            f"{total.per_slot:.2f} confirmed per slot. Send /score in Telegram for the lanes.",
        )
    return out
