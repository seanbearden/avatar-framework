"""What it earns, second piece: dollars for exploration.

In the brainstorm the avatar's reward for the owner's gain was credits first. The scoreboard counts
his gain in cards he rated useful. This module turns that count into an allowance in dollars,
once a week, and spends it on looks: vetting calls on items the ranked slots did not reach.

The allowance
    With the week's board (scoreboard.py) the scout job writes down, once,

        allowance = min(ceiling, floor + usd_per_useful * U),

    U being the cards shown in the week just ended that he rated useful. It is what the looks
    may cost until the next allowance is made, a week later. What is left of the old one is
    gone then: a good week earns the next week's looks, and nothing piles up. The three numbers
    are settings (`vetting.allowance` in config/models.yaml), the ceiling has a ceiling of its
    own in caps.py, and every look is a call inside the spend caps like any other.

The looks
    A look is one vetting call, about two cents. The ranked slots of a run take the best triage
    scores of the whole library, so a lane that triage scores low is never read by the vetter:
    its cards are shown as "not vetted" at best, behind every vetted card. The looks are for
    what the ranked slots do not reach, and each goes where a look may be worth most.

    For every lane with an item waiting, two shares are counted over the last `window_weeks`:
    of the looks the lane got, how many the vetter passed; and of the lane's vetted cards he
    was shown, how many he rated useful. The worth of a look in the lane is the product of
    the upper ends of the two,

        worth = upper(passed, looks) * upper(useful, cards),

    upper(k, n) being the upper end of the Wilson interval for a share of k in n at Z standard
    deviations, and 1 when n is 0. It is the chance, read as kindly as the record allows, that
    a look in the lane ends in a card he rates useful. The next look goes to the lane where
    that is highest, for its best waiting item by triage score, and the lane's record is
    brought up to date before the look after it. Of lanes that are level the one with fewer
    looks goes first, then the one whose waiting item triage scored higher.

    Why the upper end and not the share itself: a lane without a look and without a card has
    no share, and the upper end of nothing known is 1, so what is least known is tried first.
    Every look the vetter turns down, and every card he does not find useful, takes the
    lane's upper end down, by much while its record is short and by little once it is long.
    A lane that keeps failing falls behind, and is tried again when its old looks have left
    the window. (With none of n looks passed the upper end is Z * Z / (n + Z * Z): 0.31 after
    six.) docs/want.md has the derivation, and what a simulation says of this rule and of
    four others.

    An item waits for a look when the vetter has not read it, triage scored it at or over the
    vetting bar, he has not seen or rated it, and no other agent sent it. (Those links have
    slots of their own and a limit per sender. They must not be a way to spend this.)

    While the week's goal is open (goal.py), every other look goes to the goal's lane first,
    up to the number the goal was set with. Such a look is paid, paced and written down like
    any other, and `goal_looks` says which ones they were.

The pace
    An allowance is spread over its week: by any run it may have spent the share of it that
    matches the share of the week gone by, counted in looks at what a look has cost of late.
    Every look is also held to what is left of the allowance by the ledger's own rule, that a
    call may start only if its worst case fits (`Ledger.within`). So the looks stop short of
    the allowance, by up to one look's worst case, and not past it.

Every look is written down (`earned_looks`): the item, its lane, the lane's record that sent
the look there, what the vetter said and what the call cost. `/score` says what the looks
found, and sets the cards they led to against what the cards those pushed out were expected to
bring, as the scoreboard does for a lane. It names a price for a useful card more only when
that difference is larger than chance alone makes it.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, tzinfo
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from . import goal
from .caps import ALLOWANCE_MAX_LOOKS_PER_RUN, ALLOWANCE_MAX_USD_PER_WEEK
from .clock import parse_ts, utc_iso, week_span
from .errtext import error_text
from .failkind import failed_as
from .interests import InterestModel
from .judges.triage import JudgeError, TriageJudge
from .judges.turns import MAX_CONSECUTIVE_ERRORS
from .judges.vet import PASSED, VetJudge
from .ledger import BudgetExceeded, money
from .library import Library, Waiting, on_trial
from .scoreboard import ALL, GRACE, MATURE, NO_LANE, Slot, board, lane_name, slots, tally
from .shares import due

MODEL = "useful-count@1"
REASON = "earned"  # what the escalation log calls a look
Z = 1.645  # how far up its range a share is read: the one-sided 95% point of a normal
STALE = timedelta(days=15)  # an allowance older than this is not spent: nothing renewed it
LOOK_USD = 0.02  # what a look is taken to cost before any vetting call is on record
RECENT = 30  # vetting calls the cost of a look is averaged over
OUT_OF_TIME = "out of time"
USED_UP = "the next look does not fit under what is left of the allowance"
NEVER = datetime.min.replace(tzinfo=UTC)
HOURS = int(MATURE.total_seconds() // 3600)  # how long he has had a card before it counts
# A look this old has had its outcome: the card it led to on its day has been his for `MATURE`.
SETTLED = MATURE + timedelta(days=1)


class AllowanceConfig(BaseModel):
    """`vetting.allowance` in config/models.yaml."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    # A week's allowance: floor_usd + usd_per_useful for every card of the week before that he
    # rated useful, and never more than ceiling_usd (nor than caps.py allows).
    floor_usd: float = Field(default=0.20, ge=0.0, le=ALLOWANCE_MAX_USD_PER_WEEK)
    usd_per_useful: float = Field(default=0.02, ge=0.0, le=1.0)
    ceiling_usd: float = Field(default=1.50, ge=0.0, le=ALLOWANCE_MAX_USD_PER_WEEK)
    # The most looks one run makes, whatever is left.
    looks_per_run: int = Field(default=12, ge=0, le=ALLOWANCE_MAX_LOOKS_PER_RUN)
    # How far back a lane's looks and cards count for the worth of a look there, and how far
    # back `/score` adds up what the looks found.
    window_weeks: int = Field(default=8, ge=1, le=52)
    # The looks never take more of a run than this.
    budget_seconds: float = Field(default=180.0, gt=0.0, le=900.0)


# ---- the allowance of a week -----------------------------------------------------------------


@dataclass(frozen=True)
class Allowance:
    id: int
    week: str  # the week it was earned in
    useful: int
    slots: int
    usd: float
    floor_usd: float
    usd_per_useful: float
    ceiling_usd: float
    made_at: datetime
    next_due: datetime  # from when the next one is due

    @property
    def uncapped(self) -> float:
        """What the rule gave before the ceiling."""
        return self.floor_usd + self.usd_per_useful * self.useful


def income(useful: int, cfg: AllowanceConfig) -> float:
    """What `useful` cards rated useful in a week earn for the next."""
    earned = cfg.floor_usd + cfg.usd_per_useful * max(0, useful)
    return round(min(earned, cfg.ceiling_usd, ALLOWANCE_MAX_USD_PER_WEEK), 4)


def _row(r: Any) -> Allowance | None:
    made, nxt = parse_ts(r["made_at"]), parse_ts(r["next_due"])
    if made is None or nxt is None:
        return None
    return Allowance(
        int(r["id"]),
        str(r["week"]),
        int(r["useful"]),
        int(r["slots"]),
        float(r["usd"]),
        float(r["floor_usd"]),
        float(r["usd_per_useful"]),
        float(r["ceiling_usd"]),
        made,
        nxt,
    )


def latest(lib: Library) -> Allowance | None:
    """The newest allowance on file, whatever its age."""
    r = lib.db.execute("SELECT * FROM allowances ORDER BY week DESC LIMIT 1").fetchone()
    return None if r is None else _row(r)


def current(lib: Library, now: datetime) -> Allowance | None:
    """The allowance that is being spent: the newest, unless it is older than `STALE`."""
    a = latest(lib)
    return None if a is None or now - a.made_at > STALE else a


def next_due(tz: tzinfo, week: date) -> datetime:
    """From when the allowance after the one earned in `week` is due: the end of the week
    after it, on his clock, and the day of grace the board waits for his ratings."""
    last = week + timedelta(days=14)
    return datetime(last.year, last.month, last.day, tzinfo=tz) + GRACE


def make(lib: Library, cfg: AllowanceConfig, tz: tzinfo, now: datetime) -> Allowance | None:
    """Write down what the latest week that has ended earned, once. None when it is on file
    already. The count is the week's board when that is on file, and the same count taken now
    when it is not (the board is made in this run, after this). A week without a card earns
    the floor."""
    week = due(tz, now)
    on_file = lib.db.execute(
        "SELECT 1 FROM allowances WHERE week = ? LIMIT 1", (week.isoformat(),)
    ).fetchone()
    if on_file is not None:
        return None
    rows = board(lib, week.isoformat()) or tally(lib, tz, week, now)
    total = next((r for r in rows if r.lane == ALL), None)
    useful, shown = (total.useful, total.slots) if total is not None else (0, 0)
    with lib.db:
        inserted = lib.db.execute(
            "INSERT INTO allowances (week, useful, slots, usd, floor_usd, usd_per_useful, "
            "ceiling_usd, made_at, next_due, model) VALUES (?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(week) DO NOTHING",
            (
                week.isoformat(),
                useful,
                shown,
                income(useful, cfg),
                cfg.floor_usd,
                cfg.usd_per_useful,
                min(cfg.ceiling_usd, ALLOWANCE_MAX_USD_PER_WEEK),
                utc_iso(now),
                utc_iso(next_due(tz, week)),
                MODEL,
            ),
        )
    if not inserted.rowcount:
        return None
    r = lib.db.execute("SELECT * FROM allowances WHERE week = ?", (week.isoformat(),)).fetchone()
    return _row(r)


def spent(lib: Library, a: Allowance) -> float:
    r = lib.db.execute(
        "SELECT COALESCE(SUM(usd), 0) AS usd FROM earned_looks WHERE allowance_id = ?", (a.id,)
    ).fetchone()
    # Looks a stopped job paid for and never wrote down (look_starts): their calls are in costs.
    cut = lib.db.execute(
        "SELECT COALESCE(SUM(c.usd), 0) AS usd FROM look_starts s JOIN costs c "
        "ON c.id > s.cost_from AND c.run_id = s.run_id AND c.item_id = s.item_id "
        "WHERE s.allowance_id = ?",
        (a.id,),
    ).fetchone()
    return float(r["usd"]) + float(cut["usd"])


def share_gone(a: Allowance, now: datetime) -> float:
    """The share of an allowance's week that has gone by, from 0 when it was made to 1 when
    the next one is due."""
    whole = (a.next_due - a.made_at).total_seconds()
    if whole <= 0:
        return 1.0
    return min(1.0, max(0.0, (now - a.made_at).total_seconds() / whole))


def look_usd(lib: Library) -> float:
    """What a look has cost of late: the mean of the last vetting calls on record."""
    paid = [
        float(r["usd"])
        for r in lib.db.execute(
            "SELECT usd FROM escalations WHERE outcome = 'judged' AND usd > 0 "
            "ORDER BY id DESC LIMIT ?",
            (RECENT,),
        )
    ]
    return sum(paid) / len(paid) if paid else LOOK_USD


def looks_now(a: Allowance, paid: float, now: datetime, cfg: AllowanceConfig, each: float) -> int:
    """How many looks this run may make, `paid` being what the allowance has cost so far: what
    it may have spent by now less that, in looks at `each`."""
    room = a.usd * share_gone(a, now) - paid
    if room <= 0 or each <= 0:
        return 0
    return min(cfg.looks_per_run, int(room / each + 1e-9))


# ---- where the looks go ----------------------------------------------------------------------


def upper(k: int, n: int, z: float = Z) -> float:
    """The upper end of the Wilson interval for a share of k in n: the largest share for which
    k of n is still within z standard deviations of what that share would give. 1 when n is 0."""
    if n <= 0:
        return 1.0
    p = min(1.0, max(0.0, k / n))
    spread = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return min(1.0, (p + z * z / (2.0 * n) + spread) / (1.0 + z * z / n))


@dataclass
class Lane:
    """A lane with items waiting for a look, and its record as the looks are dealt."""

    lane: str
    waiting: list[Waiting]  # the best by triage first; a look reads its item whole
    scores: list[float]  # triage's score of each
    looks: int = 0  # looks of the last weeks that the vetter answered
    passed: int = 0  # of those, the items it passed
    cards: int = 0  # the lane's vetted cards of the last weeks that he has had time to rate
    useful: int = 0  # of those, the ones he rated useful

    @property
    def worth(self) -> float:
        """What a look here may be worth: the chance, at the upper end of what the record
        allows, that the vetter passes the item, times the same for his rating of the card."""
        return upper(self.passed, self.looks) * upper(self.useful, self.cards)

    def took(self, verdict: str | None) -> None:
        """Its first waiting item got a look. A verdict of None is a look that failed: the
        item leaves the line of this run, and the record stays as it was."""
        self.waiting.pop(0)
        self.scores.pop(0)
        if verdict is not None:
            self.looks += 1
            self.passed += verdict in PASSED


def lanes_of(lib: Library, judge: str) -> dict[str, str]:
    """The lane of every item triage has filed: the problem its latest say names. A model on
    trial is not the judge (`on_trial`), so what it said is passed over."""
    out: dict[str, str] = {}
    for r in lib.db.execute(
        "SELECT item_id, problem_id, payload FROM judgements WHERE judge = ? ORDER BY id",
        (judge,),
    ):
        if not on_trial(r["payload"]):
            out[r["item_id"]] = str(r["problem_id"] or NO_LANE)
    return out


def records(
    lib: Library, now: datetime, weeks: int, lanes: Mapping[str, str]
) -> dict[str, tuple[int, int, int, int]]:
    """Every lane's record over the last `weeks` weeks: its looks that the vetter answered,
    how many of those it passed, the lane's vetted cards that he has had time to rate (the
    scoreboard's `MATURE`), and how many of those he rated useful. A card counts for the lane
    triage filed its item under, which is the lane a look is dealt for."""
    since = now - timedelta(weeks=weeks)
    out: dict[str, list[int]] = {}
    for r in lib.db.execute(
        "SELECT lane, looked_at, verdict FROM earned_looks WHERE outcome = 'judged' ORDER BY id"
    ):
        at = parse_ts(r["looked_at"])
        if at is not None and since <= at <= now:
            row = out.setdefault(r["lane"], [0, 0, 0, 0])
            row[0] += 1
            row[1] += r["verdict"] in PASSED
    for s in slots(lib, now):
        if s.label in PASSED and since <= s.at <= now - MATURE:
            row = out.setdefault(lanes.get(s.item_id, s.lane), [0, 0, 0, 0])
            row[2] += 1
            row[3] += s.useful
    return {lane: (row[0], row[1], row[2], row[3]) for lane, row in out.items()}


def line_up(
    lib: Library,
    vet: VetJudge,
    triage: TriageJudge,
    interests: InterestModel,
    now: datetime,
    cfg: AllowanceConfig,
    skip_sources: Collection[str] = (),
) -> dict[str, Lane]:
    """The lanes that have an item waiting for a look, each with its items, best first, and
    its record. An item whose look failed before goes behind the others of its lane, so that
    one bad page does not stop its lane."""
    fp = interests.fingerprint()
    scores = lib.scores(triage.name, f"{triage.version}+{fp}")
    lanes = lanes_of(lib, triage.name)
    seen = lib.seen_item_ids()
    failed = {
        r["item_id"]
        for r in lib.db.execute("SELECT item_id FROM earned_looks WHERE outcome = 'error'")
    }
    waiting: dict[str, list[Waiting]] = {}
    for item in lib.waiting(vet.name, f"{vet.version}+{fp}"):
        if item.id not in scores or scores[item.id] < vet.min_triage_score:
            continue
        if item.source in skip_sources or item.id in seen:
            continue
        waiting.setdefault(lanes.get(item.id, NO_LANE), []).append(item)
    record = records(lib, now, cfg.window_weeks, lanes)
    out: dict[str, Lane] = {}
    for lane, items in waiting.items():
        items.sort(key=lambda i: (i.id in failed, -scores[i.id], i.id))
        out[lane] = Lane(lane, items, [scores[i.id] for i in items], *record.get(lane, ()))
    return out


def choose(lanes: Iterable[Lane]) -> Lane | None:
    """The lane the next look goes to: where a look may be worth most. Of lanes that are
    level, the one with fewer looks, then the one whose waiting item triage scored higher.
    None when nothing waits."""
    open_ = [x for x in lanes if x.waiting]
    return min(open_, key=lambda x: (-x.worth, x.looks, -x.scores[0], x.lane), default=None)


# ---- the looks of a run ----------------------------------------------------------------------


def spend(
    lib: Library,
    vet: VetJudge,
    triage: TriageJudge,
    interests: InterestModel,
    run_id: str,
    *,
    now: datetime | None = None,
    skip_sources: Collection[str] = (),
    time_left: Callable[[], float | None] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Make this run's looks. `time_left` says how many seconds the calling job can still
    spare (None when it has no limit); the looks also stop at their own `budget_seconds`.
    The summary names no lane: it goes into the job's log."""
    cfg = getattr(vet, "allowance", None)
    if cfg is None or not cfg.enabled:
        return {"enabled": False}
    now = now or datetime.now(UTC)
    a = current(lib, now)
    if a is None:
        return {"looks": 0, "why": "no allowance to spend"}
    paid = spent(lib, a)
    left = a.usd - paid
    out: dict[str, Any] = {
        "looks": 0,
        "of": looks_now(a, paid, now, cfg, look_usd(lib)),
        "skipped": 0,
        "usd": 0.0,
        "verdicts": {},
        "stopped": None,
    }
    fp = interests.fingerprint()
    started = clock()
    streak = 0
    lanes = line_up(lib, vet, triage, interests, now, cfg, skip_sources) if out["of"] else {}
    # The week's goal, while it is open: every other look is its lane's (goal.py). Whatever
    # goes wrong there costs the goal its looks, and the looks go where they always go.
    target: goal.Aim | None = None
    if lanes:
        try:
            target = goal.aim(lib, now)
        except Exception as exc:  # noqa: BLE001
            out["goal"] = {"error": error_text(exc, 160)}
    for _ in range(out["of"]):
        lane = choose(lanes.values())
        if lane is None:
            break
        # The goal's turn. Not when the look is its lane's anyway, and not when it would be
        # taken from the goal's twin, which keeps every look it has coming.
        for_goal = False
        if target is not None and target.look_due() and lane.lane not in (target.lane, target.twin):
            mine = lanes.get(target.lane)
            if mine is not None and mine.waiting:
                lane, for_goal = mine, True
        spare = time_left() if time_left is not None else None
        if clock() - started >= cfg.budget_seconds or (spare is not None and spare <= 0):
            out["stopped"] = OUT_OF_TIME
            break
        item, score = lib.get_item(lane.waiting[0].id), lane.scores[0]
        assert item is not None  # items are never deleted
        why = (lane.worth, lane.looks, lane.passed, lane.cards, lane.useful)
        log: dict[str, Any] = {
            "run_id": run_id,
            "item_id": item.id,
            "from_judge": triage.name,
            "from_version": f"{triage.version}+{fp}",
            "from_score": score,
            "to_judge": vet.name,
            "to_version": f"{vet.version}+{fp}",
            "reason": REASON,
        }
        before = vet.ledger.job_spent
        j = None
        with lib.db:  # saved before the call: a job stopped mid-look still owes what it paid
            start = lib.db.execute(
                "INSERT INTO look_starts (allowance_id, run_id, item_id, cost_from) "
                "VALUES (?,?,?,(SELECT COALESCE(MAX(id), 0) FROM costs))",
                (a.id, run_id, item.id),
            ).lastrowid
        try:
            with vet.ledger.within(left):
                j = vet.judge(item, interests)
        except BudgetExceeded as exc:
            if vet.ledger.job_spent == before:  # refused before any call: nothing was paid
                with lib.db:
                    lib.db.execute("DELETE FROM look_starts WHERE id = ?", (start,))
            # Out here the purse is gone, so this is the room the caps alone leave. A cap
            # that refuses is written down as one; an allowance that is used up is not.
            if left < vet.ledger.headroom():
                out["stopped"] = USED_UP
            else:
                lib.add_escalation(**log, outcome="refused_budget")
                out["stopped"] = f"budget: {exc}"
            break
        except JudgeError as exc:
            lib.add_escalation(**log, outcome=failed_as(exc))
            out["skipped"] += 1
            streak += 1
            if streak >= MAX_CONSECUTIVE_ERRORS:
                out["stopped"] = f"{streak} failures in a row, last: {exc}"
        cost = vet.ledger.job_spent - before  # a call whose answer could not be read is paid too
        verdict = None
        if j is not None:
            streak = 0
            j.payload["escalated_for"] = REASON
            verdict = str(j.payload["verdict"])
        # The charge and the verdict are one commit: a run killed between two would leave a paid
        # look that the allowance never sees, of an item that is not looked at again.
        with lib.db:
            lib.db.execute("DELETE FROM look_starts WHERE id = ?", (start,))
            lib.db.execute(
                "INSERT INTO earned_looks (allowance_id, looked_at, run_id, item_id, lane, worth, "
                "lane_looks, lane_passed, lane_cards, lane_useful, triage_score, outcome, "
                "verdict, usd) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (a.id, utc_iso(now), run_id, item.id, lane.lane)
                + why
                + (score, "judged" if j is not None else "error", verdict, cost),
            )
            if j is not None:
                lib.add_judgement(j, run_id)  # commits both
        if j is not None:
            lib.add_escalation(
                **log, outcome="judged", to_score=j.score, verdict=verdict, usd=j.cost_usd
            )
            out["looks"] += 1
            out["verdicts"][verdict] = out["verdicts"].get(verdict, 0) + 1
        if target is not None:
            target.looks_all += 1
        if target is not None and for_goal:
            target.looks += 1
            told = out.setdefault("goal", {})
            told["looks"] = told.get("looks", 0) + 1
            try:
                goal.note_look(
                    lib,
                    week=target.week,
                    run_id=run_id,
                    item_id=item.id,
                    lane=lane.lane,
                    verdict=verdict,
                    now=now,
                )
            except Exception as exc:  # noqa: BLE001 - the look is made and paid either way
                told["error"] = error_text(exc, 160)
        lane.took(verdict)
        left -= cost
        out["usd"] += cost
        if out["stopped"]:
            break
    out["usd"] = round(out["usd"], 6)
    out["left"] = round(max(0.0, left), 6)
    return out


# ---- what he reads ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Found:
    """What a set of looks came to."""

    looks: int
    usd: float
    passed: int  # the vetter said worth a look or thin evidence
    settled_usd: float  # what the looks cost that are old enough to have had their outcome
    shown: int  # cards those led to that he has had time to rate
    useful: int  # of those, rated useful
    recorded: int  # of the shown, cards with a record of what they pushed out
    diff: float  # over those: useful, less what the cards they pushed out were expected to bring
    chance: float  # how far `diff` moves by chance alone: two standard deviations
    by_lane: dict[str, int]

    @property
    def price(self) -> float | None:
        """What a useful card more has cost in looks. None unless every card has a record of
        what it pushed out and the cards beat those by more than chance alone would."""
        if not self.recorded or self.recorded < self.shown or self.diff <= self.chance:
            return None
        return self.settled_usd / self.diff


def found(lib: Library, now: datetime, *, allowance: int | None = None, weeks: int = 0) -> Found:
    """What the looks of one allowance, or of the last `weeks` weeks, came to.

    A card counts once he has had time to rate it (the scoreboard's `MATURE`), and only the
    card of a look that is `SETTLED`, so that the looks whose cards are counted are the looks
    whose cost is. It is set against the card it pushed out as the scoreboard does it: an
    item the vetter passed goes ahead of every card that is not vetted, so the card it led to
    took a slot from another. `chance` is two standard deviations of that sum for cards that
    are worth what the pushed-out ones were expected to bring: each card's own draw, and how
    well each expectation is known. One estimate stands behind every pushed-out card of a
    label, so within a label those uncertainties add up, and across labels in squares."""
    rows = list(lib.db.execute("SELECT * FROM earned_looks ORDER BY id"))
    if allowance is not None:
        rows = [r for r in rows if r["allowance_id"] == allowance]
    else:
        since = now - timedelta(weeks=weeks)
        rows = [r for r in rows if since <= (parse_ts(r["looked_at"]) or NEVER) <= now]
    old = [r for r in rows if (parse_ts(r["looked_at"]) or now) <= now - SETTLED]
    passed = {r["item_id"] for r in old if r["verdict"] in PASSED}
    cards: dict[str, Slot] = {}
    for s in slots(lib, now):
        if s.item_id in passed and s.at <= now - MATURE:
            cards.setdefault(s.item_id, s)  # the card the look led to: its first
    told = [(s, float(s.pushed_out)) for s in cards.values() if s.pushed_out is not None]
    draws = 0.0
    unsure: dict[str, float] = {}
    for s, e in told:
        draws += max(0.0, e * (1.0 - e))
        unsure[s.pushed_label] = unsure.get(s.pushed_label, 0.0) + s.pushed_sd
    by_lane: dict[str, int] = {}
    for r in rows:
        by_lane[r["lane"]] = by_lane.get(r["lane"], 0) + 1
    return Found(
        looks=len(rows),
        usd=sum(float(r["usd"]) for r in rows),
        passed=len({r["item_id"] for r in rows if r["verdict"] in PASSED}),
        settled_usd=sum(float(r["usd"]) for r in old),
        shown=len(cards),
        useful=sum(s.useful for s in cards.values()),
        recorded=len(told),
        diff=sum(int(s.useful) - e for s, e in told),
        chance=2.0 * math.sqrt(draws + sum(x * x for x in unsure.values())),
        by_lane=by_lane,
    )


def _n(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def text(lib: Library, tz: tzinfo, now: datetime, cfg: AllowanceConfig | None = None) -> str:
    """The part of `/score` about the allowance: what the last week earned, what the looks of
    it have cost and where they went, and what the looks of the last weeks found. "" before
    the first allowance."""
    a = latest(lib)
    if a is None:
        return ""
    at = a.made_at.astimezone(tz)
    head = f"Exploration allowance, made {at:%a %b} {at.day}"
    if now - a.made_at > STALE:
        head += " (too old to be spent: no look is made until there is a new one)"
    cents = f"{a.usd_per_useful * 100:g} cent{'' if a.usd_per_useful == 0.01 else 's'}"
    earned = (
        f"{money(a.usd)} for extra looks by the vetter until the next one is due: "
        f"{money(a.floor_usd)} as the floor and {cents} for each of the "
        f"{_n(a.useful, 'card')} you rated useful in the week of {week_span(a.week)}."
    )
    if a.uncapped > a.usd + 1e-9:
        earned += f" That came to {money(a.uncapped)}, and the ceiling is {money(a.usd)}."
    lines = [head, earned]
    mine = found(lib, now, allowance=a.id)
    if mine.looks:
        lanes = ", ".join(
            f"{lane_name(lane)} {n}"
            for lane, n in sorted(mine.by_lane.items(), key=lambda kv: (-kv[1], lane_name(kv[0])))
        )
        # Looks that went to the week's goal's lane ahead of the rule (goal.py).
        aimed = lib.db.execute(
            "SELECT COUNT(*) FROM earned_looks e WHERE e.allowance_id = ? AND EXISTS "
            "(SELECT 1 FROM goal_looks g WHERE g.run_id = e.run_id AND g.item_id = e.item_id)",
            (a.id,),
        ).fetchone()[0]
        rule = "the lane where a look may be worth most by the lanes' records"
        went = f"Each went to {rule}"
        if aimed:
            went = f"{aimed} of them went to the lane of the week's goal first, and the others to {rule}"
        lines.append(f"{_n(mine.looks, 'look')} so far cost {money(mine.usd)}. {went}: {lanes}.")
    else:
        lines.append("No look has been paid from it yet.")
    weeks = (cfg or AllowanceConfig()).window_weeks
    all_ = found(lib, now, weeks=weeks)
    if all_.looks:
        said = (
            f"In the last {_n(weeks, 'week')} {_n(all_.looks, 'look')} cost {money(all_.usd)}. "
            f"The vetter passed {all_.passed} of the items it read."
        )
        if all_.shown:
            said += (
                f" You have had {_n(all_.shown, 'card')} from those for {HOURS} hours or more, "
                f"and rated {all_.useful} useful."
            )
        if all_.recorded:
            over = f" over {all_.recorded} of them" if all_.recorded < all_.shown else ""
            said += (
                f" Against what the cards they pushed out were expected to bring, that is "
                f"{all_.diff:+.2f}{over}, a number that chance alone moves by about "
                f"{all_.chance:.1f} either way."
            )
        if all_.price is not None:
            said += f" So a useful card more has cost about {money(all_.price)} of looks."
        lines.append(said)
    return "\n".join(lines)


def line(lib: Library, now: datetime) -> str | None:
    """One line for the digest and /status. None when no allowance is being spent."""
    a = current(lib, now)
    if a is None:
        return None
    mine = found(lib, now, allowance=a.id)
    said = (
        f"Exploration allowance: {money(a.usd)} for this week, earned by "
        f"{_n(a.useful, 'useful rating')}."
    )
    if not mine.looks:
        return f"{said} No look has been paid from it yet."
    return (
        f"{said} {_n(mine.looks, 'extra look')} so far cost {money(mine.usd)} "
        "(/score has the lanes)."
    )


def run(lib: Library, cfg: AllowanceConfig, tz: tzinfo, now: datetime) -> dict[str, Any]:
    """The scout job's part, in the scoreboard's step: write down the allowance that is due,
    and say what `/score` adds about it. The summary names no lane: it goes into the job's
    log."""
    if not cfg.enabled:
        return {"summary": {"enabled": False}, "text": ""}
    made = make(lib, cfg, tz, now)
    a = latest(lib)
    summary: dict[str, Any] = {"made": made is not None}
    if a is not None:
        summary |= {"week": a.week, "useful": a.useful, "usd": a.usd}
        summary["spent"] = round(spent(lib, a), 6)
    return {"summary": summary, "text": text(lib, tz, now, cfg)}
