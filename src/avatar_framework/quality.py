"""How good the scout is, measured on its owner's ratings.

Three questions, each answered with a 95% interval, because the first ratings say very little:

1. Of the finds you rated, how many were useful? (Wilson interval)
2. Of what the scout left out, how many would have been useful? Nobody rates what they were never
   shown, so this needs a random draw of it: `left_out`. The difference between 1 and 2 is what the
   scout's choosing is worth (Newcombe's interval for a difference, from the two Wilson ones).
3. Does a higher score mean a better find? For each step, the chance that a useful find scored
   above one that was not (AUC; 0.5 is a coin toss), with Newcombe's score interval ("Confidence
   intervals for an effect size measure based on the Mann-Whitney statistic. Part 2", 2006,
   method 5), which still says something when the two groups are small or do not overlap.

A find counts as it stood when you last rated it: later judgements, and those of a model on trial,
change nothing. "Knew it" and "wrong" count as not useful.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from research_scout.evaluate import auc, wilson
from research_scout.library import Library, on_trial
from research_scout.models import Item

Z = 1.96


@dataclass(frozen=True)
class Share:
    useful: int
    rated: int

    @property
    def value(self) -> float:
        return self.useful / self.rated if self.rated else 0.0

    @property
    def interval(self) -> tuple[float, float]:
        return wilson(self.useful, self.rated, Z)


@dataclass(frozen=True)
class Order:
    """Whether a step's score puts the useful finds first."""

    step: str
    useful: int
    other: int
    auc: float
    interval: tuple[float, float]


@dataclass(frozen=True)
class Quality:
    finds: Share
    left_out: Share
    knew_it: int  # among the finds
    wrong: int
    order: list[Order]

    @property
    def gain(self) -> tuple[float, float, float] | None:
        """Share useful among finds minus share useful among what was left out: (value, low,
        high). None until both have been rated."""
        a, b = self.finds, self.left_out
        if not a.rated or not b.rated:
            return None
        (la, ua), (lb, ub) = a.interval, b.interval
        d = a.value - b.value
        return (
            d,
            d - math.hypot(a.value - la, ub - b.value),
            d + math.hypot(ua - a.value, b.value - lb),
        )


def auc_interval(a: float, m: int, n: int) -> tuple[float, float]:
    """The values t of the true AUC for which |a - t| is within Z standard errors at t."""
    half = (m + n) / 2 - 1

    def outside(t: float) -> bool:
        spread = 1 + half * ((1 - t) / (2 - t) + t / (1 + t))
        return (a - t) ** 2 > Z * Z * t * (1 - t) * spread / (m * n)

    def edge(end: float) -> float:
        if a == end:
            return end
        out, within = end, a
        for _ in range(50):
            mid = (out + within) / 2
            out, within = (mid, within) if outside(mid) else (out, mid)
        return within

    return edge(0.0), edge(1.0)


def _found(last: dict[str, tuple[float, str]]) -> str | None:
    """The step an item was a find at, given each judge's last (score, verdict) on it, or None if
    it was left out. The rule of `Scout.finds`."""
    if any(verdict == "drop" for _, verdict in last.values()):
        return None
    others = [step for step in last if step not in ("vet", "triage")]
    return next((s for s in ("vet", "triage", *others) if s in last and last[s][0] > 0), None)


def _standing(
    lib: Library, until: Callable[[str], str | None]
) -> dict[str, dict[str, tuple[float, str]]]:
    """Item id -> judge -> its last (score, verdict) by `until(item id)`, a time; "" for no limit,
    None to pass the item over."""
    out: dict[str, dict[str, tuple[float, str]]] = {}
    for r in lib.db.execute(
        "SELECT item_id, judge, score, payload, created_at FROM judgements ORDER BY id"
    ):
        limit = until(r["item_id"])
        if limit is None or (limit and r["created_at"] > limit) or on_trial(r["payload"]):
            continue
        payload = json.loads(r["payload"])
        out.setdefault(r["item_id"], {})[r["judge"]] = (
            float(r["score"]),
            str(payload.get("verdict") or ""),
        )
    return out


def measure(lib: Library) -> Quality:
    rated = {
        r["item_id"]: (r["ts"], r["kind"])
        for r in lib.db.execute("SELECT item_id, ts, kind FROM feedback ORDER BY id")
    }
    standing = _standing(lib, lambda i: rated[i][0] if i in rated else None)
    finds: list[str] = []
    left: list[str] = []
    scores: dict[str, tuple[list[float], list[float]]] = {}
    for item_id, last in standing.items():
        kind = rated[item_id][1]
        step = _found(last)
        (left if step is None else finds).append(kind)
        if step is not None:
            useful, other = scores.setdefault(step, ([], []))
            (useful if kind == "useful" else other).append(last[step][0])
    order = []
    for step, (useful, other) in scores.items():
        a = auc(useful, other)
        if a is not None:
            m, n = len(useful), len(other)
            order.append(Order(step, m, n, a, auc_interval(a, m, n)))
    return Quality(
        finds=Share(finds.count("useful"), len(finds)),
        left_out=Share(left.count("useful"), len(left)),
        knew_it=finds.count("knew_it"),
        wrong=finds.count("wrong"),
        order=order,
    )


def left_out(lib: Library, n: int, rng: random.Random | None = None) -> list[Item]:
    """`n` items the scout judged and left out, drawn at random from those you have not rated."""
    rated = lib.rated_item_ids()
    standing = _standing(lib, lambda i: None if i in rated else "")
    pool = sorted(i for i, last in standing.items() if _found(last) is None)
    drawn = (rng or random.Random()).sample(pool, min(n, len(pool)))
    return [item for i in drawn if (item := lib.get_item(i)) is not None]


def _range(low: float, high: float) -> str:
    return f"95% range {low:.0%} to {high:.0%}"


def lines(q: Quality) -> Iterator[str]:
    """What `avatar-scout score` prints."""
    if not q.finds.rated and not q.left_out.rated:
        yield "Nothing rated yet. Rate the finds as they come: avatar-scout rate ID useful"
        return
    if q.finds.rated:
        yield (
            f"Finds: {q.finds.useful} of {q.finds.rated} you rated were useful "
            f"({q.finds.value:.0%}, {_range(*q.finds.interval)})."
        )
        if q.knew_it or q.wrong:
            yield f"  Of the others, you knew {q.knew_it} already and called {q.wrong} wrong."
    if q.left_out.rated:
        yield (
            f"Left out: {q.left_out.useful} of {q.left_out.rated} you rated were useful "
            f"({q.left_out.value:.0%}, {_range(*q.left_out.interval)})."
        )
    else:
        yield "Left out: none rated, so what it misses is unknown. Try: avatar-scout finds --left-out 10"
    if q.gain:
        d, low, high = q.gain
        if low > 0:
            said = "Its choosing helps"
        elif high < 0:
            said = "Its choosing hurts: what it left out was useful more often"
        else:
            said = "Too early to say whether its choosing helps"
        yield f"  {said} (difference {100 * d:+.0f} points, 95% range {100 * low:+.0f} to {100 * high:+.0f})."
    for o in q.order:
        low, high = o.interval
        if low > 0.5:
            said = "a higher score does mean a better find"
        elif high < 0.5:
            said = "a higher score means a worse find"
        else:
            said = "too early to say whether its score means anything"
        yield (
            f"Order, {o.step}: a useful find scored above another {o.auc:.0%} of the time "
            f"({_range(low, high)}, a coin toss is 50%): {said}."
        )
