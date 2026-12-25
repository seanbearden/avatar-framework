"""What his useful ratings have in common: a second forecaster, tried beside the first.

tailwag.py forecasts his rating from a card's label alone. On 2026-12-25, after 35 rated
forecasts, that did no better than the base rate. This one also looks at what else was known
about the item when the forecast was made: who found it, which lane it is in, and the scores
the judges gave. It decides nothing. It is replayed on the same cards, and it says what has gone
with his useful ratings so far.

The model (`taste@1`)
    logit p = logit b + sum over j of w_j x_j,      w_j ~ Normal(0, sd^2)

    b is the base rate at that moment, (U + 1) / (N + 2), the one the first forecaster is held
    against. The features x_j are in `features`; a yes-or-no feature is 0 or 1, and a judge's
    score is (score - 0.5) / 0.25.

    How much features matter to him, sd, is not known, so four answers are kept side by side:
    0 (nothing matters: the base rate), 0.1, 0.3 and 0.7 (doubling the odds is ordinary). Each
    is weighed by how probable it makes his ratings so far (Laplace's approximation of the
    evidence), and the w used are the average. So it leaves the base rate only as far as his
    ratings pull it. A single fixed sd of 0.7 was tried first, in simulation, and learned from
    noise: with nothing to find it did worse than the base rate in 62% of histories of 400
    ratings. All of this was set on simulated ratings, before his were looked at with it.

The test
    Prequential (Dawid 1984): every rated forecast on file is made again from what the library
    held at the moment it was made, ratings and judgements both, and scored with the Brier score
    on his rating. The base rate and the first forecaster are scored on the same cards, and a
    difference counts as beyond noise at two standard errors, as in tailwag.py. That rule is for
    one look, and this is read daily: a switch would need the paired difference from the
    forecaster in use, under a rule that holds for repeated looks. A change to the model gets a
    new name, because a model changed after seeing its score has not passed this test.

What goes with a useful rating
    The w of a fit to all his ratings. Many features are looked at together, so one is called
    clear only beyond z = Phi^-1(1 - 0.025 / k), k being how many were looked at (Bonferroni).
    The others are leanings. None of it says why: a lane may do well because its cards wear a
    better label, and he chooses which cards to rate.

docs/want.md says how often this finds something that is there, and something that is not.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import TYPE_CHECKING, Any

from . import tailwag
from .library import on_trial

if TYPE_CHECKING:
    from .library import Library

MODEL = "taste@1"
PRIOR_SDS = (0.1, 0.3, 0.7)  # and 0
MIN_RATED = 30  # with fewer ratings nothing is said about what goes with them
MIN_SEEN = 3  # a source or a lane seen on fewer rated items is not named
SHOWN = 3  # how many features are named
ENOUGH = "it takes a few hundred ratings to be sure of one."
Features = dict[str, float]


# ---- what was known --------------------------------------------------------------------------


@dataclass
class Past:
    """The library as far as this needs it, to be asked how things stood at a given moment."""

    source: dict[str, str] = field(default_factory=dict)
    # item -> judge -> (created_at, payload, lane), oldest first
    judged: dict[str, dict[str, list[tuple[str, dict[str, Any], str]]]] = field(
        default_factory=dict
    )
    ratings: list[tuple[str, str, int]] = field(default_factory=list)  # (ts, item, useful)

    def known(self, made: str, item_id: str, n_all: int) -> int:
        """How many ratings, oldest first, the forecast of `item_id` was made from.

        A run that reads his taps and then makes forecasts stamps the forecasts with the time it
        started, which is before the time those taps are stamped with. `n_all`, the number of
        rated items the forecast had, is on file with it, so the cut is moved on until it has as
        many. It never reaches his rating of the item itself."""
        end = bisect_left(self.ratings, (made,))
        have = {i for _, i, _ in self.ratings[:end]}
        while len(have) < n_all and end < len(self.ratings) and self.ratings[end][1] != item_id:
            have.add(self.ratings[end][1])
            end += 1
        return end

    def rated(self, end: int | None = None) -> dict[str, tuple[str, int]]:
        """item -> (when, useful), his latest rating of each among the first `end` ratings."""
        return {item: (ts, y) for ts, item, y in self.ratings[:end]}

    def features(self, item_id: str, moment: str) -> Features:
        """What was known of the item at `moment`. A feature that is absent counts as 0."""
        x: Features = {f"it came from {self.source.get(item_id, '?')}": 1.0}
        now: dict[str, tuple[dict[str, Any], str]] = {}
        for judge, rows in self.judged.get(item_id, {}).items():
            if n := bisect_right([r[0] for r in rows], moment):
                now[judge] = rows[n - 1][1:]
        triage, vet = now.get("triage"), now.get("vet")
        last = vet or triage
        if last is None:
            return x
        if last[1]:
            x[f"it is in the lane {last[1]}"] = 1.0
        x["a judge found it relevant"] = _centred(last[0].get("relevance"))
        if triage:
            x["it looked sound at first read"] = _centred(triage[0].get("merit"))
        if vet:
            x["the vetter found the work credible"] = _centred(vet[0].get("work_credibility"))
            if (label := tailwag.label_of(vet[0].get("verdict"))) != "triaged":
                said = {"surface": "worth a look", "hold": "promising but thin"}[label]
                x[f"the vetter called it {said}"] = 1.0
        return x


def _centred(score: object) -> float:
    return (float(score) - 0.5) / 0.25 if isinstance(score, int | float) else 0.0


def past(lib: Library) -> Past:
    out = Past()
    wanted = (
        "(SELECT item_id FROM feedback UNION SELECT item_id FROM rating_forecasts)"  # what he saw
    )
    for r in lib.db.execute(f"SELECT id, source FROM items WHERE id IN {wanted}"):
        out.source[r["id"]] = r["source"]
    for r in lib.db.execute(
        "SELECT item_id, judge, created_at, payload, problem_id FROM judgements "
        f"WHERE judge IN ('triage', 'vet') AND item_id IN {wanted} ORDER BY created_at, id"
    ):
        if not on_trial(r["payload"]):
            row = (r["created_at"], json.loads(r["payload"] or "{}"), r["problem_id"] or "")
            out.judged.setdefault(r["item_id"], {}).setdefault(r["judge"], []).append(row)
    out.ratings = [
        (r["ts"], r["item_id"], int(r["kind"] == "useful"))
        for r in lib.db.execute("SELECT ts, item_id, kind FROM feedback ORDER BY ts, id")
    ]
    return out


# ---- the model -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Fit:
    base: float
    weights: Features
    sds: Features

    def p(self, x: Features) -> float:
        z = _logit(self.base) + sum(self.weights.get(k, 0.0) * v for k, v in x.items())
        return 1 / (1 + math.exp(-max(-30.0, min(30.0, z))))


def _logit(p: float) -> float:
    return math.log(p / (1 - p))


def fit(seen: list[tuple[Features, int]]) -> Fit:
    """The weights and their standard deviations, averaged over PRIOR_SDS."""
    base = (sum(y for _, y in seen) + 1) / (len(seen) + 2)
    names = sorted({k for x, _ in seen for k in x})
    if not names:
        return Fit(base, {}, {})
    import numpy as np

    X = np.array([[x.get(k, 0.0) for k in names] for x, _ in seen])
    y = np.array([float(u) for _, u in seen])
    offset, d = _logit(base), len(names)

    def at(w: Any, prior: float) -> tuple[float, Any]:
        z = offset + X @ w
        loss = float(np.sum(np.logaddexp(0.0, z) - y * z) + prior * (w @ w) / 2)
        return loss, 1 / (1 + np.exp(-np.clip(z, -30, 30)))

    # For "nothing matters" the weights are 0 and certain.
    ws, variances = [np.zeros(d)], [np.zeros(d)]
    evidence = [-at(np.zeros(d), 0.0)[0]]
    for sd in PRIOR_SDS:
        prior, w = 1 / sd**2, np.zeros(d)
        loss, p = at(w, prior)
        for _ in range(50):
            curve = prior * np.eye(d) + X.T @ (X * (p * (1 - p))[:, None])
            step = np.linalg.solve(curve, X.T @ (y - p) - prior * w)
            size = 1.0
            while (new := at(w + size * step, prior))[0] > loss and size > 1e-6:
                size /= 2
            w, (loss, p) = w + size * step, new
            if float(np.abs(size * step).max()) < 1e-6:
                break
        curve = prior * np.eye(d) + X.T @ (X * (p * (1 - p))[:, None])
        ws.append(w)
        variances.append(np.diag(np.linalg.inv(curve)))
        # Laplace's approximation of log P(ratings | sd).
        evidence.append(-loss - float(np.linalg.slogdet(curve)[1]) / 2 - d * math.log(sd))
    share = np.exp(np.array(evidence) - max(evidence))
    share /= share.sum()
    mean = share @ np.array(ws)
    spread = share @ (np.array(variances) + (np.array(ws) - mean) ** 2)
    return Fit(
        base,
        dict(zip(names, map(float, mean), strict=True)),
        dict(zip(names, map(float, np.sqrt(spread)), strict=True)),
    )


def _fit_first(seen: Past, end: int) -> Fit:
    return fit([(seen.features(i, ts), y) for i, (ts, y) in seen.rated(end).items()])


# ---- the test --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Trial:
    """The replay of the rated forecasts. Differences are of Brier scores on the same card,
    this forecaster's minus the other's: below 0 it did better."""

    n: int
    brier: float
    brier_base: float
    brier_in_use: float
    from_base: tuple[float, float | None]  # the mean and its standard error
    from_in_use: tuple[float, float | None]


def trial(lib: Library, seen: Past | None = None) -> Trial | None:
    """How it would have done on the forecasts he has rated."""
    seen = seen or past(lib)
    rated = tailwag.outcomes(lib)
    latest = {
        r["item_id"]: r
        for r in lib.db.execute(
            "SELECT item_id, made_at, n_all, p_model FROM rating_forecasts ORDER BY id"
        )
    }
    cards = [r for i, r in latest.items() if i in rated]
    if not cards:
        return None
    fits: dict[int, Fit] = {}  # an evening's cards were forecast from the same ratings
    mine, base, in_use = [], [], []
    for r in cards:
        item_id, made = r["item_id"], r["made_at"]
        end = seen.known(made, item_id, r["n_all"])
        if end not in fits:
            fits[end] = _fit_first(seen, end)
        f, y = fits[end], rated[item_id]
        mine.append((f.p(seen.features(item_id, made)) - y) ** 2)
        base.append((f.base - y) ** 2)
        in_use.append((r["p_model"] - y) ** 2)
    n, days = len(cards), [r["made_at"][:10] for r in cards]

    def less(other: list[float]) -> tuple[float, float | None]:
        diffs = [m - o for m, o in zip(mine, other, strict=True)]
        return sum(diffs) / n, tailwag._se_of_mean(diffs, days)

    return Trial(n, sum(mine) / n, sum(base) / n, sum(in_use) / n, less(base), less(in_use))


def _against(name: str, brier: float, diff: tuple[float, float | None]) -> str:
    mean, se = diff
    if se is None or abs(mean) <= 2 * se:
        how = "no difference beyond noise"
    else:
        how = "better, beyond noise" if mean < 0 else "worse, beyond noise"
    return f"{brier:.3f} for {name} ({how})"


def line(lib: Library, seen: Past | None = None) -> str | None:
    """One line for the digest and /status, once there is enough to judge. It names no lane."""
    try:
        t = trial(lib, seen)
    except Exception as exc:  # noqa: BLE001 - a trial never stops the digest
        return f"The second forecaster, on trial, could not be scored: {type(exc).__name__}."
    if t is None or t.n < tailwag.MIN_SCORED:
        return None
    return (
        "A second forecaster, on trial, that also uses the source, the lane and the judges' "
        f"scores: Brier score {t.brier:.3f} on the same {t.n:,} cards, against "
        f"{_against('the one in use', t.brier_in_use, t.from_in_use)} and "
        f"{_against('the base rate', t.brier_base, t.from_base)}."
    )


# ---- what goes with a useful rating ----------------------------------------------------------


@dataclass(frozen=True)
class Leaning:
    what: str
    seen: int  # rated items it was true of; all of them for a judge's score
    odds: float
    low: float  # the 95% interval of the odds
    high: float
    stands_out: bool  # more than one standard deviation from no effect
    clear: bool  # beyond chance, counting how many were looked at


def leanings(seen: Past) -> list[Leaning]:
    """What goes with his useful ratings, the best supported first."""
    rated = seen.rated()
    rows = [(seen.features(i, ts), y) for i, (ts, y) in rated.items()]
    if len(rows) < MIN_RATED:
        return []
    f = fit(rows)
    count = {k: sum(x.get(k, 0.0) != 0 for x, _ in rows) for k in f.weights}
    looked = [k for k in f.weights if count[k] >= MIN_SEEN]
    bar = NormalDist().inv_cdf(1 - 0.025 / max(1, len(looked)))
    out = []
    for k in sorted(looked, key=lambda k: (-abs(f.weights[k]) / f.sds[k], k)):
        w, sd = f.weights[k], f.sds[k]
        ends = math.exp(w - 1.96 * sd), math.exp(w + 1.96 * sd)
        out.append(Leaning(k, count[k], math.exp(w), *ends, abs(w) > sd, abs(w) > bar * sd))
    return out


def report(lib: Library) -> str:
    """The part of /score about this, or "" while there are too few ratings. A trial never
    stops the brief it is part of: what goes wrong is said in its place."""
    try:
        return _report(lib)
    except Exception as exc:  # noqa: BLE001
        return f"What goes with your useful ratings was not worked out: {type(exc).__name__}."


def _report(lib: Library) -> str:
    seen = past(lib)
    found = leanings(seen)
    if not found:
        return ""
    rated = len(seen.rated())
    named = [x for x in found if x.stands_out][:SHOWN]
    clear = sum(x.clear for x in found)
    if not named:
        end = f"Nothing stands out yet. With this few, that is expected: {ENOUGH}"
    elif not clear:
        end = f"None of these is beyond chance yet: {ENOUGH}"
    else:
        end = f"{clear} of them {'is' if clear == 1 else 'are'} beyond chance."
    out = [
        f"What goes with your useful ratings ({rated:,} rated items, {len(found)} things "
        "looked at):",
        *(
            f"- {x.what}: {x.odds:.1f} times the odds of useful ({x.low:.1f} to {x.high:.1f}), "
            + ("clear" if x.clear else "a leaning")
            for x in named
        ),
        end,
    ]
    if said := line(lib, seen):
        out.append(said)
    return "\n".join(out)
