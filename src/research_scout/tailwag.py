"""The tail-wag: the avatar's own forecast that the owner will rate a card useful.

Every card that carries rating buttons also carries a forecast, P(he rates this item useful).
It is written to the library with the card's claim, before the card is sent, and his tap then
scores it. Only a forecast that was written down first can be scored: a card that went out
without one never can be.

An item has one live forecast. A later card for the item repeats it for as long as the card's
label is the same. When the label has changed (a card shown unvetted that the vetter has since
read, a held item that passed its second look), the new card gets a new forecast. Rows are
only added, so every forecast a card ever carried stays on file, and the latest one is the
one his rating scores. No forecast is made once he has rated the item.

The outcome
    y = 1 when his latest rating of an item is "useful", otherwise 0. "Knew it" counts as 0
    here, because the card brought him nothing new. (`Library.labels` leaves "knew it" out,
    because there the question is whether a judge ranks relevant work first.)

The forecast (model `label-record@1`)
    b = (U + 1) / (N + 2)
        The base rate over the N items he has rated, U of them useful. This is Laplace's rule,
        the posterior mean under a uniform prior, so it is never 0 or 1. It is the baseline
        that the forecast has to beat.
    p = (u_k + m b) / (n_k + m)
        k is what the card's label says about the item: "surface" (worth a look), "hold"
        (promising, thin evidence) or "triaged" (not vetted). u_k of the n_k rated items that
        wore that label were useful. p is the posterior mean of a Beta(m b, m (1 - b)) prior
        after the label's own record: with no record it is the base rate, and with a long
        one it is the label's own rate.

    The prior strength m is the number of ratings of one label after which the label's own
    record weighs as much as the base rate. A Beta prior with mean b and strength m has
    variance b (1 - b) / (m + 1), so if the true rates of the labels scatter around b with
    standard deviation t, the matching strength is m = b (1 - b) / t^2 - 1. With b = 0.3 and
    t = 0.15 that is about 8, the default. Both numbers are assumptions until there are
    enough ratings to estimate t.

    The forecast does not yet use the judge's score within a label. The score the card shows
    is stored beside the forecast (`p_judge`), so a forecaster that uses it can be tested on
    the same cards, in the order they were sent, before it replaces this one.

The score
    Each rated forecast is scored with the Brier score (p - y)^2. It is a proper scoring
    rule: its expected value is lowest when p is the true probability, so nothing is gained by
    shading a forecast. The skill is 1 - Brier(model) / Brier(base). Whether that is more than
    noise is judged from d = (p - y)^2 - (b - y)^2 over the rated forecasts: its mean and the
    standard error of the mean, the larger of two estimates, one treating cards as independent
    and one treating days as independent, because the cards of one evening are rated in one
    sitting. (A day is the UTC date on which the forecast was made, so an evening's feed is one
    day.) Below `MIN_SCORED` rated forecasts the verdict is "too few".

Where he reads it
    Only in the confirmation of his tap (`show: after_tap`, the default and the owner's choice of
    2026-12-22): "Noted: useful. My guess was 41%." Or on the card as well (`show: card`). A
    forecast he reads before he taps can pull the rating toward it, and a score that the
    forecast itself moved says less about how well the avatar knows him. Said after the tap,
    it cannot have moved that tap. With `show: card`, `hidden_share` holds a share of the
    forecasts back from their cards, so that share of his ratings is untouched by a forecast.
    `shown` records, per forecast, whether its card showed it. The confirmation always says
    the forecast. What a pull does to the score, and what holding cards back can and cannot
    measure: docs/want.md.

What this cannot tell
    Only the cards he rates are scored, and he chooses which to rate. How many ratings the
    verdict needs, and how often it is wrong, is worked out in docs/want.md.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from .library import Library

MODEL = "label-record@1"
LABELS = ("surface", "hold", "triaged")
MIN_SCORED = 30  # below this many rated forecasts the verdict is "too few to judge"


class ForecastConfig(BaseModel):
    """The forecast of his rating that each card carries (the `forecast` block of
    config/delivery.yaml)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    # m above: ratings of one label before its own record weighs as much as the base rate.
    prior_strength: float = Field(default=8.0, gt=0.0, le=1000.0)
    # Where he reads the forecast: only in the confirmation of his tap, or on the card too.
    show: Literal["card", "after_tap"] = "after_tap"
    # With `show: card`, the share of items whose forecast is held back from the card.
    hidden_share: float = Field(default=0.0, ge=0.0, le=1.0)


# ---- his record ------------------------------------------------------------------------------


def outcomes(lib: Library) -> dict[str, int]:
    """Item id -> 1 when his latest rating of it is "useful", otherwise 0."""
    out: dict[str, int] = {}
    for r in lib.db.execute("SELECT item_id, kind FROM feedback ORDER BY id"):
        out[r["item_id"]] = int(r["kind"] == "useful")
    return out


def _rated(lib: Library, item_id: str) -> bool:
    found = lib.db.execute("SELECT 1 FROM feedback WHERE item_id = ? LIMIT 1", (item_id,))
    return found.fetchone() is not None


def label_of(verdict: object) -> str:
    """The label a card wears, from the vetter's verdict on its item (None when never vetted)."""
    v = str(verdict)
    return v if v in ("surface", "hold") else "triaged"


def _label_then(lib: Library, item_id: str) -> str:
    """The label of an item that he rated without a forecast (a card from before forecasts, a
    rating from the command line): "triaged" when the quiet feed first showed it unvetted,
    otherwise what the vetter last said about it."""
    first = lib.db.execute(
        "SELECT kind FROM feed_cards WHERE item_id = ? AND state IN ('sent', 'unknown') "
        "ORDER BY id LIMIT 1",
        (item_id,),
    ).fetchone()
    if first is not None and first["kind"] == "triaged":
        return "triaged"
    return label_of(lib.latest_payload("vet", item_id).get("verdict"))


@dataclass(frozen=True)
class Record:
    """How his ratings have gone: (useful, rated) over every rated item, and by label."""

    useful: int
    rated: int
    by_label: dict[str, tuple[int, int]]

    @property
    def base(self) -> float:
        return (self.useful + 1) / (self.rated + 2)

    def estimate(self, label: str, m: float) -> float:
        """p above: the label's own record, shrunk to the base rate with strength m."""
        u, n = self.by_label.get(label, (0, 0))
        return (u + m * self.base) / (n + m)


def record(lib: Library) -> Record:
    """Each rated item counts once, under the label its latest forecast was made for."""
    made = {
        r["item_id"]: r["label"]
        for r in lib.db.execute("SELECT item_id, label FROM rating_forecasts ORDER BY id")
    }
    tally = {label: [0, 0] for label in LABELS}
    for item_id, y in outcomes(lib).items():
        label = made.get(item_id) or _label_then(lib, item_id)
        tally[label][0] += y
        tally[label][1] += 1
    return Record(
        useful=sum(u for u, _ in tally.values()),
        rated=sum(n for _, n in tally.values()),
        by_label={label: (u, n) for label, (u, n) in tally.items()},
    )


# ---- the forecast ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Forecast:
    item_id: str
    label: str
    p_model: float
    p_base: float
    shown: bool

    @property
    def percent(self) -> str:
        """The forecast as it is said: "41%"."""
        return f"{self.p_model:.0%}"

    @property
    def said(self) -> str:
        """What the card says, or "" when the forecast is held back until he has tapped."""
        return self.percent if self.shown else ""


def hidden(item_id: str, share: float) -> bool:
    """Whether an item's forecast is held back from its card. The item's id alone decides, so
    an item always falls on the same side and nothing has to be drawn or remembered."""
    digest = hashlib.sha256(f"tailwag:{item_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < share


def wag(
    lib: Library,
    cfg: ForecastConfig,
    item_id: str,
    *,
    surface: str,
    verdict: object,
    judge_score: float | None,
    now: datetime,
    rec: Record | None = None,
) -> Forecast | None:
    """The forecast for a card that is about to be offered, written down now.

    The item's latest forecast is repeated when it was made for the same label. Otherwise a
    new one is written. None when forecasts are switched off, and when he has already rated
    the item: there is nothing left to forecast. `rec` is his record when the caller already
    has it (one feed makes its forecasts from one record)."""
    if not cfg.enabled or _rated(lib, item_id):
        return None
    label = label_of(verdict)
    row = lib.db.execute(
        "SELECT label, p_model, p_base, shown FROM rating_forecasts WHERE item_id = ? "
        "ORDER BY id DESC LIMIT 1",
        (item_id,),
    ).fetchone()
    if row is not None and row["label"] == label:
        return Forecast(item_id, label, row["p_model"], row["p_base"], bool(row["shown"]))
    rec = rec or record(lib)
    u, n = rec.by_label.get(label, (0, 0))
    made = Forecast(
        item_id,
        label,
        round(rec.estimate(label, cfg.prior_strength), 4),
        round(rec.base, 4),
        cfg.show == "card" and not hidden(item_id, cfg.hidden_share),
    )
    with lib.db:
        lib.db.execute(
            "INSERT INTO rating_forecasts (item_id, made_at, surface, label, p_model, p_base, "
            "p_judge, n_label, useful_label, n_all, shown, model) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                item_id,
                now.astimezone(UTC).isoformat(),
                surface,
                label,
                made.p_model,
                made.p_base,
                None if judge_score is None else round(float(judge_score), 4),
                n,
                u,
                rec.rated,
                int(made.shown),
                MODEL,
            ),
        )
    return made


# ---- the score -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Score:
    n: int  # items with a forecast that he has rated
    waiting: int  # items with a forecast that he has not rated
    days: int  # days on which the rated forecasts were made
    brier_model: float
    brier_base: float
    brier_judge: float | None  # the judge's own score read as a probability, where a card had one
    n_judge: int
    diff_mean: float  # mean of Brier(model) - Brier(base); negative is better
    diff_se: float | None  # None when there are too few to estimate it

    @property
    def skill(self) -> float | None:
        return 1 - self.brier_model / self.brier_base if self.brier_base else None


def _se_of_mean(diffs: list[float], days: list[str]) -> float | None:
    """The standard error of the mean of `diffs`: the larger of the estimate that treats cards
    as independent and the one that treats days as independent."""
    n = len(diffs)
    if n < 2:
        return None
    mean = sum(diffs) / n
    by_card = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1) / n)
    sums: dict[str, float] = {}
    for d, day in zip(diffs, days, strict=True):
        sums[day] = sums.get(day, 0.0) + (d - mean)
    g = len(sums)
    if g < 2:
        return by_card
    by_day = math.sqrt(g / (g - 1) * sum(s * s for s in sums.values())) / n
    return max(by_card, by_day)


def score(lib: Library) -> Score | None:
    """How the forecasts he has rated did: for each rated item, its latest forecast. None when
    there is none yet."""
    rated = outcomes(lib)
    latest = {
        r["item_id"]: r
        for r in lib.db.execute(
            "SELECT item_id, made_at, p_model, p_base, p_judge FROM rating_forecasts ORDER BY id"
        )
    }
    rows = list(latest.values())
    scored = [(r, rated[r["item_id"]]) for r in rows if r["item_id"] in rated]
    if not scored:
        return None
    n = len(scored)
    diffs = [(r["p_model"] - y) ** 2 - (r["p_base"] - y) ** 2 for r, y in scored]
    days = [str(r["made_at"])[:10] for r, _ in scored]
    judged = [(r["p_judge"] - y) ** 2 for r, y in scored if r["p_judge"] is not None]
    return Score(
        n=n,
        waiting=len(rows) - n,
        days=len(set(days)),
        brier_model=sum((r["p_model"] - y) ** 2 for r, y in scored) / n,
        brier_base=sum((r["p_base"] - y) ** 2 for r, y in scored) / n,
        brier_judge=sum(judged) / len(judged) if judged else None,
        n_judge=len(judged),
        diff_mean=sum(diffs) / n,
        diff_se=_se_of_mean(diffs, days),
    )


def verdict(sc: Score | None) -> str:
    """What the score says so far, in one sentence."""
    if sc is None or sc.n < MIN_SCORED or sc.diff_se is None or sc.skill is None:
        have = 0 if sc is None else sc.n
        return f"Too few rated forecasts to judge yet ({have} of {MIN_SCORED})."
    low, high = sc.diff_mean - 2 * sc.diff_se, sc.diff_mean + 2 * sc.diff_se
    if high < 0:
        return f"They beat the base rate (skill {sc.skill:+.1%}, beyond noise)."
    if low > 0:
        return f"They do worse than the base rate (skill {sc.skill:+.1%}, beyond noise)."
    return f"No evidence yet that they beat the base rate (skill {sc.skill:+.1%}, within noise)."


def line(lib: Library) -> str | None:
    """One line for the digest and /status, or None before the first forecast was made."""
    sc = score(lib)
    if sc is None:
        waiting = lib.db.execute("SELECT COUNT(DISTINCT item_id) FROM rating_forecasts").fetchone()[
            0
        ]
        if not waiting:
            return None
        return f"Its forecasts of your ratings: none rated yet, {waiting:,} waiting."
    out = (
        f"Its forecasts of your ratings: {sc.n:,} rated, {sc.waiting:,} waiting. Brier score "
        f"{sc.brier_model:.3f} against {sc.brier_base:.3f} for the base rate (lower is better)."
    )
    return f"{out} {verdict(sc)}"
