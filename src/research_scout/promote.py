"""Champion against challenger: a new triage model is promoted only on the owner's ratings.

This is the selection step of the scout's evolution. The champion is the triage model in
config/models.yaml. A challenger is another model given the same prompt and the same items.

1. `run_challenger` has both models judge the items the owner has rated (and only those), inside
   the same spending caps as every other model call. Judgements are append-only, so the
   challenger's scores sit next to the champion's.
2. `verdict` compares them on the items both have judged. Quality is AUC against the ratings:
   P(score of a useful item > score of a not-useful one). Because both judges score the same
   items, the comparison is paired: the same resampled items are scored by both, so the
   difference in AUC is estimated directly and what the two judges share cancels.
3. A challenger is promoted only if it is better at no higher cost, or as good at clearly
   lower cost. Better but dearer is reported and left to the owner.

4. The question is asked again as ratings come in, and of several challengers. Asked after
   every rating with a plain 95% interval, an equally good challenger is called better 14% of
   the time by 40 ratings of each kind. So it is asked only at the checkpoints in LOOKS, and the
   2.5% allowed for a false "better" is shared among them and among the challengers tried.
   docs/promotion_simulation.py measures both rules; docs/scout.md has the table.
5. A rewrite of the guidance is drafted from items the current one ranked badly. Those come from
   the `practice` items only, and practice items are never in the exam that judges the rewrite.

Promotion itself is a proposal (see propose.py): a pull request the owner merges.

The vetting model has the same contest (`run_vet_challenger`, `verdict(judge="vet")`). Vetting
is where most of the money goes, so the useful challenger there is a cheaper model: the
champion's past verdicts are reused, and only the challenger is paid to vet again.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Iterator
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

from .caps import effective_caps
from .evaluate import auc, auc_null_se
from .interests import InterestModel
from .judges.triage import PROMPT_VERSION, TriageJudge, prompt_tag
from .judges.turns import judge_in_turn
from .judges.vet import PROMPT_VERSION as VET_PROMPT_VERSION
from .judges.vet import VetJudge
from .ledger import Ledger, is_free, list_price
from .library import Library
from .modelconfig import ModelConfig, anthropic_format, make_chat_model
from .models import Item

# Fewer ratings of either kind than this and no verdict is given at all.
MIN_PER_CLASS = 10
BOOTSTRAP = 2000
# The checkpoints: a verdict is taken when this many ratings of each kind are in, on the ratings
# that were in by then, and stands until the next. Later ratings wait for the next checkpoint.
LOOKS = (10, 20, 40, 80, 160)
# The chance allowed for calling a challenger better when it is not, over all of them together.
FALSE_BETTER = 0.025
# One item in this many is for practice: rewrites are drafted from these and examined on the rest.
PRACTICE = 4
# The arena's first screen of a rewrite: its test set is small and loses its practice items.
MIN_SCREEN = 7
# "As good": the interval for (challenger AUC - champion AUC) lies above this.
NON_INFERIOR = -0.05
# "Clearly lower cost": at most this fraction of the champion's cost per item.
CHEAPER = 0.8


def practice(item_id: str) -> bool:
    """Whether rewrites may be drafted from this item, which keeps it out of their exam. Drawn
    from the id alone, so an item never changes sides."""
    return hashlib.sha256(item_id.encode()).digest()[0] % PRACTICE == 0


def lower_end(diffs: list[list[float]], level: float) -> float:
    """The lower end of a one-sided interval for a difference in AUC, wrong with chance `level`.

    diffs[p][n] is what useful item p against not-useful item n adds to the difference: -1 to 1.
    The variance is DeLong's: that of the row means over the rows plus that of the column means
    over the columns. A formula, because the levels used here are too far out for 2,000 resamples.
    """
    rows = [sum(row) / len(row) for row in diffs]
    cols = [sum(col) / len(col) for col in zip(*diffs, strict=True)]
    mean = sum(rows) / len(rows)

    def part(xs: list[float]) -> float:
        return sum((x - mean) ** 2 for x in xs) / (len(xs) - 1) / len(xs)

    return mean - NormalDist().inv_cdf(1 - level) * math.sqrt(part(rows) + part(cols))


def up_to_look(ids: list[tuple[str, bool]], look: int) -> list[tuple[str, bool]]:
    """The items, in the order he rated them, up to the one that completed the checkpoint."""
    seen = {True: 0, False: 0}
    for k, (_, useful) in enumerate(ids):
        seen[useful] += 1
        if min(seen.values()) >= look:
            return ids[: k + 1]
    return ids


def triage_version(model: str, interests: InterestModel, guidance: str | None = None) -> str:
    return f"{prompt_tag(guidance)}:{model}+{interests.fingerprint()}"


def vet_version(model: str, interests: InterestModel) -> str:
    return f"{VET_PROMPT_VERSION}:{model}+{interests.fingerprint()}"


def _challenged(lib: Library, ids: list[str]) -> Iterator[tuple[Item, dict[str, Any]]]:
    """The items to judge again, their judgements marked as a challenger's test."""
    for item_id in ids:
        item = lib.get_item(item_id)
        if item is not None:
            yield item, {"challenge": True}


def run_vet_challenger(
    lib: Library,
    interests: InterestModel,
    cfg: ModelConfig,
    model: str,
    *,
    limit: int = 5,
    chat_factory: Any = make_chat_model,
    detail_fn: Any = None,
    record_fn: Any = None,
) -> dict[str, Any]:
    """Have a challenger vet rated items the champion vetter has already vetted.

    Only the challenger is paid: the champion's stored verdicts are the other side. At most
    `limit` items per call, so the scheduled job spreads the cost over many runs. It refuses
    unless vetting is switched on, and it stops at the caps.
    """
    if not cfg.vetting.enabled:
        raise ValueError("vetting is switched off in the model config; no model calls are made")
    try:
        list_price(model)
    except KeyError:
        raise ValueError(
            f"no price for {model}; add it to the price table before trying it"
        ) from None
    champion = cfg.vetting.model
    if model == champion:
        raise ValueError(f"{model} is already the champion")
    labels = lib.labels()
    base = lib.scores("vet", vet_version(champion, interests))
    have = lib.scores("vet", vet_version(model, interests))
    todo = [i for i in labels if i in base and i not in have][: max(0, limit)]
    out: dict[str, Any] = {
        "champion": champion,
        "challenger": model,
        "waiting": len(todo),
        "judged": 0,
        "skipped": 0,
        "usd": 0.0,
        "stopped": None,
    }
    if not todo:
        return out
    run_id = lib.start_run("vet-challenge", {"champion": champion, "challenger": model})
    ledger = Ledger(lib, effective_caps(), run_id=run_id)
    provider = cfg.vetting.provider
    if is_free(model):
        provider = "openrouter"
    elif model.startswith("arena/"):
        provider = "arena"
    elif provider == "openrouter":
        provider = "anthropic"
    spec = cfg.vetting.model_copy(update={"model": model, "provider": provider})
    try:
        judge = VetJudge(
            chat_factory(spec),
            ledger,
            model_id=model,
            max_output_tokens=spec.max_output_tokens,
            detail_fn=detail_fn,
            record_fn=record_fn,
            structured_method="json_schema" if anthropic_format(spec) else None,
        )
        items = _challenged(lib, todo)
        for _ in judge_in_turn(lib, judge, interests, run_id, items, out):
            out["judged"] += 1
    finally:
        out["usd"] = round(ledger.job_spent, 6)
        lib.finish_run(run_id, "ok" if not out["stopped"] else "partial", out)
    v = verdict(lib, interests, champion, model, judge="vet")
    out["decision"], out["why"], out["verdict"] = v.decision, v.why, v.render()
    return out


def run_challenger(
    lib: Library,
    interests: InterestModel,
    cfg: ModelConfig,
    model: str,
    *,
    limit: int = 100,
    chat_factory: Any = make_chat_model,
) -> dict[str, Any]:
    """Have the champion and the challenger judge the rated items neither has judged yet.

    Paid, so it refuses unless triage is switched on in the config, and it stops at the caps.
    """
    if not cfg.triage.enabled:
        raise ValueError("triage is switched off in the model config; no model calls are made")
    try:
        list_price(model)
    except KeyError:
        raise ValueError(
            f"no price for {model}; add it to the price table before trying it"
        ) from None
    if model == cfg.triage.model:
        raise ValueError(f"{model} is already the champion")
    rated = list(lib.labels())[:limit]  # in the order he rated them
    run_id = lib.start_run("challenge", {"champion": cfg.triage.model, "challenger": model})
    ledger = Ledger(lib, effective_caps(), run_id=run_id)
    out: dict[str, Any] = {"rated": len(rated), "judged": {}, "skipped": 0, "stopped": None}
    try:
        for m in (cfg.triage.model, model):
            provider = "openrouter" if is_free(m) else cfg.triage.provider
            if m.startswith("arena/"):
                provider = "arena"
            elif provider == "openrouter":
                provider = "anthropic"
            spec = cfg.triage.model_copy(update={"model": m, "provider": provider})
            judge = TriageJudge(
                chat_factory(spec),
                ledger,
                model_id=m,
                max_output_tokens=spec.max_output_tokens,
                structured_method="json_schema" if anthropic_format(spec) else None,
            )
            have = lib.scores("triage", triage_version(m, interests))
            out["judged"][m] = 0
            items = _challenged(lib, [i for i in rated if i not in have])
            for _ in judge_in_turn(lib, judge, interests, run_id, items, out):
                out["judged"][m] += 1
            if out["stopped"]:
                break
    finally:
        out["usd"] = round(ledger.job_spent, 6)
        lib.finish_run(run_id, "ok" if not out["stopped"] else "partial", out)
    return out


@dataclass(frozen=True)
class Verdict:
    champion: str
    challenger: str
    n_useful: int
    n_not_useful: int
    auc_champion: float | None
    auc_challenger: float | None
    diff_lo: float | None  # 95% interval for challenger AUC minus champion AUC
    diff_hi: float | None
    cost_champion: float | None  # mean USD per judged item
    cost_challenger: float | None
    decision: str  # promote, keep, your_call or no_verdict
    why: str
    # The lower end the decision rests on, and what it was held to. None when screening.
    gate_lo: float | None = None
    look: int = 0
    tried: int = 1

    def render(self) -> str:
        def f(x: float | None, spec: str = ".2f") -> str:
            return "n/a" if x is None else format(x, spec)

        return (
            f"champion {self.champion} vs challenger {self.challenger}, on {self.n_useful} "
            f"useful and {self.n_not_useful} not-useful rated items both have judged\n"
            f"  AUC: champion {f(self.auc_champion)}, challenger {f(self.auc_challenger)}; "
            f"difference 95% interval {f(self.diff_lo, '+.2f')} to {f(self.diff_hi, '+.2f')}\n"
            + (
                f"  checkpoint: {self.look} of each kind, {self.tried} "
                f"challenger{'s' if self.tried != 1 else ''} tried so far; lower end at the "
                f"stricter level this asks for {f(self.gate_lo, '+.2f')}\n"
                if self.gate_lo is not None
                else ""
            )
            + f"  cost per item: champion ${f(self.cost_champion, '.5f')}, "
            f"challenger ${f(self.cost_challenger, '.5f')}\n"
            f"  {self.decision}: {self.why}"
        )


def _mean_cost(lib: Library, version: str, ids: list[str], judge: str = "triage") -> float | None:
    costs = {
        r["item_id"]: float(r["cost_usd"])
        for r in lib.db.execute(
            "SELECT item_id, cost_usd FROM judgements WHERE judge=? AND judge_version=? "
            "ORDER BY id",
            (judge, version),
        )
    }
    got = [costs[i] for i in ids if i in costs]
    return sum(got) / len(got) if got else None


def verdict(
    lib: Library,
    interests: InterestModel,
    champion: str,
    challenger: str,
    *,
    labels: dict[str, bool] | None = None,
    champion_guidance: str | None = None,
    challenger_guidance: str | None = None,
    judge: str = "triage",
    screen: bool = False,
) -> Verdict:
    """`labels` defaults to the owner's ratings. The arena may pass ratings plus stand-ins.

    With guidance given, the same call compares two prompts on one model instead of two models
    on one prompt, on the items that were not for practice.

    `screen` is the arena's first pass over a finished test of a rewrite: every item at once and
    a plain 95% interval. What passes it still has to pass the checkpoints on his own ratings."""
    if judge == "vet":
        va, vb = vet_version(champion, interests), vet_version(challenger, interests)
    else:
        va = triage_version(champion, interests, champion_guidance)
        vb = triage_version(challenger, interests, challenger_guidance)
    a, b = lib.scores(judge, va), lib.scores(judge, vb)
    labels = lib.labels() if labels is None else labels
    rewrite = champion_guidance != challenger_guidance
    both = [
        (i, useful)
        for i, useful in labels.items()
        if i in a and i in b and not (rewrite and practice(i))
    ]
    fewest = min(sum(u for _, u in both), sum(not u for _, u in both))
    look = max((n for n in LOOKS if n <= fewest), default=0)
    if look and not screen:
        both = up_to_look(both, look)
    pos = sorted(i for i, useful in both if useful)
    neg = sorted(i for i, useful in both if not useful)
    auc_a = auc([a[i] for i in pos], [a[i] for i in neg])
    auc_b = auc([b[i] for i in pos], [b[i] for i in neg])
    cost_a = _mean_cost(lib, va, pos + neg, judge)
    cost_b = _mean_cost(lib, vb, pos + neg, judge)

    def result(
        decision: str, why: str, lo: float | None = None, hi: float | None = None
    ) -> Verdict:
        return Verdict(
            champion, challenger, len(pos), len(neg), auc_a, auc_b, lo, hi, cost_a, cost_b,
            decision, why, gate_lo, look, tried,
        )  # fmt: skip

    gate_lo, tried = None, 1
    least = MIN_SCREEN if screen else MIN_PER_CLASS
    if len(pos) < least or len(neg) < least:
        return result(
            "no_verdict",
            f"needs at least {least} useful and {least} not-useful rated items "
            "judged by both" + (", practice items aside" if rewrite else ""),
        )
    assert auc_a is not None and auc_b is not None and cost_a is not None and cost_b is not None

    # Paired, stratified bootstrap: resample useful and not-useful items separately (their
    # counts are fixed by design), score the same resample with both judges, keep the
    # difference. Seeded from the two versions, so the same library gives the same verdict.
    rng = random.Random(f"{va}|{vb}")
    diffs = []
    for _ in range(BOOTSTRAP):
        p = rng.choices(pos, k=len(pos))
        n = rng.choices(neg, k=len(neg))
        da = auc([a[i] for i in p], [a[i] for i in n])
        db = auc([b[i] for i in p], [b[i] for i in n])
        assert da is not None and db is not None
        diffs.append(db - da)
    diffs.sort()
    lo, hi = diffs[int(0.025 * BOOTSTRAP)], diffs[int(0.975 * BOOTSTRAP) - 1]

    bar = lo
    if not screen:
        if rewrite:
            row = lib.db.execute(
                "SELECT COUNT(*) FROM prompt_candidates WHERE parent_tag = ?",
                (prompt_tag(champion_guidance),),
            ).fetchone()
            tried = max(1, int(row[0]))
        else:
            tried = len({*challengers(lib, interests, champion, judge), challenger})

        def beats(s: dict[str, float], p: str, n: str) -> float:
            return 1.0 if s[p] > s[n] else 0.5 if s[p] == s[n] else 0.0

        gate_lo = bar = lower_end(
            [[beats(b, p, n) - beats(a, p, n) for n in neg] for p in pos],
            FALSE_BETTER / (len(LOOKS) * tried),
        )

    ratio = cost_b / cost_a if cost_a > 0 else float("inf")
    if bar > 0 and cost_b <= cost_a:
        return result("promote", "better on your ratings and no dearer", lo, hi)
    # "As good and cheaper" must not swap one judge that cannot rank for another: the
    # challenger also has to beat chance by itself (AUC above 0.5 by 1.96 null standard errors).
    null_se = auc_null_se(len(pos), len(neg)) or 0.0
    skilled = auc_b - 0.5 > 1.96 * null_se
    if skilled and bar > NON_INFERIOR and cost_a > 0 and cost_b <= CHEAPER * cost_a:
        return result(
            "promote",
            f"as good on your ratings (within {-NON_INFERIOR:.2f} AUC) at {ratio:.0%} of the cost",
            lo,
            hi,
        )
    if bar > 0:
        return result(
            "your_call",
            f"better on your ratings but costs {ratio:.1f} times as much per item; "
            "the avatar does not propose spending more",
            lo,
            hi,
        )
    return result("keep", "the challenger has not shown it is better or cheaper", lo, hi)


def challengers(
    lib: Library, interests: InterestModel, champion: str, judge: str = "triage"
) -> list[str]:
    """Other models that have judgements under the current prompt and interests."""
    suffix = f"+{interests.fingerprint()}"
    prefix = f"{VET_PROMPT_VERSION if judge == 'vet' else PROMPT_VERSION}:"
    out = []
    for v in lib.versions(judge):
        if v.startswith(prefix) and v.endswith(suffix):
            model = v[len(prefix) : -len(suffix)]
            if model != champion:
                out.append(model)
    return sorted(set(out))
