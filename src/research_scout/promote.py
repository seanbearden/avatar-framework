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

Promotion itself is a proposal (see propose.py): a pull request the owner merges.

The vetting model has the same contest (`run_vet_challenger`, `verdict(judge="vet")`). Vetting
is where most of the money goes, so the useful challenger there is a cheaper model: the
champion's past verdicts are reused, and only the challenger is paid to vet again.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from .caps import effective_caps
from .evaluate import auc, auc_null_se
from .interests import InterestModel
from .judges.triage import PROMPT_VERSION, JudgeError, TriageJudge, prompt_tag
from .judges.vet import PROMPT_VERSION as VET_PROMPT_VERSION
from .judges.vet import VetJudge
from .ledger import BudgetExceeded, Ledger, is_free, list_price
from .library import Library
from .modelconfig import ModelConfig, anthropic_format, make_chat_model

# Fewer ratings of either kind than this and no verdict is given at all.
MIN_PER_CLASS = 10
BOOTSTRAP = 2000
# "As good": the 95% interval for (challenger AUC - champion AUC) lies above this.
NON_INFERIOR = -0.05
# "Clearly lower cost": at most this fraction of the champion's cost per item.
CHEAPER = 0.8
MAX_CONSECUTIVE_ERRORS = 3


def triage_version(model: str, interests: InterestModel, guidance: str | None = None) -> str:
    return f"{prompt_tag(guidance)}:{model}+{interests.fingerprint()}"


def vet_version(model: str, interests: InterestModel) -> str:
    return f"{VET_PROMPT_VERSION}:{model}+{interests.fingerprint()}"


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
    todo = [i for i in sorted(labels) if i in base and i not in have][: max(0, limit)]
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
        streak = 0
        for item_id in todo:
            item = lib.get_item(item_id)
            if item is None:
                continue
            try:
                j = judge.judge(item, interests)
            except BudgetExceeded as exc:
                out["stopped"] = f"budget: {exc}"
                break
            except JudgeError as exc:
                out["skipped"] += 1
                streak += 1
                if streak >= MAX_CONSECUTIVE_ERRORS:
                    out["stopped"] = f"{streak} failures in a row, last: {exc}"
                    break
                continue
            streak = 0
            j.payload["challenge"] = True
            lib.add_judgement(j, run_id)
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
    rated = sorted(lib.labels())[:limit]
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
            streak = 0
            for item_id in rated:
                item = lib.get_item(item_id)
                if item is None or item_id in have:
                    continue
                try:
                    j = judge.judge(item, interests)
                except BudgetExceeded as exc:
                    out["stopped"] = f"budget: {exc}"
                    break
                except JudgeError as exc:
                    out["skipped"] += 1
                    streak += 1
                    if streak >= MAX_CONSECUTIVE_ERRORS:
                        out["stopped"] = f"{streak} failures in a row, last: {exc}"
                        break
                    continue
                streak = 0
                j.payload["challenge"] = True
                lib.add_judgement(j, run_id)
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

    def render(self) -> str:
        def f(x: float | None, spec: str = ".2f") -> str:
            return "n/a" if x is None else format(x, spec)

        return (
            f"champion {self.champion} vs challenger {self.challenger}, on {self.n_useful} "
            f"useful and {self.n_not_useful} not-useful rated items both have judged\n"
            f"  AUC: champion {f(self.auc_champion)}, challenger {f(self.auc_challenger)}; "
            f"difference 95% interval {f(self.diff_lo, '+.2f')} to {f(self.diff_hi, '+.2f')}\n"
            f"  cost per item: champion ${f(self.cost_champion, '.5f')}, "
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
) -> Verdict:
    """`labels` defaults to the owner's ratings. The arena may pass ratings plus stand-ins.

    With guidance given, the same call compares two prompts on one model instead of two models
    on one prompt."""
    if judge == "vet":
        va, vb = vet_version(champion, interests), vet_version(challenger, interests)
    else:
        va = triage_version(champion, interests, champion_guidance)
        vb = triage_version(challenger, interests, challenger_guidance)
    a, b = lib.scores(judge, va), lib.scores(judge, vb)
    labels = lib.labels() if labels is None else labels
    pos = sorted(i for i, useful in labels.items() if useful and i in a and i in b)
    neg = sorted(i for i, useful in labels.items() if not useful and i in a and i in b)
    auc_a = auc([a[i] for i in pos], [a[i] for i in neg])
    auc_b = auc([b[i] for i in pos], [b[i] for i in neg])
    cost_a = _mean_cost(lib, va, pos + neg, judge)
    cost_b = _mean_cost(lib, vb, pos + neg, judge)

    def result(
        decision: str, why: str, lo: float | None = None, hi: float | None = None
    ) -> Verdict:
        return Verdict(
            champion, challenger, len(pos), len(neg), auc_a, auc_b, lo, hi, cost_a, cost_b,
            decision, why,
        )  # fmt: skip

    if len(pos) < MIN_PER_CLASS or len(neg) < MIN_PER_CLASS:
        return result(
            "no_verdict",
            f"needs at least {MIN_PER_CLASS} useful and {MIN_PER_CLASS} not-useful rated items "
            "judged by both",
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

    ratio = cost_b / cost_a if cost_a > 0 else float("inf")
    if lo > 0 and cost_b <= cost_a:
        return result("promote", "better on your ratings and no dearer", lo, hi)
    # "As good and cheaper" must not swap one judge that cannot rank for another: the
    # challenger also has to beat chance by itself (AUC above 0.5 by 1.96 null standard errors).
    null_se = auc_null_se(len(pos), len(neg)) or 0.0
    skilled = auc_b - 0.5 > 1.96 * null_se
    if skilled and lo > NON_INFERIOR and cost_a > 0 and cost_b <= CHEAPER * cost_a:
        return result(
            "promote",
            f"as good on your ratings (within {-NON_INFERIOR:.2f} AUC) at {ratio:.0%} of the cost",
            lo,
            hi,
        )
    if lo > 0:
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
