"""Paid challengers from other labs, through Arena's gateway.

The free arena (arena.py) asks whether a free model could do the scout's triage as well as the
paid champion. This asks the other question: is some other lab's paid model better at it, or
as good and cheaper? Arena's gateway serves many labs' models behind one key, in the OpenAI
format under `/v1`, so one small client reaches all of them.

Two things have to be true before a cent is spent on a model here.

**Its price is known.** The ledger never authorises a call it cannot price, and nobody has
typed these prices in. The bot reads them from the gateway's own model list, and trusts that
list only if it passes a check: the list also carries the Claude models, whose prices are
pinned in ledger.py. For each of them, pinned price divided by listed price gives the unit
the list is written in (dollars per token, per thousand, per million). The list is accepted
only if every Claude model gives the same factor to within 2% and that factor is a power of
ten. A list in an unexpected shape, a different unit for input and output, or a markup all
fail the check, and then no price is learned and nothing is called.

**The round has a budget.** `paid_usd_per_round` in config/arena.yaml, zero by default, on top
of the global caps. A model whose reply reports a cost above what its listed price implies is
dropped for the rest of the round and the difference is recorded, so the ledger never shows
less than was charged.

Like the free arena, this only produces evidence. A swap of the triage model is still a
proposal for the owner to merge, and the proposal guard refuses a dearer model.

The gateway's list does name its models (the avatar-dev workflow finds them in it), but the live
check of 2026-12-22 read no price from any of them. The code expects a `pricing` object per
model, as OpenRouter's list has. While there is none, nothing is learned, no paid challenger is
called, and the note names the fields the list does have.
"""

from __future__ import annotations

import math
import os
import re
from typing import Any

import httpx
from pydantic import BaseModel

from .arena import ArenaConfig, OpenRouterChat, _Raw, fetch_leaderboard, known_answers, normalize
from .caps import effective_caps
from .interests import InterestModel
from .judges.triage import JudgeError, TriageJudge
from .judges.turns import MAX_CONSECUTIVE_ERRORS
from .ledger import PRICES_PER_MTOK, BudgetExceeded, Ledger, list_price
from .library import Library
from .modelconfig import ARENA_BASE_URL, ModelConfig
from .promote import triage_version, verdict

PREFIX = "arena/"
SOURCE = "arena"
TOLERANCE = 0.02
MIN_CALIBRATION_MODELS = 2
MAX_SANE_USD_PER_MTOK = 1000.0


def base_url() -> str:
    return os.environ.get("ARENA_BASE_URL", ARENA_BASE_URL).rstrip("/")


def is_gateway(model: str) -> bool:
    return model.startswith(PREFIX)


# ---- prices ------------------------------------------------------------------------------


def _pair(entry: dict[str, Any]) -> tuple[float, float] | None:
    pricing = entry.get("pricing")
    if not isinstance(pricing, dict):
        return None
    raw_in = pricing.get("prompt", pricing.get("input"))
    raw_out = pricing.get("completion", pricing.get("output"))
    if raw_in is None or raw_out is None:
        return None
    try:
        pin, pout = float(raw_in), float(raw_out)
    except (TypeError, ValueError):
        return None
    return (pin, pout) if pin > 0 and pout > 0 else None


def _fields(models: list[dict[str, Any]]) -> str:
    """The field names the list uses, and those inside `pricing`: what to read next when no
    price was found. Names only, cut short, because the text reaches a phone."""
    names: set[str] = set()
    for m in models:
        names |= {str(k) for k in m}
        if isinstance(m.get("pricing"), dict):
            names |= {f"pricing.{k}" for k in m["pricing"]}
    plain = sorted(n for n in names if re.fullmatch(r"[A-Za-z0-9_.-]{1,40}", n))
    return ", ".join(plain)[:160] or "none"


def calibrate(listed: dict[str, tuple[float, float]]) -> tuple[float | None, str]:
    """The factor that turns listed prices into USD per million tokens, or None and why not."""
    ratios = [
        known / got
        for model, pinned in PRICES_PER_MTOK.items()
        if model in listed
        for known, got in zip(pinned, listed[model], strict=True)
    ]
    if len(ratios) < 2 * MIN_CALIBRATION_MODELS:
        return None, "the list does not carry enough Claude models to check its prices against"
    if max(ratios) / min(ratios) > 1 + TOLERANCE:
        return None, "the list's Claude prices do not match the pinned ones by one common factor"
    factor = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
    power = round(math.log10(factor))
    if abs(factor / 10**power - 1) > TOLERANCE:
        return None, (
            f"the list's Claude prices differ from the pinned ones by {factor:.3g}, which is "
            "not a change of unit (a markup, or other prices)"
        )
    return float(10**power), "ok"


def learn_gateway_prices(lib: Library, client: httpx.Client, api_key: str) -> dict[str, Any]:
    """Read the gateway's model list and store the prices that pass the check. `listed` counts
    the models, `priced` those with a price this code can read."""
    r = client.get(f"{base_url()}/v1/models", headers={"Authorization": f"Bearer {api_key}"})
    r.raise_for_status()
    body = r.json()
    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, list):  # not a list of models: keep the prices learned before
        raise ValueError("the gateway did not answer with a list of models")
    models = [m for m in data if isinstance(m, dict) and m.get("id")]
    priced = {str(m["id"]): pair for m in models if (pair := _pair(m)) is not None}
    counts = {"listed": len(models), "priced": len(priced)}
    factor, why = calibrate(priced)
    if not models:
        why = "the list names no models"
    elif not priced:
        why = f"no price the avatar can read (fields: {_fields(models)})"
    if factor is None:
        lib.set_model_prices({}, SOURCE)  # prices that no longer check out are forgotten
        return {**counts, "learned": 0, "note": why}
    prices = {
        PREFIX + model: (pin * factor, pout * factor)
        for model, (pin, pout) in priced.items()
        if model not in PRICES_PER_MTOK and max(pin, pout) * factor <= MAX_SANE_USD_PER_MTOK
    }
    lib.set_model_prices(prices, SOURCE)
    return {**counts, "learned": len(prices)}


# ---- calling a priced model --------------------------------------------------------------


class GatewayChat(OpenRouterChat):
    """The same small chat client, pointed at the gateway and allowed to spend: the ledger
    authorises each call before it is made. If the gateway reports a cost above what the
    model's listed price implies, the usage is raised to cover it and the model is not called
    again."""

    def __init__(
        self,
        model: str,
        api_key: str,
        *,
        max_tokens: int = 1500,
        client: httpx.Client | None = None,
    ) -> None:
        if not is_gateway(model):
            raise ValueError(f"{model} is not a gateway model")
        if not api_key:
            raise ValueError("no Arena key (ARENA_API_KEY)")
        self.price = list_price(model)  # raises if the model has no checked price
        self.model_id = model[len(PREFIX) :]
        self.api_key, self.max_tokens = api_key, max_tokens
        self._http = client or httpx.Client(timeout=90.0)
        self._schema: type[BaseModel] | None = None
        self._url = f"{base_url()}/v1/chat/completions"
        self.mispriced = False

    def invoke(self, messages: list[tuple[str, str]]) -> dict[str, Any]:
        if self.mispriced:
            raise RuntimeError(f"{self.model_id} cost more than its listed price; not calling it")
        return super().invoke(messages)

    def _check(self, usage: dict[str, Any], raw: _Raw) -> None:
        try:
            reported = float(usage.get("cost") or 0)
        except (TypeError, ValueError):
            return
        pin, pout = self.price
        u = raw.usage_metadata
        expected = u["input_tokens"] / 1e6 * pin + u["output_tokens"] / 1e6 * pout
        if reported > expected * 1.1 + 1e-6:
            self.mispriced = True
            # Record at least what was charged: express the excess as output tokens.
            u["output_tokens"] += math.ceil((reported - expected) / pout * 1e6) + 1


def gateway_chat(model: str, max_tokens: int, client: httpx.Client | None = None) -> Any:
    return GatewayChat(
        model, os.environ.get("ARENA_API_KEY", ""), max_tokens=max_tokens, client=client
    )


# ---- a paid round ------------------------------------------------------------------------


def nominate_paid(
    board: dict[str, float], prices: dict[str, tuple[float, float]], cfg: ArenaConfig
) -> list[str]:
    """The gateway models Arena rates highest among those cheap enough to be worth testing as
    a triage model. Models Arena does not list come last."""

    def rating(model: str) -> float | None:
        key = normalize(model[len(PREFIX) :].replace("-", " "))
        if key in board:
            return board[key]
        close = [v for b, v in board.items() if key.startswith(b + " ") or b.startswith(key + " ")]
        return max(close) if close else None

    affordable = [m for m, (_, pout) in prices.items() if pout <= cfg.paid_max_output_usd_per_mtok]
    rated = {m: rating(m) for m in affordable}
    affordable.sort(key=lambda m: (rated[m] is None, -(rated[m] or 0.0), m))
    return affordable[: cfg.paid_challengers]


def run_paid_round(
    lib: Library,
    interests: InterestModel,
    cfg: ArenaConfig,
    models: ModelConfig,
    *,
    client: httpx.Client | None = None,
    chat_factory: Any = None,
) -> dict[str, Any]:
    """One unattended round of paid challengers. Does nothing unless the config gives it
    challengers and a budget, and ARENA_API_KEY is set."""
    out: dict[str, Any] = {"notes": [], "judged": {}, "nominees": [], "usd": 0.0, "stopped": None}
    key = os.environ.get("ARENA_API_KEY", "")
    if cfg.paid_challengers <= 0 or cfg.paid_usd_per_round <= 0 or not key:
        return out
    http = client or httpx.Client(timeout=60.0)
    out["prices"] = learn_gateway_prices(lib, http, key)
    if note := out["prices"].get("note"):
        out["notes"].append(f"prices not learned: {note}")
        return out
    try:
        board = fetch_leaderboard(http)
    except (httpx.HTTPError, ValueError) as exc:
        board = {}
        out["notes"].append(f"Arena leaderboard not read ({type(exc).__name__}); unranked picks")

    champion = models.triage.model
    run_id = lib.start_run("paid-arena", {"champion": champion})
    ledger = Ledger(lib, effective_caps(), run_id=run_id)  # loads the prices just learned
    nominees = [m for m in nominate_paid(board, lib.model_prices(), cfg) if m != champion]
    out["nominees"] = [{"model": m, "name": m, "arena_rating": None} for m in nominees]
    make = chat_factory or (lambda m: gateway_chat(m, cfg.max_output_tokens, client))
    labels, n_real, n_proxy = known_answers(lib, proxy=cfg.proxy_labels)
    try:
        for model in nominees:
            judge = TriageJudge(
                make(model),
                ledger,
                model_id=model,
                max_output_tokens=cfg.max_output_tokens,
                structured_method=None,
            )
            have = lib.scores("triage", triage_version(model, interests))
            out["judged"][model] = 0
            streak = 0
            for item_id in sorted(labels):
                item = lib.get_item(item_id)
                if item is None or item_id in have:
                    continue
                # Worst case for one call: a long prompt and a full-length reply.
                pin, pout = list_price(model)
                worst = 6000 / 1e6 * pin + cfg.max_output_tokens / 1e6 * pout
                if ledger.job_spent + worst > cfg.paid_usd_per_round:
                    out["stopped"] = f"round budget ${cfg.paid_usd_per_round:g} reached"
                    break
                try:
                    j = judge.judge(item, interests)
                except BudgetExceeded as exc:
                    out["stopped"] = f"budget: {exc}"
                    break
                except (JudgeError, httpx.HTTPError, RuntimeError) as exc:
                    streak += 1
                    if streak >= MAX_CONSECUTIVE_ERRORS:
                        out["notes"].append(f"{model}: gave up after {streak} failures ({exc})")
                        break
                    continue
                streak = 0
                j.payload["arena"] = True
                lib.add_judgement(j, run_id)
                out["judged"][model] += 1
            if out["stopped"]:
                break
    finally:
        out["usd"] = round(ledger.job_spent, 6)
        lib.finish_run(run_id, "ok" if not out["stopped"] else "partial", out)

    verdicts = [verdict(lib, interests, champion, m, labels=labels) for m in nominees]
    out["basis"] = "your ratings" if n_proxy == 0 else "your ratings plus vetter stand-ins"
    out["verdicts"] = [v.render() for v in verdicts]
    out["decisions"] = [
        {"challenger": v.challenger, "decision": v.decision, "why": v.why} for v in verdicts
    ]
    return out
