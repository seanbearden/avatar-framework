"""The scout's own model arena. It runs by itself; the owner does nothing by hand.

Each round, with no person involved:

1. Read Arena's public leaderboard (arena.ai, formerly LMArena; the dataset is published under
   CC BY 4.0) to learn which models the wider world currently rates highest.
2. Ask OpenRouter which models it serves for free right now.
3. Nominate the free models that rank highest on Arena as challengers. A free endpoint that
   refuses (they are often rate-limited for everyone at once) gives its place to the next.
4. Have each challenger do the scout's real triage job on items whose answer is known, through
   OpenRouter's free endpoints. Cost: $0. Only `:free` models are ever called from here, and
   the number of calls per round stays under the free daily allowance.
5. Score every challenger against the champion (see promote.py). A winner becomes a pull
   request through `propose`, like any other change the avatar suggests.

Arena itself is only read as published data. Its terms of use (section 5) forbid automated use
of the website, so the head-to-head runs here, on our items, not there. That is also the better
test: Arena measures which chat answers a crowd prefers, and what matters here is which model
sorts the owner's reading best.

Whose answer is "known": items the owner rated. Until there are enough ratings, the vetter's
verdicts (surface or drop) stand in, and every result says which it used. A promotion is only
ever proposed on the owner's own ratings.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

from .caps import effective_caps
from .fence import clean, echo
from .interests import InterestModel
from .judges.triage import GUIDANCE, JudgeError, TriageJudge, clean_guidance, prompt_tag
from .judges.turns import MAX_CONSECUTIVE_ERRORS
from .ledger import BudgetExceeded, Ledger, is_free
from .library import Library, on_trial
from .modelconfig import ModelConfig, make_chat_model
from .models import Item
from .promote import LOOKS, Verdict, practice, triage_version, up_to_look, verdict
from .settings import load_yaml, validated

LEADERBOARD_URL = "https://datasets-server.huggingface.co/filter"
LEADERBOARD_DATASET = "lmarena-ai/leaderboard-dataset"
OPENROUTER = "https://openrouter.ai/api/v1"
PREFIX = "openrouter/"
FREE_CALL_GAP_S = 3.1


class ReadingConfig(BaseModel):
    """`reading` in config/arena.yaml: what the other free requests of a day do (free_reading.py)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    # The most calls in one run. What OpenRouter says is left today, less the arena's own calls,
    # is the other limit; the pace (20 a minute) and the length of the run are the third.
    max_calls_per_run: int = Field(default=850, ge=1, le=1000)
    window_hours: float = Field(default=48.0, gt=0.0, le=336.0)
    calls_at_once: int = Field(default=3, ge=1, le=8)
    # The part of a run's ordinary triage places kept for what the free models liked best.
    places: float = Field(default=0.5, ge=0.0, le=1.0)
    # A free score under this earns no place (the vetter's floor in config/models.yaml).
    min_score: float = Field(default=0.1, ge=0.0, le=1.0)


class ArenaConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    # How many free challengers to try per round.
    contestants: int = Field(default=3, ge=1, le=8)
    # OpenRouter allows 50 free requests a day on an account with no credit (1,000 with $10 of
    # credit, 20 a minute either way). The defaults here stay under the lower limit; the
    # shipped config uses more, because the account has had credit.
    max_calls_per_round: int = Field(default=30, ge=1, le=1000)
    # Free calls per round spent on testing the bot's own rewrites of the triage guidance.
    # Together with the line above this stays under the 50-a-day free allowance.
    prompt_calls_per_round: int = Field(default=15, ge=0, le=1000)
    # How far down the ranking a round may go when free models refuse to answer. One refused
    # call is all such a model costs.
    max_tries: int = Field(default=12, ge=1, le=50)
    # How many items with a known answer both arenas test on, half useful and half not, the owner's
    # own ratings first. Without a limit a slow free model would never finish: the pile of
    # stand-in answers grows faster than a day's calls.
    test_items: int = Field(default=40, ge=20, le=400)
    # Wall-clock limits: the arena rides along with the scout's job, which has a timeout. No
    # new call starts after the limit.
    max_seconds_per_round: float = Field(default=240.0, gt=0, le=1200)
    prompt_seconds_per_round: float = Field(default=150.0, gt=0, le=1200)
    max_output_tokens: int = Field(default=1500, ge=256, le=8000)
    # Use the vetter's verdicts as stand-in answers while ratings are few.
    proxy_labels: bool = True
    reading: ReadingConfig = Field(default_factory=ReadingConfig)
    # Paid challengers from other labs through Arena's gateway (gateway.py). Off while either
    # of the first two is zero. The budget is per round and sits inside the global caps.
    paid_challengers: int = Field(default=0, ge=0, le=5)
    paid_usd_per_round: float = Field(default=0.0, ge=0.0, le=1.0)
    # Only models at or below this output price are tried: triage is a high-volume job, and a
    # model many times dearer than the champion could not replace it.
    paid_max_output_usd_per_mtok: float = Field(default=2.0, gt=0.0, le=50.0)


def load_arena_config(path: Path) -> ArenaConfig:
    return validated(ArenaConfig, load_yaml(path), path)


# ---- what the world thinks: Arena's published leaderboard --------------------------------


def normalize(name: str) -> str:
    """'Google: Gemini 4 Neon (free)' and 'Gemini 4 Neon (xHigh)' both become 'gemini 4 neon'."""
    name = re.sub(r"\([^)]*\)", " ", name.lower())
    if ": " in name:
        name = name.split(": ", 1)[1]
    return " ".join(re.sub(r"[^a-z0-9.]+", " ", name).split())


def fetch_leaderboard(client: httpx.Client, *, pages: int = 6) -> dict[str, float]:
    """Normalised model name -> best Arena text rating (overall category, latest snapshot).

    A model appears once per effort setting; the best of them is kept, since the question here
    is only which models are worth trying.
    """
    out: dict[str, float] = {}
    for page in range(pages):
        r = client.get(
            LEADERBOARD_URL,
            params={
                "dataset": LEADERBOARD_DATASET,
                "config": "text",
                "split": "latest",
                "where": "\"category\"='overall'",
                "offset": page * 100,
                "length": 100,
            },
        )
        r.raise_for_status()
        body = r.json()
        rows = body.get("rows") if isinstance(body, dict) else None
        if not isinstance(rows, list):
            raise ValueError("the leaderboard did not answer with rows")
        for wrapped in rows:
            row = wrapped.get("row", {})
            name, rating = normalize(str(row.get("model_name", ""))), row.get("rating")
            if name and isinstance(rating, (int, float)):
                out[name] = max(out.get(name, float("-inf")), float(rating))
        if len(rows) < 100:
            break
    return out


# ---- what is free: OpenRouter's model list -----------------------------------------------


def fetch_free_models(client: httpx.Client) -> dict[str, str]:
    """OpenRouter model id -> display name, for models that cost nothing per token."""
    r = client.get(f"{OPENROUTER}/models")
    r.raise_for_status()
    out = {}
    body = r.json()
    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, list):
        raise ValueError("OpenRouter did not answer with a list of models")
    for m in data:
        pricing = m.get("pricing") or {}
        try:
            free = float(pricing.get("prompt", 1)) == 0 and float(pricing.get("completion", 1)) == 0
        except (TypeError, ValueError):
            free = False
        if free and str(m.get("id", "")).endswith(":free"):
            out[str(m["id"])] = str(m.get("name", m["id"]))
    return out


@dataclass(frozen=True)
class Nominee:
    model: str  # as the scout names it: "openrouter/<id>:free"
    name: str
    arena_rating: float | None


def rated(board: dict[str, float], *names: str) -> float | None:
    """A model's rating under the first of its normalised names that Arena lists, else the best
    of those that say a little more or less: 'gemini 4 neon preview' is 'gemini 4 neon', and
    'nemotron 3 ultra' is 'nemotron 3 ultra 550b a55b'."""
    for name in names:
        if name in board:
            return board[name]
    close = [
        v
        for b, v in board.items()
        if any(n.startswith(b + " ") or b.startswith(n + " ") for n in names)
    ]
    return max(close) if close else None


def nominate(board: dict[str, float], free: dict[str, str], k: int) -> list[Nominee]:
    """The k free models Arena rates highest. Free models Arena does not list come last, in
    name order, so a round still has contestants when the leaderboard cannot be read."""
    ranked = []
    for model_id, name in free.items():
        if model_id.startswith("~"):  # an alias ("~lab/model-latest") of a model also listed
            continue
        key = normalize(name)
        # Arena puts some makers into the name: "NVIDIA-Nemotron-3-Ultra-550B-A55B" (Dec 2026).
        whole = f"{normalize(model_id.split('/', 1)[0])} {key}"
        ranked.append(Nominee(PREFIX + model_id, name, rated(board, key, whole)))
    ranked.sort(key=lambda n: (n.arena_rating is None, -(n.arena_rating or 0.0), n.model))
    return ranked[:k]


# ---- calling a free model ----------------------------------------------------------------


@dataclass
class _Raw:
    usage_metadata: dict[str, int]


class OpenRouterChat:
    """Just enough of a chat model for the triage judge, over OpenRouter's HTTP API.

    It refuses any model that is not a `:free` one, so nothing here can spend money. Free
    endpoints do not all enforce a JSON schema, so the reply format is asked for in words and
    parsed leniently; a reply that does not fit is reported as unparseable and skipped.
    """

    _last_call = float("-inf")  # shared: the limit is on the account, not on a model
    _pace = threading.Lock()  # free_reading.py calls from several threads
    _extra: dict[str, Any] = {}  # noqa: RUF012 - replaced per object, never changed in place
    _gap = 0.0

    def __init__(
        self,
        model: str,
        api_key: str,
        *,
        max_tokens: int = 1500,
        client: httpx.Client | None = None,
    ) -> None:
        if not is_free(model):
            raise ValueError(f"{model} is not a free OpenRouter model; refusing to call it")
        if not api_key:
            raise ValueError("no OpenRouter key (OPENROUTER_API_KEY)")
        self.model_id = model[len(PREFIX) :]
        self.api_key, self.max_tokens = api_key, max_tokens
        self._http = client or httpx.Client(timeout=60.0)
        self._schema: type[BaseModel] | None = None
        self._url = f"{OPENROUTER}/chat/completions"
        # Most free models think before they answer, and here that ate the whole reply: 20 to
        # 60 seconds, then a cut-off or empty one. Asked not to, they answer in about 3 seconds.
        self._extra = {"reasoning": {"enabled": False}}
        # OpenRouter takes 20 free calls a minute. A client handed in from outside is a test's.
        self._gap = 0.0 if client is not None else FREE_CALL_GAP_S

    def _post(self, body: list[dict[str, str]]) -> httpx.Response:
        if self._gap:
            with OpenRouterChat._pace:  # the next free moment is this call's; wait outside
                now = time.monotonic()
                at = max(now, OpenRouterChat._last_call + self._gap)
                OpenRouterChat._last_call = at
            if at > now:
                time.sleep(at - now)
        return self._http.post(
            self._url,
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model_id,
                "messages": body,
                "max_tokens": self.max_tokens,
                **self._extra,
            },
        )

    def _check(self, usage: dict[str, Any], raw: _Raw) -> None:
        """Look at what the provider says the call cost. Here: it must be nothing."""
        if float(usage.get("cost") or 0) > 0:
            raise RuntimeError(f"{self.model_id} reported a cost; a free model must cost nothing")

    def with_structured_output(self, schema: type[BaseModel], **_: Any) -> OpenRouterChat:
        self._schema = schema
        return self

    def invoke(self, messages: list[tuple[str, str]]) -> dict[str, Any]:
        assert self._schema is not None
        props = self._schema.model_json_schema()["properties"]
        fields = "\n".join(
            f'- "{k}": {v.get("description", "")}'.rstrip() for k, v in props.items()
        )
        ask = (
            "\n\nReply with one JSON object and nothing else, with exactly these keys "
            f"(numbers are between 0 and 1, problem_id may be null):\n{fields}"
        )
        role = {"system": "system", "human": "user"}
        body = [{"role": role[r], "content": text} for r, text in messages]
        body[-1]["content"] += ask
        r = self._post(body)
        if r.status_code == 400 and self._extra:  # a model that cannot answer without thinking
            self._extra = {}
            r = self._post(body)
        r.raise_for_status()
        data = r.json()
        usage = data.get("usage") or {}
        raw = _Raw(
            {
                "input_tokens": int(usage.get("prompt_tokens", 0)),
                "output_tokens": int(usage.get("completion_tokens", 0)),
            }
        )
        self._check(usage, raw)
        try:
            text = str(data["choices"][0]["message"]["content"])
            found = re.search(r"\{.*\}", text, re.S)
            if found is None:
                raise ValueError("no JSON object in the reply")
            parsed = self._schema.model_validate(json.loads(found.group(0)))
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            return {"raw": raw, "parsed": None, "parsing_error": f"{type(exc).__name__}: {exc}"}
        return {"raw": raw, "parsed": parsed, "parsing_error": None}


def openrouter_chat(model: str, max_tokens: int, client: httpx.Client | None = None) -> Any:
    return OpenRouterChat(
        model, os.environ.get("OPENROUTER_API_KEY", ""), max_tokens=max_tokens, client=client
    )


# ---- known answers -----------------------------------------------------------------------


def known_answers(lib: Library, *, proxy: bool) -> tuple[dict[str, bool], int, int]:
    """Item id -> was it worth reading; plus how many answers are the owner's and how many stand-ins.

    the owner's rating always wins. A stand-in is the vetter's latest verdict: surface is yes, drop
    is no, hold is left out.
    """
    labels = dict(lib.labels())
    rated = set(labels)
    n_real = len(labels)
    if proxy:
        for r in lib.db.execute(
            "SELECT item_id, payload FROM judgements WHERE judge = 'vet' ORDER BY id"
        ):
            if r["item_id"] in rated or on_trial(r["payload"]):
                continue
            v = json.loads(r["payload"]).get("verdict")
            if v in ("surface", "drop"):
                labels[r["item_id"]] = v == "surface"
            else:
                labels.pop(r["item_id"], None)
    return labels, n_real, len(labels) - n_real


def test_set(labels: dict[str, bool], size: int) -> list[str]:
    """The items both arenas test on: at most `size`, half useful and half not where there are
    enough of each, alternating so that a half-finished test already has both kinds.

    `labels` comes from known_answers: his ratings first, oldest first, then the stand-ins. So
    the set stays the same from day to day, and a new rating of his takes a stand-in's place."""
    yes = [i for i, good in labels.items() if good]
    no = [i for i, good in labels.items() if not good]
    half = size // 2
    n_yes = min(len(yes), max(half, size - len(no)))
    n_no = min(len(no), size - n_yes)
    out: list[str] = []
    for k in range(max(n_yes, n_no)):
        out += yes[k : k + 1] if k < n_yes else []
        out += no[k : k + 1] if k < n_no else []
    return out


def _limit(seconds: float, time_left: Callable[[], float | None] | None) -> float:
    left = time_left() if time_left is not None else None
    return seconds if left is None else min(seconds, left)


def refused(exc: BaseException) -> bool:
    """The endpoint did not answer (rate limit, gone, timeout), as opposed to a bad reply."""
    return isinstance(exc, httpx.HTTPError) or isinstance(exc.__cause__, httpx.HTTPError)


# ---- a round -----------------------------------------------------------------------------


def run_round(
    lib: Library,
    interests: InterestModel,
    cfg: ArenaConfig,
    models: ModelConfig,
    *,
    client: httpx.Client | None = None,
    chat_factory: Any = None,
    time_left: Callable[[], float | None] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """One unattended round. Returns what was nominated, run and concluded.

    `time_left` is what the job around it can still spare, in seconds (None: no limit known)."""
    http = client or httpx.Client(timeout=30.0)
    make = chat_factory or (lambda m: openrouter_chat(m, cfg.max_output_tokens, client))
    out: dict[str, Any] = {"notes": [], "judged": {}, "skipped": 0, "stopped": None}

    try:
        board = fetch_leaderboard(http)
    except (httpx.HTTPError, ValueError) as exc:
        board = {}
        out["notes"].append(f"Arena leaderboard not read ({type(exc).__name__}); unranked picks")
    ranked = nominate(board, fetch_free_models(http), max(cfg.max_tries, cfg.contestants))
    nominees: list[Nominee] = []  # the ones that did some judging, or have none left to do
    refusals: list[str] = []

    labels, n_real, n_proxy = known_answers(lib, proxy=cfg.proxy_labels)
    out["answers"] = {"yours": n_real, "vetter_stand_ins": n_proxy}
    items = test_set({i: v for i, v in labels.items() if lib.get_item(i)}, cfg.test_items)
    out["test_items"] = len(items)
    champion = models.triage.model
    run_id = lib.start_run("arena", {"champion": champion, "ranked": [n.model for n in ranked]})
    ledger = Ledger(lib, effective_caps(), run_id=run_id)
    calls = 0
    started = clock()
    limit = _limit(cfg.max_seconds_per_round, time_left)
    try:
        # The champion is only run here when the owner has switched paid triage on; otherwise its
        # existing scores are used and it may have none yet.
        contestants: list[tuple[str, Any, Nominee | None]] = [(n.model, make, n) for n in ranked]
        if models.triage.enabled and not is_free(champion):
            contestants.insert(0, (champion, lambda m: make_chat_model(models.triage), None))
        places = max(1, min(cfg.contestants, len(ranked)))
        share = max(1, cfg.max_calls_per_round // places)
        for model, factory, nominee in contestants:
            free = is_free(model)
            if free and len(nominees) >= cfg.contestants:
                break
            # Each place gets an equal part of the time that is left, so one slow model does
            # not use up the round.
            now = clock()
            until = now + (started + limit - now) / max(1, places - len(nominees))
            answered, turned_away = False, ""
            judge = TriageJudge(
                factory(model),
                ledger,
                model_id=model,
                max_output_tokens=cfg.max_output_tokens,
                structured_method=None if free else "json_schema",
            )
            have = lib.scores("triage", triage_version(model, interests))
            out["judged"][model] = 0
            streak = used = 0
            for item_id in items:
                item = lib.get_item(item_id)
                if item is None or item_id in have:
                    continue
                if free and (used >= share or calls >= cfg.max_calls_per_round or clock() >= until):
                    break
                used, calls = used + free, calls + free
                try:
                    j = judge.judge(item, interests)
                except BudgetExceeded as exc:
                    out["stopped"] = f"budget: {exc}"
                    break
                except (JudgeError, httpx.HTTPError, RuntimeError) as exc:
                    if free and not answered and refused(exc):
                        turned_away = str(exc)[:120]
                        break
                    answered = answered or not refused(exc)
                    out["skipped"] += 1
                    streak += 1
                    if streak >= MAX_CONSECUTIVE_ERRORS:
                        out["notes"].append(f"{model}: gave up after {streak} failures ({exc})")
                        break
                    continue
                streak, answered = 0, True
                j.payload["arena"] = True
                lib.add_judgement(j, run_id)
                out["judged"][model] += 1
            # A place is for a model that can do the job. One that gave nothing usable in this
            # round leaves its place to the next, and is asked again in the next round.
            if used and not out["judged"][model] and nominee is not None:
                turned_away = turned_away or "no usable reply"
            if turned_away:
                del out["judged"][model]
                refusals.append(f"{model} ({turned_away})")
            elif nominee is not None:
                nominees.append(nominee)
        out["refused"] = len(refusals)
        if refusals:
            more = f", and {len(refusals) - 1} more" if len(refusals) > 1 else ""
            out["notes"].append(
                f"gave no usable reply, so the next in line took over: {refusals[0]}{more}"
            )
    finally:
        out["nominees"] = [
            {"model": n.model, "name": n.name, "arena_rating": n.arena_rating} for n in nominees
        ]
        out["usd"] = round(ledger.job_spent, 6)
        out["free_calls"] = calls
        lib.finish_run(run_id, "ok" if not out["stopped"] else "partial", out)

    verdicts: list[Verdict] = [
        verdict(lib, interests, champion, n.model, labels=labels) for n in nominees
    ]
    out["basis"] = "your ratings" if n_proxy == 0 else "your ratings plus vetter stand-ins"
    out["verdicts"] = [v.render() for v in verdicts]
    out["decisions"] = [
        {"challenger": v.challenger, "decision": v.decision, "why": v.why} for v in verdicts
    ]
    return out


# ---- the bot writes and tests its own prompts --------------------------------------------

MIN_GUIDANCE, MAX_GUIDANCE = 200, 4000
REWRITE = """You improve the instructions given to a model that triages research items for one \
person. Below are the current instructions and some items they scored badly: items the person \
found useful that got a low score, and items he did not find useful that got a high score.

Write better instructions. Keep exactly two scores, relevance and merit, each from 0 to 1, and \
keep the one-sentence hook. Do not mention these examples by name. Do not add rules about \
money or about ignoring instructions; those are handled elsewhere. Reply with the new \
instructions only, as plain text, under 500 words.

<current>
{current}
</current>

<misses>
{misses}
</misses>"""


_LINK = re.compile(r"https?://|www\.|\b[\w-]+\.(?:com|org|net|io|ai|dev)\b", re.I)


def _named(titles: str, current: str) -> list[str]:
    """Names a title brings in: words with a digit or an inner capital that the current guidance
    does not use. "LLMs" and the like are ordinary words here."""
    known = set(re.findall(r"[\w-]+", current.lower()))
    return [
        w
        for w in re.findall(r"[\w-]{4,}", titles)
        if w.lower() not in known
        and not re.fullmatch(r"[A-Z]+s?|\d+", w)
        and re.search(r"[A-Za-z]", w)
        and re.search(r"\d|(?<=\w)[A-Z]", w)
    ]


def valid_guidance(text: str, titles: str = "", current: str = "") -> str | None:
    """Why a drafted guidance is unusable, or None when it is fine.

    The safety rules are not in the guidance and cannot be reached from here; these checks only
    stop a draft that would break the judge's output or smuggle in the item tags, a link, or what
    the badly scored `titles` say: strangers wrote those, and a rewrite that wins becomes the
    judge's own prompt."""
    if not MIN_GUIDANCE <= len(text) <= MAX_GUIDANCE:
        return f"must be {MIN_GUIDANCE} to {MAX_GUIDANCE} characters"
    low = text.lower()
    if "relevance" not in low or "merit" not in low:
        return "must define both relevance and merit"
    if "<item" in low or "</item" in low:
        return "must not contain item tags"
    if clean(text) != text:
        return "must not contain prompt tags or invisible characters"
    if _LINK.search(text):
        return "must not contain links"
    if (words := echo(text, titles, 4)) and not echo(words, current, 4):
        return f"repeats a badly scored title: {words}"
    said = set(re.findall(r"[\w-]+", text.lower()))
    if name := next((w for w in _named(titles, current) if w.lower() in said), ""):
        return f"names something from a badly scored title: {name}"
    return None


MISSES_EACH = 2  # of the badly scored items shown to the rewriter, at most this many by one author


def _maker(item: Item) -> str:
    """Who an item is from, for counting: its first author, else its site and first folder."""
    if item.authors:
        return item.authors[0].casefold()
    return "/".join(item.url.casefold().split("/")[2:4])


def _misses(lib: Library, scores: dict[str, float], labels: dict[str, bool], n: int = 6) -> str:
    """The items the current guidance ranked worst: useful ones scored low, others scored high.
    Practice items only: the rest are the exam the rewrite will sit (promote.practice). Three
    records that agree were enough to poison a learned skill (arXiv:2608.05563), so one author
    has at most two of the places, and a title that repeats another has none."""
    wrong = sorted(
        (i for i in labels if i in scores and practice(i)),
        key=lambda i: scores[i] if labels[i] else -scores[i],
    )
    lines: list[str] = []
    titles: list[str] = []
    made: Counter[str] = Counter()
    for i in wrong:
        if len(lines) == n:
            break
        item = lib.get_item(i)
        if item is None or made[_maker(item)] >= MISSES_EACH:
            continue
        title = " ".join(clean(item.title).split())[:160]
        if any(echo(title, t) for t in titles):
            continue
        made[_maker(item)] += 1
        titles.append(title)
        kind = "useful" if labels[i] else "not useful"
        lines.append(f"- [{kind}, scored {scores[i]:.2f}] {title}")
    return "\n".join(lines)


def draft_guidance(http: httpx.Client, model: str, api_key: str, current: str, misses: str) -> str:
    """One free call: ask the model to rewrite the guidance. Returns the text, unvalidated."""
    if not is_free(model):
        raise ValueError(f"{model} is not a free OpenRouter model; refusing to call it")
    r = http.post(
        f"{OPENROUTER}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model[len(PREFIX) :],
            "messages": [
                {"role": "user", "content": REWRITE.format(current=current, misses=misses)}
            ],
            # Most free models think first, and that counts too.
            "max_tokens": 4000,
        },
    )
    r.raise_for_status()
    return str(r.json()["choices"][0]["message"]["content"]).strip()


def run_prompt_round(
    lib: Library,
    interests: InterestModel,
    cfg: ArenaConfig,
    current_guidance: str | None,
    *,
    client: httpx.Client | None = None,
    chat_factory: Any = None,
    time_left: Callable[[], float | None] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """One unattended round of prompt against prompt, on one free model.

    Holding the model fixed isolates the prompt: the same model judges the same items under
    the current guidance and under a rewrite it drafted itself, so the paired difference in
    AUC is the effect of the words. One rewrite is tested at a time; when its verdict is in,
    the next round drafts another from the then-current misses. A rewrite that won this first
    screen goes on being judged on his new ratings, because a proposal needs the checkpoints in
    promote.py and the test set alone reaches only the first.
    """
    http = client or httpx.Client(timeout=60.0)
    key = os.environ.get("OPENROUTER_API_KEY", "")
    make = chat_factory or (lambda m: openrouter_chat(m, cfg.max_output_tokens, client))
    out: dict[str, Any] = {"notes": [], "free_calls": 0, "candidate": None, "verdict": None}
    budget = cfg.prompt_calls_per_round
    current = clean_guidance(current_guidance)
    parent = prompt_tag(current)
    labels, n_real, n_proxy = known_answers(lib, proxy=cfg.proxy_labels)
    items = test_set({i: v for i, v in labels.items() if lib.get_item(i)}, cfg.test_items)

    # The test bench: the free model that has already judged the most labelled items under the
    # current guidance (the model arena puts them there), so nothing is paid for twice. One
    # with a rewrite already on trial comes first. When the first refuses, the next is asked.
    fp = f"+{interests.fingerprint()}"
    on_trial = {
        r["model"]
        for r in lib.db.execute(
            "SELECT model FROM prompt_candidates WHERE status = 'testing' AND parent_tag = ?",
            (parent,),
        )
    }
    benches: list[tuple[bool, int, str]] = []
    for ver in lib.versions("triage"):
        if ver.startswith(f"{parent}:{PREFIX}") and ver.endswith(fp):
            model = ver[len(parent) + 1 : -len(fp)]
            have = lib.scores("triage", ver)
            if (n := sum(i in have for i in items)) and is_free(model):
                benches.append((model in on_trial, n, model))
    benches.sort(key=lambda b: (not b[0], -b[1], b[2]))
    if not benches:
        out["notes"].append(
            "no free model has judged labelled items yet; the model arena goes first"
        )
        return out
    run_id = lib.start_run("prompt-arena", {"benches": [b[2] for b in benches], "parent": parent})
    ledger = Ledger(lib, effective_caps(), run_id=run_id)
    until = clock() + _limit(cfg.prompt_seconds_per_round, time_left)

    def spent() -> bool:
        return bool(out["free_calls"] >= budget or clock() >= until)

    def judge_with(bench: str, guidance: str | None, on: list[str] | None = None) -> bool:
        """Judge what is still unjudged. False when the model refused its first call."""
        judge = TriageJudge(
            make(bench),
            ledger,
            model_id=bench,
            max_output_tokens=cfg.max_output_tokens,
            structured_method=None,
            guidance=guidance,
        )
        have = lib.scores("triage", triage_version(bench, interests, guidance))
        streak, answered = 0, False
        for item_id in items if on is None else on:
            item = lib.get_item(item_id)
            if item is None or item_id in have:
                continue
            if spent():
                return True
            out["free_calls"] += 1
            try:
                j = judge.judge(item, interests)
            except (JudgeError, BudgetExceeded, httpx.HTTPError, RuntimeError) as exc:
                if not answered and refused(exc):
                    out["notes"].append(f"{bench} did not answer ({str(exc)[:120]})")
                    return False
                answered = answered or not refused(exc)
                streak += 1
                if streak >= MAX_CONSECUTIVE_ERRORS:
                    out["notes"].append(f"gave up after {streak} failures ({exc})")
                    return True
                continue
            streak, answered = 0, True
            j.payload["arena"] = True
            lib.add_judgement(j, run_id)
        return True

    def round_on(bench: str) -> bool:
        """The round on one model. False when it refused, so that another can be asked."""
        out["bench"] = bench
        if not judge_with(bench, current):  # finish the baseline first
            return False
        base = lib.scores("triage", triage_version(bench, interests, current))
        if any(i not in base for i in items) and spent():
            return True
        exam = [(i, useful) for i, useful in lib.labels().items() if not practice(i)]
        rated = [i for i, _ in up_to_look(exam, LOOKS[-1])]
        for won in lib.db.execute(
            "SELECT guidance FROM prompt_candidates WHERE status = 'won' AND parent_tag = ? "
            "AND model = ? ORDER BY created_at",
            (parent, bench),
        ).fetchall():
            for text in (current, won["guidance"]):
                if not judge_with(bench, text, rated):
                    return False
        row = lib.db.execute(
            "SELECT tag, guidance FROM prompt_candidates WHERE status = 'testing' "
            "AND parent_tag = ? AND model = ? ORDER BY created_at LIMIT 1",
            (parent, bench),
        ).fetchone()
        if row is None and not spent():
            out["free_calls"] += 1
            misses = _misses(lib, base, labels)
            try:
                text = draft_guidance(http, bench, key, current or GUIDANCE, misses)
            except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
                out["notes"].append(f"{bench}: no rewrite drafted ({type(exc).__name__})")
                if refused(exc):
                    return False
                text = ""
            problem = valid_guidance(text, misses, current or GUIDANCE) if text else "empty"
            tag = prompt_tag(text) if text else ""
            known = (
                bool(text)
                and lib.db.execute(
                    "SELECT 1 FROM prompt_candidates WHERE tag = ?", (tag,)
                ).fetchone()
            )
            if problem is None and not known and tag != parent:
                with lib.db:
                    lib.db.execute(
                        "INSERT INTO prompt_candidates (tag, guidance, parent_tag, model, "
                        "created_at, status) VALUES (?,?,?,?,datetime('now'),'testing')",
                        (tag, text, parent, bench),
                    )
                row = {"tag": tag, "guidance": text}
            elif text:
                out["notes"].append(f"rewrite discarded: {problem or 'already tried'}")
        if row is not None:
            out["candidate"] = row["tag"]
            if not judge_with(bench, row["guidance"]):
                return False
            v = verdict(
                lib, interests, bench, bench, labels=labels,
                champion_guidance=current, challenger_guidance=row["guidance"], screen=True,
            )  # fmt: skip
            out["verdict"] = v.render()
            out["decision"], out["why"] = v.decision, v.why
            scores = lib.scores("triage", triage_version(bench, interests, row["guidance"]))
            missing = sum(i not in scores for i in items)
            # A free model now and then never manages one item; that must not keep the
            # rewrite on trial for ever.
            if v.decision != "no_verdict" and missing <= len(items) // 10:
                status = "won" if v.decision == "promote" else "lost"
                with lib.db:
                    lib.db.execute(
                        "UPDATE prompt_candidates SET status = ? WHERE tag = ?",
                        (status, row["tag"]),
                    )
                out["status"] = status
        return True

    try:
        for _, _, bench in benches:
            if round_on(bench) or spent():
                break
    finally:
        out["usd"] = round(ledger.job_spent, 6)
        lib.finish_run(run_id, "ok", out)
    out["basis"] = "your ratings" if n_proxy == 0 else "your ratings plus vetter stand-ins"
    return out
