"""Reading for free: OpenRouter's free models read what the paid triage places do not reach.

OpenRouter gives an account that ever bought $10 of credit 1,000 free requests a day, 20 a minute
(50 a day without). The arena (arena.py) uses at most about a hundred. Meanwhile the scout collects
about 600 items a day and has 150 triage places. The week that read the rest as well (read_more.py)
showed that most of what the owner found useful was there. So the free requests read it.

How it fits into a run:

1. `allowance` asks OpenRouter what is used and what the limit is today. Nothing here assumes the
   limit: when it changes, or cannot be read, the reading follows. The arena's share is set aside.
2. Calls go out on threads of their own from the start of the run, at the pace the account allows
   for all free calls together, while the scout fetches, vets and runs its lanes. Only the calls
   run there: the library stays with the main thread, which stores the answers (`collect`).
3. A free model's score decides nothing by itself. It is marked as a trial (`on_trial`), and the
   best of them get a part of the next run's ordinary triage places (pipeline.select_for_triage),
   where the paid model reads them afresh. The number of paid calls does not grow.

Which free model reads: the ones that did best on items with a known answer in the arena, then
those not tested yet, by Arena rating. One that refuses gives its place to the next.

What is sent is what the arena sends: the public text of an item and the problem statements of
config/interests.yaml. Free providers may train on it. Links other agents sent stay out, because
the limit on how many of one sender's are read is a defense (docs/abuse.md).
"""

from __future__ import annotations

import os
import threading
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from .arena import (
    OPENROUTER,
    ArenaConfig,
    Nominee,
    fetch_free_models,
    fetch_leaderboard,
    known_answers,
    nominate,
    openrouter_chat,
    refused,
)
from .caps import effective_caps
from .clock import utc_iso
from .errtext import error_text
from .evaluate import auc
from .interests import InterestModel
from .judges.triage import JudgeError, TriageJudge, TriageOutput, build_prompt
from .ledger import Ledger
from .library import Library, on_trial
from .models import Item
from .promote import MIN_PER_CLASS, triage_version
from .read_more import ReadMoreConfig, reached, the_rest

PURPOSE = "free-reading"
RUN = "free-reading"  # the kind of run its judgements belong to
CURSOR = "free:allowance"  # what OpenRouter said last, for the digest
PEERS = "peers"  # peers.SOURCE
MIN_AUC = 0.6  # a model that sorts known answers worse than this does not read
# Failures in a row after which the next model takes over.
GIVE_UP = 3


@dataclass(frozen=True)
class Allowance:
    """Free requests of the whole account today, whichever key or job made them."""

    used: int
    limit: int

    @property
    def left(self) -> int:
        return max(0, self.limit - self.used)


def allowance(client: httpx.Client, api_key: str) -> Allowance | None:
    """What OpenRouter says of today's free requests, or None when it does not say."""
    try:
        r = client.get(f"{OPENROUTER}/key", headers={"Authorization": f"Bearer {api_key}"})
        r.raise_for_status()
        said = r.json()["data"]["free_model_daily_requests"]
        return Allowance(used=max(0, int(said["used"])), limit=max(0, int(said["limit"])))
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        return None


def within(cfg: ArenaConfig, left: int) -> ArenaConfig | None:
    """The arena's settings, cut to the requests that are left. None when there are too few for
    a round to say anything."""
    wanted = cfg.max_calls_per_round + cfg.prompt_calls_per_round
    if left >= wanted:
        return cfg
    models = left * cfg.max_calls_per_round // wanted
    if models < 1:
        return None
    return cfg.model_copy(
        update={"max_calls_per_round": models, "prompt_calls_per_round": left - models}
    )


# ---- who reads, and what -------------------------------------------------------------------


def readers(
    lib: Library, interests: InterestModel, ranked: list[Nominee], *, proxy: bool
) -> list[str]:
    """The free models in the order they are asked: tested ones by how well they sorted the items
    with a known answer, then the untested by Arena rating. The ones that did badly are left out."""
    labels, _, _ = known_answers(lib, proxy=proxy)
    tested: list[tuple[float, str]] = []
    untested: list[str] = []
    for n in ranked:
        scores = lib.scores("triage", triage_version(n.model, interests))
        good = [scores[i] for i, useful in labels.items() if useful and i in scores]
        bad = [scores[i] for i, useful in labels.items() if not useful and i in scores]
        value = auc(good, bad)
        if value is None or min(len(good), len(bad)) < MIN_PER_CLASS:
            untested.append(n.model)
        elif value >= MIN_AUC:
            tested.append((value, n.model))
    return [m for _, m in sorted(tested, key=lambda t: -t[0])] + untested


def read_free(lib: Library, since: datetime) -> dict[str, dict[str, float]]:
    """Judge version -> item id -> score, of what free models read since then."""
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for r in lib.db.execute(
        "SELECT item_id, judge_version, score FROM judgements WHERE judge = 'triage' "
        "AND created_at >= ? AND json_extract(payload, '$.free_read') = 1 ORDER BY id",
        (utc_iso(since),),
    ):
        out[r["judge_version"]][r["item_id"]] = float(r["score"])
    return out


def liked(lib: Library, since: datetime, floor: float) -> dict[str, float]:
    """Item id -> its place among all that the same model read, 1 for the best, of the items
    scored at `floor` or more. Places and not scores, because two models do not use the scale
    alike. An item that two models read has the better of its places."""
    out: dict[str, float] = {}
    for scores in read_free(lib, since).values():
        values = sorted(scores.values())
        for item_id, score in scores.items():
            if score >= floor:
                below = sum(v <= score for v in values) / len(values)
                out[item_id] = max(out.get(item_id, 0.0), below)
    return out


# ---- the reading ---------------------------------------------------------------------------


@dataclass
class _Answer:
    item: Item
    prompt: str
    model: str
    result: Any = None
    error: JudgeError | None = None


class FreeReader:
    """Reads on threads while the run goes on. Everything but `_work` belongs to the main thread."""

    def __init__(
        self,
        lib: Library,
        interests: InterestModel,
        cfg: ArenaConfig,
        champion: TriageJudge,
        models: list[str],
        allowed: Allowance,
        *,
        chat_factory: Callable[[str], Any],
    ) -> None:
        self.lib, self.interests, self.cfg, self.champion = lib, interests, cfg, champion
        self.allowed = allowed
        self.most = min(
            cfg.reading.max_calls_per_run,
            max(0, allowed.left - cfg.max_calls_per_round - cfg.prompt_calls_per_round),
        )
        self.run_id = lib.start_run(RUN, {"models": models, "most": self.most})
        ledger = Ledger(lib, effective_caps(), run_id=self.run_id)
        self.judges = {
            m: TriageJudge(
                chat_factory(m),
                ledger,
                model_id=m,
                max_output_tokens=cfg.max_output_tokens,
                structured_method=None,
            )
            for m in models
        }
        self._models = deque(models)
        self._queue: deque[tuple[Item, str]] = deque()
        self._given: set[str] = set()
        self._done: deque[_Answer] = deque()
        self._cond = threading.Condition()
        self._streak = self._calls = self._busy = 0
        self._paused = self._stopped = False
        self._threads: list[threading.Thread] = []
        self.out: dict[str, Any] = {"read": 0, "failed": 0, "by": {}}
        self._closed = False

    # -- the main thread

    def feed(self, now: datetime) -> None:
        """Give it what is unread now, best keyword score first."""
        more = ReadMoreConfig(
            window_hours=self.cfg.reading.window_hours, max_items_per_run=max(1, self.most)
        )
        since = now - timedelta(hours=more.window_hours)
        known = {i for scores in read_free(self.lib, since).values() for i in scores}
        items = the_rest(
            self.lib, self.champion, self.interests, more, now, {PEERS}, known | self._in_hand()
        )
        fresh = deque((i, build_prompt(i, self.interests)) for i in items)
        with self._cond:
            self._queue = fresh
            self._cond.notify_all()
        if not self._threads and self.most > 0:
            for _ in range(self.cfg.reading.calls_at_once):
                t = threading.Thread(target=self._work, name="free-reading", daemon=True)
                self._threads.append(t)
                t.start()

    def _in_hand(self) -> set[str]:
        """Items asked about in this run already: read, failed or under way."""
        with self._cond:
            return set(self._given)

    def collect(self) -> int:
        """Store the answers that are in. Returns how many could be used."""
        n = 0
        while self._done:
            a = self._done.popleft()

            def answer(a: _Answer = a) -> Any:
                if a.error is not None:
                    raise a.error
                return a.result

            try:
                j = self.judges[a.model].read(a.item, self.interests, a.prompt, answer, PURPOSE)
            except JudgeError:
                self.out["failed"] += 1
                continue
            j.payload.update({"arena": True, "free_read": True})
            self.lib.add_judgement(j, self.run_id)
            self.out["by"][a.model] = self.out["by"].get(a.model, 0) + 1
            n += 1
        self.out["read"] += n
        return n

    def favourites(self) -> dict[str, float]:
        """`liked`, over this run's reading and the last ones'."""
        since = datetime.now(UTC) - timedelta(hours=2 * self.cfg.reading.window_hours)
        return liked(self.lib, since, self.cfg.reading.min_score)

    def places(self, room: int) -> int:
        """How many of the run's remaining triage places the favourites may have."""
        return round(room * self.cfg.reading.places)

    def pause(self) -> None:
        """Start no new call, so that the arena has the account's pace to itself."""
        with self._cond:
            self._paused = True

    def resume(self) -> None:
        with self._cond:
            self._paused = False
            self._cond.notify_all()

    def wait(self, seconds: float) -> None:
        """Let it go on for up to this long, or until nothing is left to read."""
        with self._cond:
            self._cond.wait_for(self._idle, timeout=max(0.0, seconds))

    def _idle(self) -> bool:
        return not self._busy and (not self._queue or not self._may_call())

    def close(self, grace: float = 20.0) -> dict[str, Any]:
        """Stop, store what is in, and say what was done. A call that hangs is not waited for."""
        if self._closed:
            return self.out
        self._closed = True
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
            self._cond.wait_for(lambda: not self._busy, timeout=grace)
            left, calls, hung = len(self._queue), self._calls, self._busy
        if not hung:
            for t in self._threads:
                t.join(timeout=5)
        self.collect()
        self.out |= {"calls": calls, "unread": left, "limit": self.allowed.limit}
        self.out["used_before"] = self.allowed.used
        if not self._models:
            self.out["note"] = "every free model refused or gave nothing usable"
        self.lib.finish_run(self.run_id, "ok", self.out)
        return self.out

    # -- the reading threads

    def _may_call(self) -> bool:
        return not self._stopped and bool(self._models) and self._calls < self.most

    def _work(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(
                    lambda: (
                        self._stopped
                        or (self._queue and not self._paused and self._may_call())
                        or not self._may_call()
                    )
                )
                if not self._may_call():
                    self._cond.notify_all()
                    return
                (item, prompt), model = self._queue.popleft(), self._models[0]
                self._given.add(item.id)
                self._calls += 1
                self._busy += 1
            a = _Answer(item, prompt, model)
            try:
                a.result = self.judges[model].ask(prompt)
                good = isinstance(a.result.get("parsed"), TriageOutput)
            except JudgeError as exc:
                a.error, good = exc, False
            except Exception as exc:  # noqa: BLE001 - a thread that dies would leave `_busy` up
                a.error, good = JudgeError(error_text(exc)), False
            with self._cond:
                self._busy -= 1
                turned_away = a.error is not None and refused(a.error)
                if model == (self._models[0] if self._models else None):
                    self._streak = 0 if good else self._streak + 1
                    if self._streak >= GIVE_UP:
                        self._models.popleft()
                        self._streak = 0
                if turned_away and not self._stopped:  # not read by anyone: for the next model
                    self._queue.append((item, prompt))
                else:
                    self._done.append(a)
                self._cond.notify_all()


def start(
    lib: Library,
    interests: InterestModel,
    cfg: ArenaConfig,
    champion: TriageJudge,
    now: datetime,
    *,
    client: httpx.Client | None = None,
    chat_factory: Callable[[str], Any] | None = None,
) -> tuple[FreeReader | None, dict[str, Any]]:
    """A reader at work, or None and why not."""
    http = client or httpx.Client(timeout=30.0)
    allowed = allowance(http, os.environ.get("OPENROUTER_API_KEY", ""))
    if allowed is None:
        return None, {"note": "OpenRouter did not say how many free requests are left"}
    lib.set_cursor(CURSOR, f"{allowed.used}/{allowed.limit}")
    try:
        board = fetch_leaderboard(http)
    except (httpx.HTTPError, ValueError):
        board = {}  # unranked picks, as in the arena
    ranked = nominate(board, fetch_free_models(http), cfg.max_tries)
    models = readers(lib, interests, ranked, proxy=cfg.proxy_labels)
    said = {"limit": allowed.limit, "used_before": allowed.used}
    if not models:
        return None, said | {"note": "no free model to read with"}
    make = chat_factory or (lambda m: openrouter_chat(m, cfg.max_output_tokens, client))
    reader = FreeReader(lib, interests, cfg, champion, models, allowed, chat_factory=make)
    if reader.most < 1:
        reader.close()
        return None, said | {"note": "today's free requests are needed for the arena"}
    reader.feed(now)
    return reader, said


# ---- what came of it -----------------------------------------------------------------------


def digest_lines(lib: Library, now: datetime, days: int = 7) -> list[str]:
    """What free models read in the last days, and how much of it held up further on."""
    since = now - timedelta(days=days)
    free = {i for scores in read_free(lib, since).values() for i in scores}
    if not free:
        return []
    at = utc_iso(since)
    later: dict[str, set[str]] = {"triage": set(), "vet": set()}
    for r in lib.db.execute(
        "SELECT item_id, judge, payload FROM judgements WHERE judge IN ('triage', 'vet') "
        "AND created_at >= ?",
        (at,),
    ):
        if r["item_id"] in free and not on_trial(r["payload"]):
            later[r["judge"]].add(r["item_id"])
    sent, labels = free & reached(lib, at), lib.labels()
    rated = [labels[i] for i in sent if i in labels]
    calls = lib.db.execute(
        "SELECT COUNT(*) FROM costs WHERE usd = 0 AND model LIKE 'openrouter/%' AND ts >= ?",
        (utc_iso(now.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)),),
    ).fetchone()[0]
    limit = (lib.get_cursor(CURSOR) or "/").split("/")[1]
    return [
        f"**Read by free models** (last {days} days, $0): {len(free):,} items past the usual "
        f"places. {len(later['triage'])} of them were then read by the paid model, "
        f"{len(later['vet'])} vetted, {len(sent)} reached you, {sum(rated)} useful of "
        f"{len(rated)} rated. Free requests answered today: {calls:,}"
        + (f" of {int(limit):,} allowed." if limit.isdigit() else "."),
        "",
    ]
