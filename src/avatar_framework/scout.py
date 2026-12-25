"""A scout in a few lines: what you care about in, the finds worth your time out.

    scout = Scout("interests.yaml", db="scout.sqlite")
    scout.run()
    for find in scout.finds():
        print(find.title, find.url, find.why)

It wires together what `research_scout` holds: the sources, the free keyword judge and, once
a model is given, triage and vetting under one spending cap. Use those parts directly when you
need more than this offers.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from research_scout.caps import effective_caps
from research_scout.details import DetailFetcher
from research_scout.interests import InterestModel, load_interests
from research_scout.judges.base import Judge
from research_scout.judges.keyword import KeywordJudge
from research_scout.judges.triage import TriageJudge
from research_scout.judges.vet import VetJudge
from research_scout.ledger import Ledger, list_price
from research_scout.library import Library
from research_scout.modelconfig import ModelSpec, make_chat_model
from research_scout.models import Item
from research_scout.pipeline import run_scout
from research_scout.sources import SOURCES, Source

from .chatmodel import model_name, output_limit
from .quality import Quality, left_out, measure

TRIAGE_OUTPUT = 1500
VET_OUTPUT = 2500


@dataclass(frozen=True)
class Find:
    """One item, with the opinion of the last judge that read it."""

    id: str
    title: str
    url: str
    step: str  # "vet", "triage" or "keyword"
    score: float
    verdict: str  # "surface", "hold" or "drop" once vetted, else ""
    why: str


class Scout:
    """`model` is a Claude model's name, "openrouter/<name>:free", "<provider>:<name>" for any
    other provider LangChain knows, or a LangChain chat model you made. Without one, only the
    free keyword judge runs. `price` is (USD per million input tokens, per million output) and is
    needed for a model whose price the ledger does not know. `max_usd` is for one run.
    """

    def __init__(
        self,
        interests: InterestModel | str | Path,
        *,
        db: str | Path = "scout.sqlite",
        model: Any = None,
        vet_model: Any = None,
        price: tuple[float, float] | None = None,
        max_usd: float = 0.25,
        triage_items: int = 10,
        vet_items: int = 3,
        sources: Sequence[Source] | None = None,
        judges: Sequence[Judge] | None = None,
        evidence: Callable[[Item], str] | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        if not isinstance(interests, InterestModel):
            interests = load_interests(Path(interests))
        self.interests = interests
        self.sources = [make() for make in SOURCES.values()] if sources is None else list(sources)
        self.judges: list[Judge] = [KeywordJudge()] if judges is None else list(judges)
        self.library = Library(db)
        self._clock = clock
        self._max_usd = max_usd
        self._items = (triage_items, vet_items)
        self._evidence = evidence
        self._models: tuple[_Model, _Model] | None = None
        if model is not None:
            self._models = (
                _model(model, TRIAGE_OUTPUT),
                _model(model if vet_model is None else vet_model, VET_OUTPUT),
            )
            if price is not None:
                self.library.set_model_prices({m.id: price for m in self._models}, "given")
            ledger = self._ledger()  # it reads the library's prices
            for m in self._models:
                _check_price(ledger, m.id)

    def _ledger(self) -> Ledger:
        return Ledger(self.library, effective_caps(usd_per_job=self._max_usd), run_id="pending")

    def _paid(self) -> dict[str, Any]:
        """The two judges that call a model. They share a ledger, so one cap covers both."""
        if self._models is None:
            return {}
        small, large = self._models
        ledger = self._ledger()
        return {
            "triage": TriageJudge(
                small.chat,
                ledger,
                model_id=small.id,
                max_output_tokens=TRIAGE_OUTPUT,
                max_items=self._items[0],
                structured_method=small.method,
            ),
            "vet": VetJudge(
                large.chat,
                ledger,
                model_id=large.id,
                max_output_tokens=VET_OUTPUT,
                max_items=self._items[1],
                explore_items=0,
                detail_fn=self._evidence or DetailFetcher(readmes=True, papers=True, pages=False),
                structured_method=large.method,
                clock=self._clock,
            ),
        }

    def run(self, *, days: float = 3) -> dict[str, Any]:
        """Fetch what is new, judge it, and return what happened. A first run looks `days` back;
        later ones start where the last stopped. Killed halfway, the next one picks up the rest:
        every judgement is saved as it is made."""
        return run_scout(
            self.library,
            self.sources,
            self.judges,
            self.interests,
            now=self._clock(),
            lookback=timedelta(days=days),
            fetch_together=True,
            **self._paid(),
        )

    def finds(self, limit: int = 10) -> list[Find]:
        """The best of the library: vetted items first, then triaged ones, then keyword matches.
        What the vetter dropped is left out."""
        out: dict[str, Find] = {}
        dropped: set[str] = set()
        for step in ("vet", "triage", *(j.name for j in self.judges)):
            # All the vetter read (-1: no limit), so that nothing it dropped comes back below.
            # Then enough to fill the list whatever the steps before have taken.
            most = -1 if step == "vet" else limit + len(out) + len(dropped)
            for item, j in self.library.top(step, limit=most):
                p = j.payload
                verdict = str(p.get("verdict") or "")
                if verdict == "drop":
                    dropped.add(item.id)
                if item.id in out or item.id in dropped or j.score <= 0:
                    continue
                matched = p.get("matched")
                why = p.get("hook") or p.get("summary") or p.get("reason") or ""
                if not why and matched:
                    why = f"matches {', '.join(map(str, matched))}"
                if p.get("verdict_model"):  # quotes.py found none of its quotes in the text
                    why = f"the model said {p['verdict_model']}, on a quote not in the text. {why}"
                out[item.id] = Find(item.id, item.title, item.url, step, j.score, verdict, str(why))
        return list(out.values())[:limit]

    def rate(self, item_id: str, kind: str) -> None:
        """Say what a find was worth: useful, not_useful, knew_it or wrong. Ratings are what
        `research_scout.promote` measures a new model against."""
        self.library.add_feedback(item_id, kind)

    def quality(self) -> Quality:
        """How good the finds have been by your ratings, with how sure that is (quality.py)."""
        return measure(self.library)

    def left_out(self, n: int = 10) -> list[Item]:
        """`n` random items it judged and did not show. Rate them too: only that says what it
        misses."""
        return left_out(self.library, n)

    def spent(self) -> float:
        """USD in the ledger, over every run of this library."""
        return float(self.library.stats()["usd_total"])

    def close(self) -> None:
        self.library.close()

    def __enter__(self) -> Scout:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


@dataclass(frozen=True)
class _Model:
    chat: Any
    id: str
    method: str | None  # how it is asked for structured output; None: the provider's default


def _model(model: Any, max_output: int) -> _Model:
    if not isinstance(model, str):
        name, limit = model_name(model), output_limit(model)
        if limit is None or limit > max_output:
            raise ValueError(
                f"set max_tokens={max_output} or less on {name}: the cap counts on that limit"
            )
        return _Model(model, name, None)
    if model.startswith("claude-") or model.startswith("openrouter/"):
        free = model.startswith("openrouter/")
        spec = ModelSpec(
            model=model,
            provider="openrouter" if free else "anthropic",
            max_output_tokens=max_output,
        )
        return _Model(make_chat_model(spec), model, None if free else "json_schema")
    if ":" not in model:
        raise ValueError(f"write {model!r} as <provider>:<name>, for example openai:<name>")
    try:
        from langchain.chat_models import init_chat_model
    except ImportError as exc:
        raise RuntimeError(
            'this model needs langchain: pip install "avatar-framework[agents]"'
        ) from exc
    # No retries: a failed call is skipped, so one bad item cannot multiply what is spent.
    chat = init_chat_model(model, max_tokens=max_output, max_retries=0)
    if output_limit(chat) is None and hasattr(chat, "num_predict"):  # Ollama's own name for it
        chat = init_chat_model(model, num_predict=max_output)
    if output_limit(chat) is None:
        raise ValueError(f"{model}: nothing limits what it may write, so no cap can hold")
    return _Model(chat, model.split(":", 1)[1], None)


def _check_price(ledger: Ledger, model: str) -> None:
    try:
        list_price(model)
    except KeyError:
        raise ValueError(
            f"no price for {model}: give price=(usd_per_million_input, usd_per_million_output), "
            "or (0, 0) for a model on your own machine"
        ) from None
