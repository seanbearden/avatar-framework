"""One scout run, start to finish.

python examples/quickstart.py
    Offline. Five invented works, and a stand-in for the language model that reads its
    answers from sample.json. No key, no network, nothing spent.

python examples/quickstart.py --live
    Real new papers and posts (arXiv and Hacker News, no key), scored by the free keyword
    judge against examples/interests.yaml, or your own file with --interests.

python examples/quickstart.py --live --model claude-haiku-5-5 --max-usd 0.25
    The same, then a language model reads the best of them. Needs a key in the environment:
    ANTHROPIC_API_KEY (and `pip install -e ".[claude]"`), or OPENROUTER_API_KEY for a model
    named openrouter/<name>:free.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from research_scout.caps import effective_caps
from research_scout.details import DetailFetcher, Evidence
from research_scout.interests import InterestModel, load_interests
from research_scout.judges.keyword import KeywordJudge
from research_scout.judges.triage import TriageJudge
from research_scout.judges.vet import VetJudge
from research_scout.ledger import Ledger
from research_scout.library import Library
from research_scout.modelconfig import ModelSpec, anthropic_format, make_chat_model
from research_scout.models import Item
from research_scout.pipeline import run_scout
from research_scout.sources.arxiv import ArxivSource
from research_scout.sources.hackernews import HackerNewsSource

HERE = Path(__file__).resolve().parent
SAMPLE = json.loads((HERE / "sample.json").read_text(encoding="utf-8"))
NOW = datetime.fromisoformat(SAMPLE["now"])


# ---- the offline parts: a source, the evidence and a model, all read from sample.json ----------


class SampleSource:
    """A source is a name, a version and `fetch`. This one reads a file."""

    name = "sample"
    version = "1"

    def fetch(self, since: datetime, interests: InterestModel) -> list[Item]:
        fields = ("id", "title", "abstract", "published")
        found = [
            Item(source=self.name, url="https://example.com/", **{f: w[f] for f in fields})
            for w in SAMPLE["works"]
        ]
        return [i for i in found if i.published >= since]


def sample_evidence(item: Item) -> str:
    readme = next(w["readme"] for w in SAMPLE["works"] if w["id"] == item.id)
    return Evidence(readme, "readme" if readme else "abstract_only")


class StandInModel:
    """Has the two methods the judges use of a LangChain chat model, and answers from the file.
    It reports a made-up token count, so the ledger has something to add up."""

    usage_metadata = {"input_tokens": 1500, "output_tokens": 200}

    def __init__(self, step: str) -> None:
        self.step = step

    def with_structured_output(self, schema: Any, **_: Any) -> StandInModel:
        self.schema = schema
        return self

    def invoke(self, messages: list[tuple[str, str]]) -> dict[str, Any]:
        title = re.search(r"<title>(.*?)</title>", messages[-1][1], re.S)
        work = next(w for w in SAMPLE["works"] if title and w["title"] == title.group(1))
        return {"raw": self, "parsed": self.schema(**work[self.step]), "parsing_error": None}


# ---- the run ---------------------------------------------------------------------------------


def judges(
    library: Library, args: argparse.Namespace, max_usd: float
) -> tuple[TriageJudge | None, VetJudge | None]:
    """The two paid judges. They share one ledger, so one cap covers both."""
    ledger = Ledger(library, effective_caps(usd_per_job=max_usd), run_id="pending")
    if not args.live:
        triage = TriageJudge(
            StandInModel("triage"), ledger, model_id="claude-haiku-5-5", max_output_tokens=1500
        )
        vet = VetJudge(
            StandInModel("vet"),
            ledger,
            model_id="claude-sonnet-5-5",
            max_output_tokens=2500,
            explore_items=0,
            detail_fn=sample_evidence,
            clock=lambda: NOW,
        )
        return triage, vet
    if not args.model:
        return None, None
    spec = ModelSpec(
        model=args.model,
        provider="openrouter" if args.model.startswith("openrouter/") else "anthropic",
        max_output_tokens=2500,
    )
    options: dict[str, Any] = {
        "model_id": spec.model,
        "max_output_tokens": spec.max_output_tokens,
        "structured_method": "json_schema" if anthropic_format(spec) else None,
    }
    model = make_chat_model(spec)
    triage = TriageJudge(model, ledger, max_items=args.items, **options)
    evidence = DetailFetcher(readmes=True, papers=True, pages=False)
    vet = VetJudge(
        make_chat_model(spec), ledger, max_items=3, explore_items=0, detail_fn=evidence, **options
    )
    return triage, vet


def scout(library: Library, interests: InterestModel, args: argparse.Namespace, max_usd: float):
    triage, vet = judges(library, args, max_usd)
    sources = [ArxivSource(), HackerNewsSource()] if args.live else [SampleSource()]
    return run_scout(
        library,
        sources,
        [KeywordJudge()],
        interests,
        now=None if args.live else NOW,
        lookback=timedelta(days=args.days),
        triage=triage,
        vet=vet,
    )


def trouble(step: dict[str, Any]) -> None:
    """A model call that fails is skipped; three in a row, or the cap, end the step."""
    if step["skipped"]:
        print(f"   {step['skipped']} skipped: the call failed or the answer did not fit")
    if step["stopped"]:
        print(f"   Stopped early: {step['stopped'].splitlines()[0]}")


def show(library: Library, run: dict[str, Any], live: bool) -> None:
    counts = ", ".join(f"{name} {c['fetched']}" for name, c in run["counts"].items())
    print(f"Fetched: {counts or 'nothing'}")
    for source, error in run["errors"].items():
        print(f"  {source} failed, the run went on: {error}")

    print("\n1. Keyword judge (free): how much of your vocabulary is in it")
    found = library.top("keyword", limit=5, min_score=0.0)
    if not found:
        print("   No matches. Try more --days, or other keywords in the interests file.")
    for item, j in found:
        print(f"   {j.score:.2f}  {item.title}")
        if live:
            print(f"         {item.url}")

    if not run["triage"]:
        return
    print("\n2. Triage (a cheap model reads the abstract): relevance x merit")
    for _, j in library.top("triage", limit=5):
        print(f"   {j.score:.2f}  {j.payload['hook']}")
    trouble(run["triage"])

    print("\n3. Vetting (a stronger model reads the evidence): a verdict with quotes")
    for item, j in library.top("vet", limit=5):
        print(f"   {j.payload['verdict'].upper():8} {item.title}")
        said = j.payload.get("verdict_model")
        if said:
            print(f"            The model said {said}. Its quote is not in the text, so: hold.")
    spent = library.stats()["usd_total"]
    print(f"\nLedger: ${spent:.4f}" + ("" if live else " at list prices, had the model been real"))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--live", action="store_true", help="fetch real papers and posts")
    p.add_argument("--interests", type=Path, default=HERE / "interests.yaml")
    p.add_argument("--db", default=":memory:", help="keep the library in this file (SQLite)")
    p.add_argument("--days", type=float, default=3, help="how far back a first run looks")
    p.add_argument("--model", help="with --live: the language model that reads the best finds")
    p.add_argument("--items", type=int, default=10, help="with --model: how many finds it reads")
    p.add_argument("--max-usd", type=float, default=0.25, help="with --model: stop before this")
    args = p.parse_args(argv)
    if args.model and not args.live:
        p.error("--model needs --live; the offline example uses a stand-in")

    interests = load_interests(args.interests)
    library = Library(args.db)
    show(library, scout(library, interests, args, args.max_usd), args.live)
    library.close()

    if not args.live:
        broke = Library(":memory:")
        run = scout(broke, interests, args, max_usd=0.0005)
        print("\n4. The same run with a cap of $0.0005: the call is refused before it is made")
        print(f"   {run['triage']['stopped']}")
        print(f"   The free part still ran: {run['judged']} works scored. Status: {run['status']}.")
        broke.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
