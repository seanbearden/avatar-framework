"""One scout run, start to finish, offline: python examples/quickstart.py

Five invented works, and a stand-in for the language model that reads its answers from
sample.json. No key, no network, nothing spent. For real papers and posts there is the
`avatar-scout` command (README.md).
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from avatar_framework import Scout
from avatar_framework.cli import template
from research_scout.details import Evidence
from research_scout.interests import InterestModel
from research_scout.models import Item

SAMPLE = json.loads((Path(__file__).parent / "sample.json").read_text(encoding="utf-8"))
NOW = datetime.fromisoformat(SAMPLE["now"])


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
    """Has what the judges use of a LangChain chat model, and answers from the file. It reports
    a made-up token count, so the ledger has something to add up."""

    usage_metadata = {"input_tokens": 1500, "output_tokens": 200}
    max_tokens = 1500

    def __init__(self, step: str, model: str) -> None:
        self.step = step
        self.model = model

    def with_structured_output(self, schema: Any, **_: Any) -> StandInModel:
        self.schema = schema
        return self

    def invoke(self, messages: list[tuple[str, str]]) -> dict[str, Any]:
        title = re.search(r"<title>(.*?)</title>", messages[-1][1], re.S)
        work = next(w for w in SAMPLE["works"] if title and w["title"] == title.group(1))
        return {"raw": self, "parsed": self.schema(**work[self.step]), "parsing_error": None}


def scout(db: str, max_usd: float) -> Scout:
    return Scout(
        InterestModel.model_validate(yaml.safe_load(template())),
        db=db,
        model=StandInModel("triage", "claude-haiku-5-5"),
        vet_model=StandInModel("vet", "claude-sonnet-5-5"),
        max_usd=max_usd,
        sources=[SampleSource()],
        evidence=sample_evidence,
        clock=lambda: NOW,
    )


def main(db: str = ":memory:") -> int:
    with scout(db, max_usd=0.25) as s:
        run = s.run()
        print("Fetched:", ", ".join(f"{name} {c['fetched']}" for name, c in run["counts"].items()))

        print("\n1. Keyword judge (free): how much of your vocabulary is in it")
        for item, j in s.library.top("keyword", limit=5, min_score=0.0):
            print(f"   {j.score:.2f}  {item.title}")

        print("\n2. Triage (a cheap model reads the abstract): relevance x merit")
        for _, j in s.library.top("triage", limit=5):
            print(f"   {j.score:.2f}  {j.payload['hook']}")

        print("\n3. Vetting (a stronger model reads the evidence): a verdict with quotes")
        for item, j in s.library.top("vet", limit=5):
            print(f"   {j.payload['verdict'].upper():8} {item.title}")
            if said := j.payload.get("verdict_model"):
                print(f"            The model said {said}. Its quote is not in the text, so: hold.")
        print(f"\nLedger: ${s.spent():.4f} at list prices, had the model been real")

    with scout(":memory:", max_usd=0.0005) as broke:
        run = broke.run()
        print("\n4. The same run with a cap of $0.0005: the call is refused before it is made")
        print(f"   {run['triage']['stopped']}")
        print(f"   The free part still ran: {run['judged']} works scored. Status: {run['status']}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
