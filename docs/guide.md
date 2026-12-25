# Guide

How a run works, and how to change each part. The code blocks marked `python` run as they
are, in order; `tests/test_guide.py` runs them.

## A run

```text
sources -> library -> keyword judge -> triage -> vetting -> second looks at held items
           (SQLite)   free             paid      paid       paid, only on new evidence
```

`run_scout` in [`pipeline.py`](../src/research_scout/pipeline.py) does all of it, as a LangGraph
graph. The paid steps exist only when you pass a triage judge and a vetting judge.
[`Scout`](../src/avatar_framework/scout.py) wires up the usual case; the sections below use the
parts themselves.

- A source that fails is recorded and the run goes on with the others. Its bookmark does not
  move, so the next run covers the gap.
- No judgement is overwritten. A new judge, prompt or interests file scores everything again beside
  the old scores, which is what lets you compare them.
- There is no LangGraph checkpointer, on purpose. Every item and judgement is saved in the
  library as it is made, and each step asks the library what is left to do. A run that is killed
  is finished by the next one, and nothing is paid for twice except the one call that was open.

## Your interests

A `problem` has a statement in your own words, which language models read, and keywords, which
the free judge counts.

```python
from research_scout.interests import InterestModel

interests = InterestModel.model_validate(
    {
        "problems": [
            {
                "id": "tides",
                "statement": "I want better tide forecasts for small harbours.",
                "keywords": ["tide", "harbour", "sea level"],
            }
        ]
    }
)
```

[`interests.yaml`](../src/avatar_framework/interests.yaml) is the same thing as a file, with
the search terms for each source. `load_interests(path)` reads it.

## Add a source

A source has a name, a version and `fetch`, which returns what is new since a time.
Storage, duplicates and bookmarks are the pipeline's job.

```python
from datetime import UTC, datetime

from research_scout.models import Item


class HarbourNews:
    name = "harbour-news"
    version = "1"

    def fetch(self, since, interests):
        return [
            Item(
                id="harbour-news:1",  # stable, and starts with the source's name
                source=self.name,
                title="A tide gauge you can build in a harbour",
                abstract="Plans, code and a year of sea level readings.",
                url="https://example.com/tide-gauge",
                published=datetime.now(UTC),
            )
        ]
```

## Add a judge

A free judge maps an item to a score between 0 and 1. Change `version` whenever its logic
changes, and the library is scored again.

```python
from research_scout.judges.base import effective_version
from research_scout.models import Judgement


class BuildableJudge:
    """Likes things you can build."""

    name = "buildable"
    version = "1"

    def judge(self, item, interests):
        hit = "build" in item.title.lower()
        return Judgement(
            judge=self.name,
            judge_version=effective_version(self, interests),
            item_id=item.id,
            score=1.0 if hit else 0.0,
        )
```

## Run it and read the library

```python
from research_scout.judges.keyword import KeywordJudge
from research_scout.library import Library
from research_scout.pipeline import run_scout

library = Library(":memory:")  # or a file name
result = run_scout(library, [HarbourNews()], [KeywordJudge(), BuildableJudge()], interests)
assert result["status"] == "ok"

for item, judgement in library.top("keyword", limit=10):
    print(round(judgement.score, 2), item.title, judgement.payload["matched"])
```

The library is an ordinary SQLite file, so any SQL tool opens it. The main tables are `items`,
`sightings`, `judgements`, `escalations`, `costs`, `feedback` and `runs`.

```python
rows = library.db.execute("SELECT judge, COUNT(*), AVG(score) FROM judgements GROUP BY judge")
print([tuple(r) for r in rows])
```

Tell it what you thought of a find. Your ratings are what a new model is measured against:

```python
library.add_feedback("harbour-news:1", "useful")  # or not_useful, knew_it, wrong
```

`avatar_framework.quality.measure(library)` turns the ratings into three numbers with their 95%
intervals: how many finds were useful, how many of the items left out were, and whether a higher
score means a better find. Each counts as it stood when you rated it.

## Use a language model

`Scout(..., model=...)` takes a name or any LangChain chat model that can give structured output.
`TriageJudge` and `VetJudge` take the same if you build the judges yourself. A model needs a price before the
ledger allows a call: Claude's are in [`ledger.py`](../src/research_scout/ledger.py), with the date
they were read, so check them against the provider's current list. OpenRouter's `:free` models cost
nothing and need none. Any other price is yours to give.

A second, dearer model for the last step is `Scout(..., vet_model=...)`.

`promote.py` compares two models on the items you rated and says which one ranks them better, with the
uncertainty of the difference. It proposes; it does not switch.

## Limits

[`caps.py`](../src/research_scout/caps.py) holds the limits per run, day and month as constants.
At run time they can only go down:

```python
from research_scout.caps import MAX_USD_PER_JOB, effective_caps

assert effective_caps(usd_per_job=0.10).usd_per_job == 0.10
assert effective_caps(usd_per_job=1_000_000).usd_per_job == MAX_USD_PER_JOB
```

To raise one, edit the constant, so that the change is a commit someone can see.

## Guard another agent

[`guards.py`](../src/avatar_framework/guards.py) has the cap, the two defences and the quote check as
LangChain middleware; [`guarded_agent.py`](../examples/guarded_agent.py) runs them. Put `SpendCap`
last in the list, so that it sees every retry and the model a fallback chose, and set
`max_retries=0` on the chat model, whose own retries no middleware can see. It cannot tell
what an image, a sound or a file costs, so it refuses a prompt with one until you say the most that one can
cost: `SpendCap(..., media_tokens={"image": 5000})`. Your provider's documentation has the number.
The other guards read text only: an order drawn in a picture, or inside a file that a tool returns,
passes the fence and the cleaning step. `HoldTools` still applies to what the agent then does.

[`holds.py`](../src/avatar_framework/holds.py) has `HoldTools`, which goes first in the list. To set it up,
sort your tools:

- It only looks something up: name it in `reads`. A tool that opens any address it is given is not
  one, because the address can carry data out.
- It acts: name in `targets` the arguments that say who gets it or what is changed.
- You are not sure: leave it out. Every argument is then checked, and it asks more often.

To ask a person outside the conversation, with a checkpointer on the agent:

```python
from avatar_framework.holds import HoldTools
from langgraph.types import interrupt

HoldTools(
    reads=["read_page"],
    targets={"pay": ["to"]},
    approve=lambda call, names: interrupt({"call": call["args"], "not_from_the_user": names}),
)
```

The run stops there; `agent.invoke(Command(resume=True), thread)` lets the call go through and
`resume=False` holds it.

### Subagents

Middleware sees only its own agent. A subagent without the guards has none of them: its model calls are
in no limit, and what its tools return is not fenced. That includes the general-purpose subagent
that Deep Agents adds by itself. So give every subagent the same list:

```py
from deepagents import create_deep_agent
from deepagents.middleware.subagents import GENERAL_PURPOSE_SUBAGENT

guards = [HoldTools(reads=["task", "read_page"], targets={"pay": ["to"]}), FenceTools(), cap]
agent = create_deep_agent(
    model,
    tools,
    middleware=guards,
    subagents=[{**GENERAL_PURPOSE_SUBAGENT, "middleware": guards}],  # and each one of your own
)
```

`SpendCap` then counts a subagent's calls in the run that started it, so `usd_per_run` covers both.
`HoldTools` goes by what the user wrote, and not by the task that the main agent wrote for the
subagent. The same holds for any tool of yours that starts an agent. If the tool `task` runs a
subagent without the cap, `SpendCap` warns. It cannot warn for a tool with another name that it does not know
to start one.

## Publish your own private repository this way

`src/public_layer` needs one file, `config/public_layer.yaml`: which files are candidates, which
names to replace, which words must never appear, and where the copy goes. The models at the top
of [`export.py`](../src/public_layer/export.py) are the full list of settings. Then:

```bash
python -m public_layer.cli --root /path/to/private/repo export --out /tmp/public --report /tmp/report.json
```

A file with any finding is left out, and so is code that imports it. The finished copy is
scanned again, and one finding there blocks it.
