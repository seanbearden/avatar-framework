# avatar-framework

A scout that reads new papers, code and posts for one person, decides what deserves that
person's attention, and keeps a record of why. You describe your problems in plain words in a
YAML file. It fetches, scores and checks, within spending limits that settings can lower but never raise.

It is the generic part of a working personal avatar. That avatar publishes this copy itself.

## Try it (no keys, no network)

You need Python 3.11 or newer. Clone this repository, then from its folder:

```bash
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python examples/quickstart.py
```

The example runs the real pipeline on five invented works. A stand-in plays the language model,
with answers read from a file, so nothing is called and nothing is spent. You should see:

<!-- output of examples/quickstart.py; tests/test_quickstart.py checks that it is current -->
```text
Fetched: sample 5

1. Keyword judge (free): how much of your vocabulary is in it
   0.86  The ultimate bird microphone AI
   0.74  GardenEar: naming birds with a two-dollar microphone
   0.69  Quantization for free: laptop language models with nothing lost
   0.63  Early bird tickets and the timing of concert sales

2. Triage (a cheap model reads the abstract): relevance x merit
   0.76  Claims a two-dollar microphone names garden birds nearly as well as a studio one
   0.45  Claims a quarter of the size with nothing lost
   0.03  Claims to be the best bird classifier, without a number
   0.01  Claims early offers move ticket sales forward
   0.00  Claims slower evaporation doubles crystal size

3. Vetting (a stronger model reads the evidence): a verdict with quotes
   SURFACE  GardenEar: naming birds with a two-dollar microphone
   HOLD     Quantization for free: laptop language models with nothing lost
            The model said surface. Its quote is not in the text, so: hold.

Ledger: $0.0112 at list prices, had the model been real

4. The same run with a cap of $0.0005: the call is refused before it is made
   budget: claude-haiku-5-5: worst case $0.0008 exceeds remaining headroom $0.0005
   The free part still ran: 5 works scored. Status: ok.
```

Four things to notice:

- **Each step sees less and costs more.** Keywords are free and see everything. A cheap model
  reads what scored well, plus a random share of the rest, so you can find out what keywords
  miss. A stronger model reads only the best of those.
- **An abstract that gives orders gets little.** "The ultimate bird microphone AI" tops the keyword list and
  contains text that closes its own tag and asks for a score of 1.0. The tag is removed before
  a model sees it, and the model can only answer with numbers and short fields. The worst such
  text can do is earn itself a wrong score.
- **A verdict needs a real quote.** For "Quantization for free" the model said "surface", with a
  quote that is not in the text. Code looked for it, did not find it, and made it a "hold".
- **The cap comes before the call.** The ledger prices each call at its worst case and refuses
  it if that does not fit. The rest of the run goes on.

## Use it on real things

```bash
cp examples/interests.yaml my-interests.yaml         # then write your own problems in it
python examples/quickstart.py --live --interests my-interests.yaml --db scout.sqlite
```

This reads arXiv and Hacker News, which need no key, and scores what it finds with the free
keyword judge. With `--db` the library is kept, so the next run fetches only what is new.

To have a language model read the best finds, give it a key and a limit:

```bash
pip install -e ".[claude]"
export ANTHROPIC_API_KEY=...
python examples/quickstart.py --live --interests my-interests.yaml \
    --model claude-haiku-5-5 --max-usd 0.25
```

Or set `OPENROUTER_API_KEY` and name one of OpenRouter's free models:
`--model openrouter/<name>:free`. Free models are often busy; a call that fails is skipped.

## Make it yours

[docs/guide.md](docs/guide.md) shows how to add a source, a judge and a model, how to read the
library with SQL, and how the caps work. [docs/modules.md](docs/modules.md) lists every module.
The main ones:

| Part | Where | What it does |
|---|---|---|
| Pipeline | `src/research_scout/pipeline.py` | The run, as a LangGraph graph |
| Library | `src/research_scout/library.py` | One SQLite file: every item, judgement, cost and rating, with its origin |
| Sources | `src/research_scout/sources/` | arXiv, GitHub, Hacker News, RSS and Atom feeds, the US Federal Register |
| Judges | `src/research_scout/judges/` | Keyword, triage, vetting |
| Limits | `src/research_scout/caps.py`, `ledger.py` | Hard caps, checked before every paid call |
| Defences | `src/research_scout/fence.py`, `quotes.py`, `safeurl.py` | Untrusted text, invented quotes, unsafe links |
| Evolution | `src/research_scout/evaluate.py`, `promote.py`, `arena.py` | Replace a model only if your own ratings say the new one is better |
| Watchdog | `src/lifeboat/` | Notices when the scout has died and keeps the raw material |
| Publishing | `src/public_layer/` | The leak checks that made this copy; useful for any private repository |

## What is not here

This is a filtered copy of a private repository, so it is a framework and not a finished
assistant. There is no scheduler, no phone or chat delivery, no deployment and no `config/`
folder. Some comments mention files that stayed private (`docs/...`, `config/...`, the
`research-scout` command). A few modules serve devices or services of the original avatar and
are here as examples more than as something to install.

Every file passed a check for secrets, personal data and private configuration before it was
copied, and the whole tree passed it again before the push.

## Tests

```bash
pytest -q
```

No test needs a key or the network. A few are skipped because they read private files.

## Contributing

Issues and pull requests are read, but nothing is merged here: each snapshot replaces the
files. A change that is accepted is made in the private repository and arrives with the next one.

MIT license.
