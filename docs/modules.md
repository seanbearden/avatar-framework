# Every module

Generated from the first sentence of each file. Files named there that you cannot find (`docs/...`, `config/...`) stayed in the private repository.

## avatar_framework

| File | What it is |
|---|---|
| [`avatar_framework/__init__.py`](../src/avatar_framework/__init__.py) | The front door of the framework: a scout to run, and guards for an agent you already have. |
| [`avatar_framework/__main__.py`](../src/avatar_framework/__main__.py) | python -m avatar_framework: the same as the avatar-scout command. |
| [`avatar_framework/chatmodel.py`](../src/avatar_framework/chatmodel.py) | What a cap has to know about a LangChain chat model: its name, and the most it may write. |
| [`avatar_framework/cli.py`](../src/avatar_framework/cli.py) | avatar-scout init \| run \| finds \| rate \| score: the scout from a terminal, or from cron. |
| [`avatar_framework/guards.py`](../src/avatar_framework/guards.py) | Guards for any LangChain or Deep Agents agent: a cap in dollars, two against planted orders, and a quote check. |
| [`avatar_framework/holds.py`](../src/avatar_framework/holds.py) | Holds a tool call that acts on something the user never named. |
| [`avatar_framework/proxy.py`](../src/avatar_framework/proxy.py) | The guards as a local server: any agent that speaks the OpenAI chat API, in any language, by changing its base URL. |
| [`avatar_framework/quality.py`](../src/avatar_framework/quality.py) | How good the scout is, measured on its owner's ratings. |
| [`avatar_framework/scout.py`](../src/avatar_framework/scout.py) | A scout in a few lines: what you care about in, the finds worth your time out. |

## lifeboat

| File | What it is |
|---|---|
| [`lifeboat/__init__.py`](../src/lifeboat/__init__.py) | lifeboat: the watchdog and the safe-mode body of the research scout. |
| [`lifeboat/cli.py`](../src/lifeboat/cli.py) | scout-watchdog: run by its own schedule, from its own image, in its own region. |
| [`lifeboat/core.py`](../src/lifeboat/core.py) | Watchdog decision and safe-mode capture. |
| [`lifeboat/gcp.py`](../src/lifeboat/gcp.py) | The watchdog's few calls to Cloud Run and Cloud Scheduler, over their REST APIs. |
| [`lifeboat/gcs.py`](../src/lifeboat/gcs.py) | Cloud Storage access for the lifeboat. |
| [`lifeboat/ladder.py`](../src/lifeboat/ladder.py) | The recovery ladder: what the watchdog does about a dead scout. |

## public_layer

| File | What it is |
|---|---|
| [`public_layer/__init__.py`](../src/public_layer/__init__.py) | The public layer: a generic copy of the avatar's framework that it can publish itself. |
| [`public_layer/cli.py`](../src/public_layer/cli.py) | public-layer export \| check \| publish \| pypi (docs/public-layer.md). |
| [`public_layer/export.py`](../src/public_layer/export.py) | Build the public copy of the framework into a directory, and say what was left out and why. |
| [`public_layer/gitleaks.py`](../src/public_layer/gitleaks.py) | gitleaks as a second, independent scanner over the public copy (docs/public-layer.md). |
| [`public_layer/history.py`](../src/public_layer/history.py) | Everything the public repository has ever shown, checked by today's rules and private terms. |
| [`public_layer/leakcheck.py`](../src/public_layer/leakcheck.py) | Find anything private in text or in a tree. |
| [`public_layer/publish.py`](../src/public_layer/publish.py) | Push the public copy to its repository, as the avatar's own account. |
| [`public_layer/pypi.py`](../src/public_layer/pypi.py) | The public copy as a package on PyPI: what differs from the copy, and whether it is new. |

## research_scout

| File | What it is |
|---|---|
| [`research_scout/__init__.py`](../src/research_scout/__init__.py) | research_scout: Stage 0 of the owner's avatar. |
| [`research_scout/allowance.py`](../src/research_scout/allowance.py) | What it earns, second piece: dollars for exploration. |
| [`research_scout/arena.py`](../src/research_scout/arena.py) | The scout's own model arena. |
| [`research_scout/attacks.py`](../src/research_scout/attacks.py) | What an attack on an AI agent sounds like, learned from attacks other people recorded. |
| [`research_scout/bills.py`](../src/research_scout/bills.py) | What Google Cloud and Amazon cost, and where the month is heading (docs/bills.md). |
| [`research_scout/blobs.py`](../src/research_scout/blobs.py) | What the avatar needs from a bucket, and the two reads every service makes of one. |
| [`research_scout/boundary.py`](../src/research_scout/boundary.py) | Boundary watch: say so whenever the avatar's limits get wider, whoever widened them. |
| [`research_scout/brief_fit.py`](../src/research_scout/brief_fit.py) | Fits the brief into a prompt without losing its end. |
| [`research_scout/caps.py`](../src/research_scout/caps.py) | Hard spend caps. |
| [`research_scout/card_sign.py`](../src/research_scout/card_sign.py) | Signed A2A Agent Cards (A2A spec section 8.4; docs/ai-security.md). |
| [`research_scout/chart_backtest.py`](../src/research_scout/chart_backtest.py) | Backtest of the chart scout's patterns on past daily prices (docs/chart-backtest.md). |
| [`research_scout/charts.py`](../src/research_scout/charts.py) | The chart scout (docs/charts.md): named chart patterns on daily bars, logged as paper forecasts and scored on calibration. |
| [`research_scout/claude_parse.py`](../src/research_scout/claude_parse.py) | One structured question to Claude over the Anthropic API: a prompt in, a checked object out. |
| [`research_scout/clock.py`](../src/research_scout/clock.py) | The few ways this package writes, reads and cuts time, in one place. |
| [`research_scout/cloud.py`](../src/research_scout/cloud.py) | Cloud persistence for the library: one SQLite file in a Cloud Storage bucket. |
| [`research_scout/cloud_alerts.py`](../src/research_scout/cloud_alerts.py) | Google Cloud's own alerts, told by the avatar instead of by email (docs/cloud-alerts.md). |
| [`research_scout/collector_summary.py`](../src/research_scout/collector_summary.py) | What is waiting in the collector branch, for its draft pull request into main. |
| [`research_scout/data_agent.py`](../src/research_scout/data_agent.py) | Counts what the owner's Mac pulls through the home internet, and says so while it happens (docs/data-use.md). |
| [`research_scout/dates.py`](../src/research_scout/dates.py) | The dates beside a find: when it was found, when its text was last fetched, how old it is. |
| [`research_scout/depth.py`](../src/research_scout/depth.py) | The ladder: from a one-line hook down to the source, one tap a rung, and how far he went. |
| [`research_scout/details.py`](../src/research_scout/details.py) | Extra evidence for vetting, fetched only for the few items that are escalated. |
| [`research_scout/dow.py`](../src/research_scout/dow.py) | Dow theory as one small tool (docs/dow-theory.md): which way the market's main trend points, read from two averages that have to agree. |
| [`research_scout/errtext.py`](../src/research_scout/errtext.py) | Error text that is safe to log, store and show. |
| [`research_scout/evaluate.py`](../src/research_scout/evaluate.py) | Compare two judge versions on the same library items. |
| [`research_scout/expedition_camp.py`](../src/research_scout/expedition_camp.py) | The expedition's camp: the hosted computers where the avatar works while it is away. |
| [`research_scout/experiments.py`](../src/research_scout/experiments.py) | The experiment list: claims a computer could test, kept in one place. |
| [`research_scout/eye_card.py`](../src/research_scout/eye_card.py) | Checks a copy of the camera's SD card (docs/eye-card.md): is every photo the one the camera saved, and is none missing? |
| [`research_scout/failkind.py`](../src/research_scout/failkind.py) | What kind of outage an error is, told from its words. |
| [`research_scout/feedback.py`](../src/research_scout/feedback.py) | Rating from the notification: one tap on the phone becomes a rating in the library. |
| [`research_scout/fence.py`](../src/research_scout/fence.py) | Fencing strangers' text before a model reads it (docs/ai-security.md). |
| [`research_scout/figures.py`](../src/research_scout/figures.py) | A picture on the card: the paper's own key figure, by its address. |
| [`research_scout/flow.py`](../src/research_scout/flow.py) | The flow in numbers, and whether it has stopped. |
| [`research_scout/free_reading.py`](../src/research_scout/free_reading.py) | Reading for free: OpenRouter's free models read what the paid triage places do not reach. |
| [`research_scout/gateway.py`](../src/research_scout/gateway.py) | Paid challengers from other labs, through Arena's gateway. |
| [`research_scout/goal.py`](../src/research_scout/goal.py) | One goal a week, set from its weakest number. |
| [`research_scout/held.py`](../src/research_scout/held.py) | The held pile: what the vetter called promising but thin, followed until it is settled. |
| [`research_scout/httpd.py`](../src/research_scout/httpd.py) | What every web service here owes a stranger's request: an answer, whatever it holds. |
| [`research_scout/interests.py`](../src/research_scout/interests.py) | the owner's interest model: a YAML file he writes and edits in plain words. |
| [`research_scout/jobwatch.py`](../src/research_scout/jobwatch.py) | GitHub refusing to start jobs: tell the owner once, and start his builds again when it is over. |
| [`research_scout/judges/__init__.py`](../src/research_scout/judges/__init__.py) | Importing this package registers the built-in judges. |
| [`research_scout/judges/base.py`](../src/research_scout/judges/base.py) | Judge plug-ins. |
| [`research_scout/judges/house_rules.py`](../src/research_scout/judges/house_rules.py) | The parts of the judges' fixed rules that say something about the owner himself. |
| [`research_scout/judges/keyword.py`](../src/research_scout/judges/keyword.py) | Keyword judge: the free baseline every later judge has to beat. |
| [`research_scout/judges/triage.py`](../src/research_scout/judges/triage.py) | Triage judge: a cheap model reads the title and abstract against the owner's stated problems. |
| [`research_scout/judges/turns.py`](../src/research_scout/judges/turns.py) | Run one paid judge over items, one after the other or a few at once, until it is done or has to stop. |
| [`research_scout/judges/vet.py`](../src/research_scout/judges/vet.py) | Vetting judge: a stronger model takes a second, sceptical look at what triage escalated. |
| [`research_scout/ledger.py`](../src/research_scout/ledger.py) | Cost ledger with hard stops checked *before* each paid call. |
| [`research_scout/library.py`](../src/research_scout/library.py) | The library: everything the scout has seen and every judgement made about it. |
| [`research_scout/line_quality.py`](../src/research_scout/line_quality.py) | Records how steady the home connection is, once a second (docs/line-quality.md). |
| [`research_scout/migrations/__init__.py`](../src/research_scout/migrations/__init__.py) | Schema migrations for the library, one SQL file each. |
| [`research_scout/mirror.py`](../src/research_scout/mirror.py) | A read-only copy of the library in BigQuery, refreshed after every scheduled run. |
| [`research_scout/modelconfig.py`](../src/research_scout/modelconfig.py) | Model configuration (config/models.yaml) and the chat-model factory. |
| [`research_scout/models.py`](../src/research_scout/models.py) | Shared data types for the scout. |
| [`research_scout/moltbook_benchmark.py`](../src/research_scout/moltbook_benchmark.py) | Freeze a puzzle benchmark's answer key, then check its readings offline. |
| [`research_scout/outside.py`](../src/research_scout/outside.py) | The watcher outside Google: decides when the avatar moves to AWS, and when it comes back. |
| [`research_scout/pace.py`](../src/research_scout/pace.py) | A lane that has had nothing for the owner in two weeks slows down to once a week. |
| [`research_scout/papers.py`](../src/research_scout/papers.py) | Full text of an arXiv paper, cut down to the parts a sceptical reader needs. |
| [`research_scout/peer_checks.py`](../src/research_scout/peer_checks.py) | Interpret the same vetter verdicts for peer links and independent controls. |
| [`research_scout/peer_controls.py`](../src/research_scout/peer_controls.py) | A fixed, independent sample for the peer vetter (docs/peers.md). |
| [`research_scout/peers_a2a.py`](../src/research_scout/peers_a2a.py) | A2A v1.0 messages and cards through the official SDK's types (a2a-sdk, Linux Foundation, Apache-2.0). |
| [`research_scout/pipeline.py`](../src/research_scout/pipeline.py) | The scout run as a LangGraph graph. |
| [`research_scout/promote.py`](../src/research_scout/promote.py) | Champion against challenger: a new triage model is promoted only on the owner's ratings. |
| [`research_scout/purse.py`](../src/research_scout/purse.py) | One ledger for what the chat, the phone and the video calls spend in a day. |
| [`research_scout/quotas.py`](../src/research_scout/quotas.py) | Per-source quotas: one noisy outsider must not starve a lane (docs/abuse.md). |
| [`research_scout/quotes.py`](../src/research_scout/quotes.py) | Is a quoted passage really in the text? |
| [`research_scout/ratings.py`](../src/research_scout/ratings.py) | Rating in Telegram: one tap under an item becomes a rating in the library. |
| [`research_scout/read_more.py`](../src/research_scout/read_more.py) | Reading more: for a number of days, triage also reads what came in past its usual places. |
| [`research_scout/records.py`](../src/research_scout/records.py) | Encrypted copies outside Google of the records that are not in the library. |
| [`research_scout/release.py`](../src/research_scout/release.py) | Which version of the avatar this is (docs/deploy.md, "Version numbers"). |
| [`research_scout/replicas.py`](../src/research_scout/replicas.py) | Encrypted copies of the library outside Google: the private half of the memory layer. |
| [`research_scout/retries.py`](../src/research_scout/retries.py) | What a retry is told, for the two loops that write code (skillsmith.py, workshop_agent.py). |
| [`research_scout/review_agent.py`](../src/research_scout/review_agent.py) | The reading half of the avatar's pull request reviews (docs/reviews.md). |
| [`research_scout/safeurl.py`](../src/research_scout/safeurl.py) | Opening a URL a stranger chose, safely: https on port 443, and only if every address its host resolves to is public. |
| [`research_scout/scamlists.py`](../src/research_scout/scamlists.py) | Is this name or web address on a regulator's warning list? |
| [`research_scout/scoreboard.py`](../src/research_scout/scoreboard.py) | The scoreboard: what each lane did with the slots of the owner's attention it took. |
| [`research_scout/settings.py`](../src/research_scout/settings.py) | Read a config file, with the deploy's switches layered on top. |
| [`research_scout/shares.py`](../src/research_scout/shares.py) | What a lane earns: its place in the feed's line follows its record. |
| [`research_scout/skills/__init__.py`](../src/research_scout/skills/__init__.py) | The avatar's own skills: small plug-ins it drafted for itself and the owner merged (docs/skills.md). |
| [`research_scout/skills/base.py`](../src/research_scout/skills/base.py) | What a skill is, and the only things it can reach. |
| [`research_scout/skills/spend_by_purpose.py`](../src/research_scout/skills/spend_by_purpose.py) | Where the money went this week, by purpose and model. |
| [`research_scout/skills_guard.py`](../src/research_scout/skills_guard.py) | What a skill the avatar wrote for itself may contain, checked before anything runs. |
| [`research_scout/skills_live.py`](../src/research_scout/skills_live.py) | Merged skills go live without a deploy, and the safest ones merge themselves (docs/skills.md). |
| [`research_scout/skills_room.py`](../src/research_scout/skills_room.py) | The room a skill runs in: a process of its own that has nothing (docs/skills.md, "The room"). |
| [`research_scout/skills_runtime.py`](../src/research_scout/skills_runtime.py) | Run the avatar's merged skills for the scout job (docs/skills.md). |
| [`research_scout/sources/__init__.py`](../src/research_scout/sources/__init__.py) | Importing this package registers the built-in sources. |
| [`research_scout/sources/arxiv.py`](../src/research_scout/sources/arxiv.py) | arXiv source via the public Atom API (export.arxiv.org). |
| [`research_scout/sources/base.py`](../src/research_scout/sources/base.py) | Source plug-ins. |
| [`research_scout/sources/federalregister.py`](../src/research_scout/sources/federalregister.py) | Federal Register source: new US federal rules and proposed rules, by agency and search term. |
| [`research_scout/sources/feeds.py`](../src/research_scout/sources/feeds.py) | Feed source: RSS 2.0 and Atom feeds named in the interest model. |
| [`research_scout/sources/github.py`](../src/research_scout/sources/github.py) | GitHub source: public repositories matching the interest model's queries, found three ways. |
| [`research_scout/sources/hackernews.py`](../src/research_scout/sources/hackernews.py) | Hacker News source: where new tools are shown before they are mainstream. |
| [`research_scout/sources/huggingface.py`](../src/research_scout/sources/huggingface.py) | Hugging Face source: what its community picked out, made or wrote, read from its public Hub API. |
| [`research_scout/sources/releases.py`](../src/research_scout/sources/releases.py) | Releases source: new versions of a short list of GitHub projects, with the project's own notes. |
| [`research_scout/sources/scouting.py`](../src/research_scout/sources/scouting.py) | Scouting source: what the scouting rounds of an expedition found, a few each night. |
| [`research_scout/station_speed.py`](../src/research_scout/station_speed.py) | The AI workstation's speed test (docs/workstation.md): real tokens per second, small models to large. |
| [`research_scout/stopbutton.py`](../src/research_scout/stopbutton.py) | The stop button on the owner's desk, and /stop on Telegram: the whole avatar stops (docs/stopbutton.md). |
| [`research_scout/tailwag.py`](../src/research_scout/tailwag.py) | The tail-wag: the avatar's own forecast that the owner will rate a card useful. |
| [`research_scout/taste.py`](../src/research_scout/taste.py) | What his useful ratings have in common: a second forecaster, tried beside the first. |
| [`research_scout/telegram_style.py`](../src/research_scout/telegram_style.py) | Presentation for the Telegram Bot API, shared by chat and background jobs. |
| [`research_scout/track_record.py`](../src/research_scout/track_record.py) | Who is behind an item: a looked-up record of the source, for the vetter. |
| [`research_scout/trading_days.py`](../src/research_scout/trading_days.py) | The days the New York Stock Exchange trades, worked out from its holiday rules. |
| [`research_scout/workshop.py`](../src/research_scout/workshop.py) | The avatar's workshop: small, disclosed pull requests to open-source projects in the owner's fields. |
| [`research_scout/workshop_agent.py`](../src/research_scout/workshop_agent.py) | The fix loop: read an issue, change a few lines, prove it in the sandbox, review it, or give up. |
| [`research_scout/workshop_github.py`](../src/research_scout/workshop_github.py) | GitHub calls the workshop makes, as the avatar's own account, and the checks on its token. |
| [`research_scout/workshop_policy.py`](../src/research_scout/workshop_policy.py) | Does this project accept a pull request from the avatar? |
| [`research_scout/workshop_sandbox.py`](../src/research_scout/workshop_sandbox.py) | Where other people's code runs: never in the process that holds the avatar's keys. |
| [`research_scout/workshop_talk.py`](../src/research_scout/workshop_talk.py) | The workshop's side of a conversation with maintainers: asking first, and one revision. |
