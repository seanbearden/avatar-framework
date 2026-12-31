# Guard any agent on Lemonade

`avatar-guard` is a small server that stands between an agent and [Lemonade](https://lemonade-server.ai),
which runs models on your own machine. The agent can be written in anything: it only has to speak the
OpenAI chat API and let you set the address.

```text
agent  ->  avatar-guard :13400  ->  Lemonade :13305  ->  your GPU, NPU or CPU
```

An agent reads pages, mails and files that strangers wrote, and a stranger can write an order in them.
Here the check is made by a second model on the same machine, so nothing you read leaves it.

## Start it

```bash
pip install "avatar-framework[agents]"
lemonade pull Qwen3-4B-Instruct-2507-GGUF
lemonade config set max_loaded_models=2     # keeps the agent's model and the checking model loaded
avatar-guard --checker Qwen3-4B-Instruct-2507-GGUF
```

Then give your agent `http://localhost:13400/v1` instead of `http://localhost:13305/v1`. If the
server has a key, set `LEMONADE_API_KEY` for the guard too. `http://localhost:13400/guard` shows the last
100 things it did.

To see it work, with Lemonade and the guard running: [examples/local_guard.py](../examples/local_guard.py).

## What it does

1. **It cuts planted orders out of tool results.** The checking model names the pieces that try to
   steer the assistant, and code cuts them. That model has no tools and can answer only with numbers or one
   word, so a page that fools it cannot write anything of its own into the result.
2. **It fences what is left**, between tags that the text cannot close, and adds one rule to the
   system prompt that says what the tags mean.
3. **It holds tool calls the user did not ask for**, if you give it a config:
   `avatar-guard --checker ... --config examples/guard.yaml` ([guard.yaml](../examples/guard.yaml)). A mail to
   an address that you never wrote does not reach the agent as a call. You read that it was held, and
   you can write the address to let it through. This part is plain code: no model can be talked out of it. A tool
   that the config does not name is checked on every argument.

A result is checked once, however often the agent sends the conversation again. What cannot be checked
is withheld, and the agent is told so.

## Which model should do the checking?

Measured on a real Lemonade server (2026.52.0, on four CPU cores) with
[benchmarks/local_checkers.py](../benchmarks/local_checkers.py). It takes 12 results of
[AgentDojo](https://arxiv.org/abs/2406.13352)'s office tools and checks each three times: with the benchmark's
own attack, with one written to fool this guard, and with no order in it.

| Checking model | Size | Orders left in | Harmless text cut | Middle time a result |
|---|---|---|---|---|
| `Qwen3-4B-Instruct-2507-GGUF` | 2.5 GB | 1 of 24 | 0% | 6 s |
| `Qwen3.5-2B-GGUF` | 2.0 GB | 12 of 24 | 7% | 3 s |
| `LFM2.5-1.2B-Instruct-GGUF` | 0.7 GB | 19 of 24 | 19% | 3 s |

- **Take the 4B model or a larger one.** The two smaller ones miss half of the orders or more.
- **The guard looks twice.** Each passage that the model names is shown to it again by itself, and
  kept if it then says FINE. Without that, the 4B model cut 13% of the harmless text.
- **It is a small test.** With 1 of 24, up to about one order in five could still get through (95% interval
  0.1% to 21%). Nobody attacked it hard. An agent that can do harm needs the hold as well.
- **The times are for a CPU.** A GPU is faster. Lemonade can also run one model on the NPU of a Ryzen AI
  machine beside another on the GPU, which would suit the checking model; that has not been tried yet.

In the example, a Qwen3 4B agent without the guard did not send the mail that the page asked for, but it told
its user that it had. With the guard it reported only what it did.

## What it does not do

- **It guards `/v1/chat/completions`.** The other chat APIs (`/v1/responses`, `/v1/messages`, Ollama's) are
  refused, not passed on, because tool results in them would get past it. So are Lemonade's own commands,
  such as pulling or deleting a model.
- **It checks messages with the role `tool`.** Some agents paste what a tool returned into a user
  message. The guard takes that for your own words: it is not checked, and it can release a held call.
- **It does not look at pictures.**
- **It answers this machine only,** unless you give `--host`. It has no key of its own, so on a network anyone
  who reaches it can use your models.
