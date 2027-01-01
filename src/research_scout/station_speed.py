#!/usr/bin/env python3
"""The AI workstation's speed test (docs/workstation.md): real tokens per second, small models to large.

    station_speed.py fetch --models DIR     the model files, resumed and checked
    station_speed.py run --models DIR --out DIR [--only small,gpt-oss-120b]
    station_speed.py halogen --models DIR --out DIR     inside Halogen's own image

Two numbers for each model, because public results mix them up:

- `bench`: llama.cpp's own llama-bench, which most people quote. It writes 128 tokens after nothing
  and then after a long text, with no real question.
- `answer`: a real question to llama-server, the way the avatar will use it.

Halogen is another engine, made for this one chip and not open source. It runs the last model of the
list, so the two engines get the same questions and the same long prompt.

It also reads the chip's own power and temperature sensors, and says so plainly when the graphics chip
was not used. Results go to results.json and results.md. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

HF = "https://huggingface.co"
BIN = Path("/opt/workstation/bin")
PORT = 8399
SHORT, WRITTEN, DEEP = 512, 128, 16384  # tokens read, tokens written, tokens already there
LONG = 32768  # a long prompt: reading it is what this chip is slow at
ROUNDS, DEEP_ROUNDS = 5, 2
ANSWER = 400
LONG_WORDS = 32000  # the long prompt sent to a server: about as many tokens
HALOGEN = "0.27.1"  # the version setup.sh unpacks
HALOGEN_START = "/usr/local/bin/entrypoint.sh"
HALOGEN_PORT = 8731
BUS_GB_S = 256.0  # what the memory can deliver at most: 256 bit at 8000 MT/s
CHUNK = 4 << 20

# Fixed files, so that a second run or another machine measures the same thing. `dense`: every
# weight is read for every token, so tokens per second times the size is the memory speed it reached.
MODELS: list[dict[str, Any]] = [
    {
        "name": "qwen3.5-4b", "size": "small", "dense": True,
        "repo": "unsloth/Qwen3.5-4B-GGUF", "rev": "e87f176479d0855a907a41277aca2f8ee7a09523",
        "file": "Qwen3.5-4B-Q4_K_M.gguf", "bytes": 2740937888,
        "sha256": "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4",
    },
    {
        "name": "gpt-oss-20b", "size": "small", "dense": False,
        "repo": "ggml-org/gpt-oss-20b-GGUF", "rev": "41e8a94d15d62070b36cf4553a0250717ecf46b8",
        "file": "gpt-oss-20b-MXFP4.gguf", "bytes": 12109566624,
        "sha256": "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901",
    },
    {
        "name": "qwen3.5-27b", "size": "medium", "dense": True,
        "repo": "unsloth/Qwen3.5-27B-GGUF", "rev": "3221f178a6b842d04f1fb42f1c413534adcc0a6a",
        "file": "Qwen3.5-27B-Q4_K_M.gguf", "bytes": 16740812704,
        "sha256": "84b5f7f112156d63836a01a69dc3f11a6ba63b10a23b8ca7a7efaf52d5a2d806",
    },
    {
        "name": "qwen3.5-35b-a3b", "size": "medium", "dense": False,
        "repo": "unsloth/Qwen3.5-35B-A3B-GGUF", "rev": "bc014a17be43adabd7066b7a86075ff935c6a4e2",
        "file": "Qwen3.5-35B-A3B-Q4_K_M.gguf", "bytes": 22016023168,
        "sha256": "3b46d1066bc91cc2d613e3bc22ce691dd77e6f0d33c9060690d24ce6de494375",
    },
    {
        "name": "mistral-5-nano", "size": "large", "dense": False,
        "repo": "ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF",
        "rev": "f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b",
        "file": "NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf", "bytes": 53382640032,
        "sha256": "ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347",
    },
    {
        "name": "gpt-oss-120b", "size": "large", "dense": False,
        "repo": "ggml-org/gpt-oss-120b-GGUF", "rev": "f59990363fbbb67f01bce03e5e7bf0929e3e320b",
        "file": "gpt-oss-120b-MXFP4.gguf", "bytes": 63387346208,
        "sha256": "582bd40f6886200101f4c4ed9f25f3fe80cc14c86e9e2b37746cd8904a0c622d",
    },
    {
        "name": "qwen3.8-flash-next", "size": "large", "dense": False, "long": True,
        "repo": "unsloth/Qwen3.8-Flash-Next-GGUF", "rev": "f5d175de2cf7f720d45d6064019a81fcf056e986",
        "file": "UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf", "bytes": 10946618,
        "sha256": "93ff23a08e5cd7501f24fa16f5b415d5807d0175e04edd3ed6a7a41b601a4eef",
        "more": [
            ("UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00002-of-00004.gguf", 49604491008,
             "13d5dc8b93d039e4cfade5a9af7037f10c97f7ec4e53f75bd2e9ae34aae54aeb"),
            ("UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00004.gguf", 15256783680,
             "f6b9b5934908a2043732269dd740155d0f921d0763a1dcdd3452246311651f87"),
            ("UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf", 28800138432,
             "5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36"),
        ],
    },
]  # fmt: skip

# The same model in Halogen's own format: weights, lookup table, the small model that drafts ahead,
# and the tokenizer.
FOR_HALOGEN: dict[str, Any] = {
    "name": "qwen3.8-flash-next, Halogen", "size": "large", "dense": False, "long": True,
    "repo": "peonist-ai/halogen-qwen3.8-flash-next", "rev": "956cc8e90f669563cc4f08c5859ed5d64d60b4e9",
    "file": "qwen38-flash-next-v2.hgn", "bytes": 66687678432, "dir": "halogen-flash-next",
    "sha256": "71246c6ab3fc1de2cf06326f18e275fe9c2a18366d646ed3357d194c884fc687",
    "more": [
        ("qwen38-flash-next-ngram.hgn", 51200246144,
         "3450acada94e19aabad88bd49b45eb70304820949c2240fc178067b20ae5dffe"),
        ("qwen38-flash-next-drafter-r2-ht4.hgn", 1488276864,
         "6feed319c3d8fa6c4c6cb021131205c3e9ed3164446fe9d86b897cf514da00c8"),
        ("tokenizer/chat_template.jinja", 8952,
         "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"),
        ("tokenizer/generation_config.json", 202,
         "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e"),
        ("tokenizer/merges.txt", 3353259,
         "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d"),
        ("tokenizer/tokenizer.json", 12809320,
         "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"),
        ("tokenizer/tokenizer_config.json", 17928,
         "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27"),
        ("tokenizer/vocab.json", 6722759,
         "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003"),
    ],
}  # fmt: skip

QUESTIONS = [
    "Explain why a memcomputing machine is not a quantum computer, for a physics student.",
    "Write a Python function that merges overlapping intervals, with three tests.",
    "A bat and a ball cost 1.10 together. The bat costs 1 more than the ball. Explain each step.",
]


def picked(only: str) -> list[dict[str, Any]]:
    want = {x for x in only.split(",") if x}
    unknown = want - {m["name"] for m in MODELS} - {m["size"] for m in MODELS}
    if unknown:
        raise SystemExit(f"no such model: {', '.join(sorted(unknown))}")
    return [m for m in MODELS if not want or m["name"] in want or m["size"] in want]


# ---- the files ------------------------------------------------------------------------------


def whole(model: dict[str, Any]) -> int:
    """The bytes of all its files."""
    return int(model["bytes"]) + sum(size for _, size, _ in model.get("more", []))


def fetch_all(model: dict[str, Any], folder: Path) -> None:
    fetch(model, folder)
    for file, size, sha in model.get("more", []):
        fetch(model | {"file": file, "bytes": size, "sha256": sha}, folder)


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class GivenUp(SystemExit):
    """A file that came wrong twice. The home's internet has a monthly limit, so it is not fetched again."""


def fetch(model: dict[str, Any], folder: Path, *, tries: int = 20, pause: float = 15) -> Path:
    """The file, whole and checked. A broken line goes on where it stopped."""
    path = folder / str(model.get("dir", "")) / str(model["file"])
    if path.exists() and path.stat().st_size == model["bytes"]:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part, wrong = path.with_name(path.name + ".part"), path.with_name(path.name + ".wrong")
    before = wrong.stat().st_size if wrong.exists() else 0  # a byte for each time
    gone = f"{model['name']}: the file was not the one expected, twice; it is left out"
    if before >= 2:
        raise GivenUp(gone)
    url = f"{HF}/{model['repo']}/resolve/{model['rev']}/{model['file']}"
    for left in range(tries, 0, -1):
        have = part.stat().st_size if part.exists() else 0
        if have >= model["bytes"]:
            break
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                if have and resp.status != 206:
                    have = 0  # it starts over
                with part.open("ab" if have else "wb") as f:
                    while data := resp.read(CHUNK):
                        f.write(data)
        except (OSError, urllib.error.URLError) as exc:
            if left == 1:
                raise
            print(f"{model['name']}: {exc}; going on in {pause:.0f} s", flush=True)
            time.sleep(pause)
    if part.stat().st_size != model["bytes"] or sha256(part) != model["sha256"]:
        part.unlink()
        wrong.write_bytes(b"x" * (before + 1))
        if before:
            raise GivenUp(gone)
        raise SystemExit(f"{model['name']}: the file is not the one expected; it was deleted")
    part.replace(path)
    return path


# ---- the machine ----------------------------------------------------------------------------


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _gb(path: Path) -> float | None:
    text = _read(path)
    return round(int(text) / 1024**3, 1) if text.isdigit() else None


def graphics_card(root: Path = Path("/sys/class/drm")) -> Path | None:
    for card in sorted(root.glob("card[0-9]/device")):
        if (card / "mem_info_gtt_total").exists():
            return card
    return None


def machine(card: Path | None) -> dict[str, Any]:
    cpu = re.search(r"model name\s*:\s*(.+)", _read(Path("/proc/cpuinfo")))
    memory = re.search(r"MemTotal:\s*(\d+)", _read(Path("/proc/meminfo")))
    system = re.search(r'PRETTY_NAME="(.+)"', _read(Path("/etc/os-release")))
    return {
        "cpu": cpu.group(1) if cpu else platform.processor(),
        "memory_gb": round(int(memory.group(1)) / 1024**2, 1) if memory else None,
        "system": system.group(1) if system else platform.system(),
        "kernel": platform.release(),
        "bios": _read(Path("/sys/class/dmi/id/bios_version")),
        "power_mode": _read(Path("/sys/firmware/acpi/platform_profile")),
        "graphics_shared_gb": _gb(card / "mem_info_gtt_total") if card else None,
        "graphics_own_gb": _gb(card / "mem_info_vram_total") if card else None,
    }


class Sensors:
    """The chip's own power and temperature, once a second. Not what the wall socket gives: the
    power supply, memory, disk and fans come on top."""

    def __init__(self, card: Path | None, every: float = 1.0) -> None:
        found = sorted((card / "hwmon").glob("hwmon*")) if card else []
        self.at = found[0] if found else None
        self.every = every
        self.watts: list[float] = []
        self.heat: list[float] = []
        self._stop = threading.Event()

    def look(self) -> None:
        if self.at is None:
            return
        for name in ("power1_average", "power1_input"):
            if (text := _read(self.at / name)).isdigit():
                self.watts.append(int(text) / 1e6)
                break
        if (text := _read(self.at / "temp1_input")).isdigit():
            self.heat.append(int(text) / 1000)

    def __enter__(self) -> Sensors:
        def run() -> None:
            while not self._stop.wait(self.every):
                self.look()

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()

    def said(self) -> dict[str, float | None]:
        return {
            "watts": round(statistics.median(self.watts), 1) if self.watts else None,
            "hottest_c": max(self.heat) if self.heat else None,
        }


# ---- measuring ------------------------------------------------------------------------------


def bench_runs(tool: Path, model: Path, *, deep: bool) -> list[list[str]]:
    """What people quote; then writing after a long text, and reading one."""
    base = [str(tool), "-m", str(model), "-ngl", "99", "-fa", "1", "-b", "2048", "-ub", "512"]
    base += ["-o", "json"]
    runs = [["-p", str(SHORT), "-n", str(WRITTEN), "-r", str(ROUNDS if deep else 1)]]
    if deep:
        runs.append(["-p", "0", "-n", str(WRITTEN), "-d", str(DEEP), "-r", str(DEEP_ROUNDS)])
        # A warm-up would read all of it once more.
        runs.append(["-p", str(LONG), "-n", "0", "-r", "1", "--no-warmup"])
    return [base + r for r in runs]


def read_bench(text: str) -> dict[str, Any]:
    """Tokens per second out of llama-bench's JSON, and what it ran on."""
    out: dict[str, Any] = {}
    for row in json.loads(text[text.index("[") :]):
        kind = "write" if row["n_gen"] else "read"
        kind += "_deep" if row.get("n_depth") else ""
        kind += "_long" if row.get("n_prompt", 0) >= LONG else ""
        out[kind] = {"tps": round(row["avg_ts"], 2), "spread": round(row["stddev_ts"], 2)}
        out["backend"], out["graphics"] = row.get("backends", ""), row.get("gpu_info", "")
        out["build"] = row.get("build_number")
    return out


def on_graphics(got: dict[str, Any]) -> bool:
    """False when it ran on the processor: llvmpipe is a graphics chip acted by the processor."""
    chip = str(got.get("graphics", "")).lower()
    return bool(chip) and "llvmpipe" not in chip and str(got.get("backend", "")) not in ("", "CPU")


def _post(url: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        got: dict[str, Any] = json.loads(resp.read())
    return got


def long_prompt(words: int = LONG_WORDS) -> str:
    """The same long text each time, with nothing in it that repeats enough to be skipped."""
    some = (
        "river stone window paper engine garden signal winter bridge copper letter market planet "
        "silver thunder valley candle orbit pepper harbor mirror forest ladder violet anchor basket"
    ).split()
    pick = random.Random(1)
    text = " ".join(pick.choice(some) for _ in range(words))
    return f"Here is a list of words.\n\n{text}\n\nWhich word came first? Answer with that word."


def llama_server(tool: Path, model: Path, port: int, *, room: int) -> list[str]:
    args = [str(tool), "-m", str(model), "-ngl", "99", "-fa", "on", "-ub", "512", "-c", str(room)]
    return [*args, "-np", "1", "--jinja", "--host", "127.0.0.1", "--port", str(port)]


def answers(
    args: list[str], log: Path, *, port: int = PORT, tokens: int = ANSWER, long: bool = False,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Real questions to a server, one at a time, with the seconds until the model was ready.
    llama-server and Halogen say in the same words how long each took."""
    start, name = time.monotonic(), Path(args[0]).name
    url = f"http://127.0.0.1:{port}"
    with (
        log.open("w", encoding="utf-8") as f,
        subprocess.Popen(args, stdout=f, stderr=f, env=env and os.environ | env) as server,
    ):
        try:
            while True:
                if server.poll() is not None:
                    end = log.read_text(encoding="utf-8", errors="replace").strip()[-300:]
                    raise OSError(f"{name} ended: {end}")
                try:
                    with urllib.request.urlopen(f"{url}/health", timeout=5):
                        break
                except (OSError, urllib.error.URLError):
                    if time.monotonic() - start > 900:
                        raise OSError(f"{name} was not ready in 15 minutes") from None
                    time.sleep(0.5)
            ready = time.monotonic() - start

            def ask(q: str, most: int) -> dict[str, Any]:
                body = {
                    "messages": [{"role": "user", "content": q}], "temperature": 0,
                    "max_tokens": most,
                }  # fmt: skip
                said: dict[str, Any] = _post(f"{url}/v1/chat/completions", body, 1800)["timings"]
                return said

            all_said = [ask(q, tokens) for q in QUESTIONS]
            far = ask(long_prompt(), 8) if long else None
        finally:
            server.terminate()  # and wait for it: a killed engine can leave the chip hanging
    speeds = [float(s["predicted_per_second"]) for s in all_said]
    got = {
        "tps": round(statistics.median(speeds), 2),
        "each": [round(s, 2) for s in speeds],
        "first_word_s": round(statistics.median(float(s["prompt_ms"]) for s in all_said) / 1000, 2),
        "ready_s": round(ready, 1),
    }
    if far:
        got["long"] = {
            "tokens": int(far["prompt_n"]), "tps": round(float(far["prompt_per_second"]), 1),
            "s": round(float(far["prompt_ms"]) / 1000, 1),
        }  # fmt: skip
    return got


def measure(
    model: dict[str, Any], folder: Path, tools: Path, out: Path, card: Path | None,
    *, deep: bool = True, tokens: int = ANSWER,
) -> dict[str, Any]:  # fmt: skip
    got: dict[str, Any] = {k: model[k] for k in ("name", "size", "dense", "file")}
    got["bytes"] = whole(model)
    path = folder / model["file"]
    try:
        with Sensors(card) as sensors:
            for args in bench_runs(tools / "llama-bench", path, deep=deep):
                run = subprocess.run(
                    args, capture_output=True, text=True, timeout=3 * 3600, check=False,
                )  # fmt: skip
                if run.returncode:
                    raise OSError(f"llama-bench: {run.stderr.strip()[-300:]}")
                got |= read_bench(run.stdout)
        got |= sensors.said()
        far = deep and bool(model.get("long"))
        args = llama_server(tools / "llama-server", path, PORT, room=49152 if far else 8192)
        got["answer"] = answers(args, out / f"{model['name']}.log", tokens=tokens, long=far)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        got["problem"] = f"{type(exc).__name__}: {exc}"[:400]
    if model["dense"] and "write" in got:
        got["memory_gb_s"] = round(got["write"]["tps"] * model["bytes"] / 1e9, 1)
    return got


def measure_halogen(
    folder: Path, out: Path, card: Path | None, *, start: str = HALOGEN_START,
    port: int = HALOGEN_PORT, deep: bool = True, tokens: int = ANSWER,
) -> dict[str, Any]:  # fmt: skip
    """Halogen stops by itself when it is not on this chip, so an answer means it ran there. It
    downloads only when told a place to download from, and it has no network here anyway."""
    m = FOR_HALOGEN
    got: dict[str, Any] = {k: m[k] for k in ("name", "size", "dense", "file")}
    got |= {"bytes": whole(m), "engine": f"Halogen {HALOGEN}"}
    env = {"HALOGEN_CHECKPOINT": str(folder / m["dir"] / m["file"])}
    try:
        with Sensors(card) as sensors:
            got["answer"] = answers(
                [start, "all"], out / "halogen.log", port=port, tokens=tokens, long=deep, env=env
            )
        got |= sensors.said() | {"backend": "ROCm", "graphics": "gfx1151"}
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        got["problem"] = f"{type(exc).__name__}: {exc}"[:400]
    return got


# ---- saying it ------------------------------------------------------------------------------


def report(result: dict[str, Any]) -> str:
    m = result["machine"]

    def num(row: dict[str, Any], *keys: str) -> str:
        at: Any = row
        for k in keys:
            at = at.get(k) if isinstance(at, dict) else None
        return "" if at is None else f"{at:g}"

    def long_wait(row: dict[str, Any]) -> str:
        tps = (row.get("read_long") or {}).get("tps")
        return f"{LONG / tps:.0f}" if tps else ""

    lines = [
        "# Tokens per second on this machine",
        "",
        f"{m['cpu']}, {m['memory_gb']} GB, {m['system']}, kernel {m['kernel']}, BIOS {m['bios'] or '?'}, "
        f"power mode {m['power_mode'] or '?'}. {result['at']}.",
        f"The graphics chip may use {m['graphics_shared_gb'] or '?'} GB of the shared memory.",
        "",
        f"| Model | File, GB | Writes, llama-bench | Writes after {DEEP // 1024}k tokens | Reads | "
        f"Reads a {LONG // 1024}k prompt | Seconds for it | Writes, real answer | Ready after, s | Chip, W | Hottest, C |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in result["models"]:
        lines.append(
            f"| {r['name']} | {r['bytes'] / 1e9:.1f} | {num(r, 'write', 'tps')} | "
            f"{num(r, 'write_deep', 'tps')} | {num(r, 'read', 'tps')} | "
            f"{num(r, 'read_long', 'tps')} | {long_wait(r)} | {num(r, 'answer', 'tps')} | "
            f"{num(r, 'answer', 'ready_s')} | {num(r, 'watts')} | {num(r, 'hottest_c')} |"
        )
    lines += ["", "All speeds are tokens per second."]
    for r in result["models"]:
        if "problem" in r:
            lines.append(f"- **{r['name']} did not finish.** {r['problem']}")
        elif not on_graphics(r):
            lines.append(
                f"- **{r['name']} ran on the processor, not the graphics chip.** Its numbers do not "
                "count."
            )
        elif "memory_gb_s" in r:
            lines.append(
                f"- {r['name']} reads its whole file for each token, so the memory gave "
                f"{r['memory_gb_s']:g} GB/s, of {BUS_GB_S:g} at most."
            )
    for r in result["models"]:
        if far := (r.get("answer") or {}).get("long"):
            lines.append(
                f"- {r['name']} read a real prompt of {far['tokens']:,} tokens in {far['s']:g} s, "
                f"{far['tps']:g} tokens per second."
            )
        if "engine" in r and "problem" not in r:
            lines.append(
                f"- {r['engine']}, by Peonist LLC, with its draft model, which guesses ahead while it "
                "writes. llama.cpp ran this model without one. Both got the same three questions."
            )
    builds = {(r["build"], r["backend"]) for r in result["models"] if r.get("build")}
    lines += [f"- llama.cpp b{b}, {how}." for b, how in sorted(builds)]
    lines.append("- The watts are the chip's own sensor, not the wall socket.")
    if not builds:
        return "\n".join([*lines, ""])
    lines += [
        "",
        "To compare another computer, run the same line there with the same file:",
        "",
        f"    llama-bench -m FILE.gguf -ngl 99 -fa 1 -b 2048 -ub 512 -p {SHORT} -n {WRITTEN} -r {ROUNDS}",
        "",
    ]
    return "\n".join(lines)


def say_now(text: str) -> None:
    print(text, flush=True)  # the log of a running job shows where it is


def run(
    models: list[dict[str, Any]], folder: Path, tools: Path, out: Path,
    *, deep: bool = True, tokens: int = ANSWER, say: Callable[[str], None] = say_now,
) -> dict[str, Any]:  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    card = graphics_card()
    result: dict[str, Any] = {
        "at": time.strftime("%Y-%m-%d %H:%M %Z"), "machine": machine(card), "models": [],
    }  # fmt: skip
    for model in models:
        say(f"{model['name']} ...")
        if model is FOR_HALOGEN:
            result["machine"]["system"] += " (Halogen's own image)"
            got = measure_halogen(folder, out, card, deep=deep, tokens=tokens)
        else:
            got = measure(model, folder, tools, out, card, deep=deep, tokens=tokens)
        result["models"].append(
            got
        )  # saved after each one, so a stop costs only the model under way
        (out / "results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        (out / "results.md").write_text(report(result), encoding="utf-8")
    say(report(result))
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="The workstation's speed test")
    p.add_argument("do", choices=("fetch", "run", "halogen"))
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--bin", type=Path, default=BIN)
    p.add_argument("--out", type=Path, default=Path(os.environ.get("OUT", "speed")))
    p.add_argument("--only", default="", help="names or small, medium, large")
    p.add_argument(
        "--quick", action="store_true", help="one round, short answers, nothing after a long text"
    )
    a = p.parse_args(argv)
    models = picked(a.only)
    if a.do == "fetch":
        for m in models if a.only else [*models, FOR_HALOGEN]:
            print(f"{m['name']}: {whole(m) / 1e9:.1f} GB", flush=True)
            try:
                fetch_all(m, a.models)
            except GivenUp as exc:  # its test says that it is missing, and the others go on
                print(exc, flush=True)
        return 0
    if a.do == "halogen":
        models = [FOR_HALOGEN]
    got = run(models, a.models, a.bin, a.out, deep=not a.quick, tokens=40 if a.quick else ANSWER)
    bad = [r for r in got["models"] if "problem" in r or not on_graphics(r)]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
