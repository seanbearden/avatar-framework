#!/usr/bin/env python3
"""The avatar's agent on a reader box: a small computer at home with a graphics chip (the owner's
Jetson) that runs a language model locally (docs/reader.md). The job publishes this file to
the avatar's service; install.sh puts it in /opt/avatar-reader with the box's config.json,
installs Ollama, and runs this as the unprivileged user avatar-reader.

It only ever calls out, and to two places: the avatar's services, and Ollama on this machine
(127.0.0.1). It fetches a list of reading jobs from its own signed address. A job is text: a
system prompt and one item to assess. The model reads it with no tools and must answer in the
fixed shape below (two scores, a short hook, a short reason), which Ollama enforces and this
file checks again; that answer is all that is posted back. The item's text is untrusted, and
nothing it says can make this agent do anything but score it.

When its config has a `photos_url`, it also reads the avatar's camera (docs/eye.md): beside the
scoring it asks every few seconds for a photo the owner has just asked for. The same local model
describes it, with no tools, and only its words are posted back. The photo is held in memory
and never written to disk here.

Every six hours it reads the manifest: when the version changed, it fetches this file, checks
its SHA-256, replaces it and exits, and systemd starts the new version. Standard library only.
"""

from __future__ import annotations

import base64
import hashlib
import json
import platform
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

HOME = Path(__file__).resolve().parent
UPDATE_SECONDS = 6 * 3600
IDLE_SECONDS = 600
USER_AGENT = "avatar-reader-agent"
STATE = "state.json"
OLLAMA = "http://127.0.0.1:11434"  # this machine only; never taken from a job or the config

# This file's own limits. Nothing the server sends can widen them.
MAX_TEXT = 24000  # characters of system prompt plus item in one job
MAX_JOBS = 200  # jobs read from one batch
MAX_TOKENS = 400  # the most the model may write for one item
READ_TIMEOUT_S = 600
PULL_TIMEOUT_S = 3600
PHOTO_POLL_S = 5
PHOTO_CHECK_S = 600  # between two looks at which model to have ready
PHOTO_RETRY_S = 60  # after a failure: no network, no Ollama, or the box is not registered
PHOTO_TIMEOUT_S = 110  # the avatar stops waiting at 120
MAX_PHOTO = 1024 * 1024
MAX_WORDS = 300  # tokens the model may write about a photo
TICKET = re.compile(r"^[0-9a-f]{24}$")
MODEL = re.compile(r"^[a-z0-9][a-z0-9._-]{0,40}(:[a-z0-9][a-z0-9._-]{0,40})?$")
JOB_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")

# What the model must return. The same fields as the cloud triage judge's answer.
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "problem_id": {"type": ["string", "null"]},
        "relevance": {"type": "number", "minimum": 0, "maximum": 1},
        "merit": {"type": "number", "minimum": 0, "maximum": 1},
        "hook": {"type": "string"},
        "reason": {"type": "string"},
    },
    "required": ["problem_id", "relevance", "merit", "hook", "reason"],
}


def load_config() -> dict[str, Any]:
    out: dict[str, Any] = json.loads((HOME / "config.json").read_text(encoding="utf-8"))
    return out


def machine() -> dict[str, Any]:
    board = ""
    try:
        board = Path("/proc/device-tree/model").read_text(encoding="utf-8").strip("\x00\n")[:80]
    except OSError:
        pass
    return {
        "board": board,
        "arch": platform.machine()[:20],
        "system": f"{platform.system()} {platform.release()}"[:60],
        "python": platform.python_version(),
    }


def check_job(job: dict[str, Any]) -> dict[str, str]:
    jid, system, prompt = str(job["id"]), job["system"], job["prompt"]
    if not JOB_ID.match(jid):
        raise ValueError("job id")
    if not isinstance(system, str) or not isinstance(prompt, str):
        raise ValueError("a job is text")
    if not prompt or len(system) + len(prompt) > MAX_TEXT:
        raise ValueError("job text is empty or too long")
    return {"id": jid, "system": system, "prompt": prompt}


def check_answer(text: str) -> dict[str, Any]:
    """The model's answer as the fixed shape, or ValueError."""
    raw = json.loads(text)
    if not isinstance(raw, dict):
        raise ValueError("the model did not return an object")
    relevance, merit = float(raw["relevance"]), float(raw["merit"])
    if not (0 <= relevance <= 1 and 0 <= merit <= 1):
        raise ValueError("a score is outside 0 to 1")
    problem = raw.get("problem_id")
    return {
        "problem_id": str(problem)[:80] if isinstance(problem, str) and problem else None,
        "relevance": round(relevance, 4),
        "merit": round(merit, 4),
        "hook": str(raw.get("hook", ""))[:200],
        "reason": str(raw.get("reason", ""))[:400],
    }


def _json(url: str, body: dict[str, Any] | None = None, timeout: float = 30) -> Any:
    req = urllib.request.Request(
        url,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
        method="GET" if body is None else "POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed hosts
        # urllib follows a redirect of a POST as a GET with no body: nothing was taken.
        if body is not None and getattr(resp, "url", None) not in (None, url):
            raise OSError("the post was redirected")
        return json.loads(resp.read() or b"null")


def ask_model(model: str, system: str, prompt: str) -> dict[str, Any]:
    """One item through the local model: no tools, temperature 0, the fixed answer shape."""
    if not MODEL.match(model):
        raise ValueError(f"model name {model!r}")
    start = time.monotonic()
    out = _json(
        f"{OLLAMA}/api/chat",
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "format": SCHEMA,
            "options": {"temperature": 0, "num_predict": MAX_TOKENS},
        },
        timeout=READ_TIMEOUT_S,
    )
    answer = check_answer(str(out["message"]["content"]))
    return {
        "answer": answer,
        "seconds": round(time.monotonic() - start, 2),
        "tokens_in": int(out.get("prompt_eval_count") or 0),
        "tokens_out": int(out.get("eval_count") or 0),
    }


def ensure_model(model: str) -> None:
    """Have Ollama fetch the model (from its own library, by name) when it is not here yet."""
    if not MODEL.match(model):
        raise ValueError(f"model name {model!r}")
    have = {str(m.get("name", "")) for m in _json(f"{OLLAMA}/api/tags").get("models", [])}
    if model not in have and f"{model}:latest" not in have:
        _json(f"{OLLAMA}/api/pull", {"model": model, "stream": False}, timeout=PULL_TIMEOUT_S)


def ollama_version() -> str:
    try:
        return str(_json(f"{OLLAMA}/api/version").get("version", ""))[:20]
    except Exception:  # noqa: BLE001 - reported as unknown
        return ""


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 - https from config
        data: bytes = resp.read()
    return data


def post(url: str, body: dict[str, Any]) -> None:
    _json(url, body)


def _install(files: dict[str, bytes]) -> None:
    """All of these files in place, or none. A checksum only says the bytes arrived: code that
    this device's Python cannot compile would leave it dead, with no way to update itself. Every
    file is on the disk before the first one is replaced, so a disk that fills changes nothing."""
    for name, data in files.items():
        if name.endswith(".py"):
            compile(data, name, "exec")  # a SyntaxError or ValueError refuses the update
    new = {name: HOME / f".{name}.new" for name in files}
    try:
        for name, data in files.items():
            new[name].write_bytes(data)
        for name, tmp in new.items():
            tmp.replace(HOME / name)
    except OSError:
        for tmp in new.values():
            tmp.unlink(missing_ok=True)
        raise


def update(cfg: dict[str, Any]) -> bool:
    """True when a new version of this file was written (the caller exits and systemd restarts
    it). Only this file is ever replaced."""
    manifest = json.loads(_get(cfg["manifest_url"]))
    if str(manifest.get("version")) == _installed_version():
        return False
    files = manifest.get("files", {})
    if set(files) != {"reader_agent.py"}:
        raise ValueError(f"refusing manifest files {sorted(files)!r}")
    data = _get(cfg["manifest_url"].rsplit("/", 1)[0] + "/reader_agent.py")
    if hashlib.sha256(data).hexdigest() != files["reader_agent.py"]:
        raise ValueError("reader_agent.py: checksum does not match the manifest")
    _install({"reader_agent.py": data, "version": str(manifest.get("version")).encode()})
    return True


def _installed_version() -> str:
    try:
        return (HOME / "version").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


# What the disk would not take (full), kept here until it does: a job already posted is not
# run again while this process lives, and after a restart only those the disk could not hold.
_held: dict[Path, dict[str, Any]] = {}


def load_state() -> dict[str, Any]:
    if HOME / STATE in _held:
        held: dict[str, Any] = json.loads(json.dumps(_held[HOME / STATE]))
        return held
    try:
        out: dict[str, Any] = json.loads((HOME / STATE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"batch": "", "done": []}
    return out


def save_state(state: dict[str, Any]) -> None:
    """Never raises: a state the disk refuses is held in memory, and the log says so once."""
    path, tmp = HOME / STATE, HOME / f".{STATE}.new"
    try:
        tmp.write_text(json.dumps(state), encoding="utf-8")
        tmp.replace(path)
    except OSError as exc:
        try:
            tmp.unlink(missing_ok=True)  # a half-written file only takes more room
        except OSError:
            pass
        if path not in _held:
            print(f"state: cannot save ({exc}); kept in memory until it can", file=sys.stderr)
        _held[path] = json.loads(json.dumps(state))
        return
    _held.pop(path, None)


def work(cfg: dict[str, Any], *, stop_after: int | None = None) -> int:
    """Read the items of the current batch not yet done; post each answer as it finishes.
    Returns how many were read."""
    listed = json.loads(_get(cfg["jobs_url"]))
    batch, model = str(listed.get("batch", "")), str(listed.get("model", ""))
    jobs = listed.get("jobs", [])
    state = load_state()
    if state.get("batch") != batch:
        state = {"batch": batch, "done": []}
    ran = 0
    ready = False
    for job in (jobs if isinstance(jobs, list) else [])[:MAX_JOBS]:
        jid = str(job.get("id", "")) if isinstance(job, dict) else ""
        if not jid or jid in state["done"]:
            continue
        if not ready:
            ensure_model(model)  # a failure here leaves the batch for the next try
            ready = True
        body: dict[str, Any] = {"batch": batch, "job_id": jid, "model": model}
        try:
            checked = check_job(job)
            body |= ask_model(model, checked["system"], checked["prompt"])
        except Exception as exc:  # noqa: BLE001 - reported, not retried
            body["error"] = f"{type(exc).__name__}: {exc}"[:300]
        if ran == 0:
            body["machine"] = machine() | {"ollama": ollama_version()}
        post(cfg["report_url"], body)
        state["done"].append(jid)
        save_state(state)
        ran += 1
        if stop_after is not None and ran >= stop_after:
            break
    return ran


def read_photo(job: dict[str, Any]) -> dict[str, Any]:
    """One photo and one question through the local model."""
    model, system, question = str(job["model"]), str(job["system"]), str(job["question"])
    jpeg = base64.b64decode(str(job["jpeg"]), validate=True)
    if not MODEL.match(model) or len(system) + len(question) > MAX_TEXT:
        raise ValueError("photo job")
    if len(jpeg) > MAX_PHOTO or not jpeg.startswith(b"\xff\xd8"):
        raise ValueError("not a photo")
    start = time.monotonic()
    out = _json(
        f"{OLLAMA}/api/chat",
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": question or "What do you see?",
                    "images": [base64.b64encode(jpeg).decode()],
                },
            ],
            "stream": False,
            "options": {"temperature": 0, "num_predict": MAX_WORDS},
        },
        timeout=PHOTO_TIMEOUT_S,
    )
    text = str(out["message"]["content"]).strip()
    if not text:
        raise ValueError("the model said nothing")
    return {"text": text[:4000], "seconds": round(time.monotonic() - start, 1)}


def photos(url: str, *, polls: int | None = None) -> int:
    """Have the model ready, then ask for photos for a while. Returns how many were read."""
    ensure_model(str(_json(f"{url}/hello")["model"]))
    until, n, asked = time.monotonic() + PHOTO_CHECK_S, 0, 0
    while time.monotonic() < until and (polls is None or asked < polls):
        asked += 1
        job = _json(f"{url}/next")  # 204, no body: nothing to read
        if not job:
            time.sleep(PHOTO_POLL_S)
            continue
        ticket = str(job["ticket"])
        if not TICKET.match(ticket):
            raise ValueError("ticket")
        try:
            said = read_photo(job)
        except Exception as exc:  # noqa: BLE001 - reported, so the avatar need not wait
            print(f"photo: {type(exc).__name__}: {exc}", file=sys.stderr)
            said = {"error": type(exc).__name__}
        post(f"{url}/{ticket}", said)
        n += 1
    return n


def photo_loop(url: str) -> None:
    while True:
        try:
            photos(url)
        except Exception as exc:  # noqa: BLE001 - try again; the scoring goes on beside it
            print(f"photos: {type(exc).__name__}: {exc}", file=sys.stderr)
            time.sleep(PHOTO_RETRY_S)


def main() -> int:
    cfg = load_config()
    if cfg.get("photos_url"):
        threading.Thread(target=photo_loop, args=(str(cfg["photos_url"]),), daemon=True).start()
    last_update = 0.0
    while True:
        if time.time() - last_update >= UPDATE_SECONDS:
            last_update = time.time()
            try:
                if update(cfg):
                    return 0  # systemd starts the new version
            except Exception as exc:  # noqa: BLE001 - keep working on the old version
                print(f"update: {type(exc).__name__}: {exc}", file=sys.stderr)
        try:
            ran = work(cfg, stop_after=20)
        except Exception as exc:  # noqa: BLE001 - try again later
            print(f"work: {type(exc).__name__}: {exc}", file=sys.stderr)
            ran = 0
        if not ran:
            time.sleep(IDLE_SECONDS)


if __name__ == "__main__":
    sys.exit(main())
