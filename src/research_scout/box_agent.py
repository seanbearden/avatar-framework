#!/usr/bin/env python3
"""The avatar's agent on a lab box: a spare computer at home that runs the lab's SpinSAT
experiments (docs/box.md). The job publishes this file, with lab_worker.py beside it, to the
avatar's service; install.sh puts both in /opt/avatar-box with the box's config.json and a
SpinSAT binary built from source, and runs this as the unprivileged user avatar-box.

It only ever calls out. It fetches a list of jobs from its own signed address, runs each one
and posts the result there. A job is numbers and names, never code: a formula family, a size,
a seed, a time limit and the name of a SpinSAT setting from the table below. The formulas are
generated here from the seed, SpinSAT runs with an empty environment, and every answer it
gives is checked here against the formula before it is reported. The limits below are this
file's own: a job outside them is refused whatever the server says.

Every six hours it reads the manifest: when the version changed, it fetches the files the
manifest lists, checks each SHA-256, replaces them and exits, and systemd starts the new
version. Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

try:  # on the box the generator is a file beside this one
    import lab_worker  # type: ignore[import-not-found]
except ImportError:  # in the avatar's own tests it is in the package
    from research_scout import lab_worker

HOME = Path(__file__).resolve().parent
UPDATE_SECONDS = 6 * 3600
IDLE_SECONDS = 600
USER_AGENT = "avatar-box-agent"
STATE = "state.json"

# This file's own limits. The server's are the same or tighter (box.py; a test keeps them in
# step), but nothing the server sends can widen these.
MAX_N = 5000
MAX_SOLVE_S = 3600.0
MAX_INSTANCES = 20
FAMILIES = ("uniform", "planted")
# SpinSAT settings a job may name. Only these arguments ever reach the command line.
VARIANTS: dict[str, tuple[str, ...]] = {
    "": (),
    "zeta-1": ("--zeta", "1"),
    "zeta-0.1": ("--zeta", "0.1"),
    "zeta-0.01": ("--zeta", "0.01"),
    "trapezoid": ("--method", "trapezoid"),
    "rk4": ("--method", "rk4"),
    "bs3": ("--method", "bs3"),
    "strang": ("--method", "strang"),
    "warm-restart": ("--restart-mode", "warm"),
    "no-restart": ("--no-restart",),
    "ser": ("--ser",),
}


def load_config() -> dict[str, Any]:
    out: dict[str, Any] = json.loads((HOME / "config.json").read_text(encoding="utf-8"))
    return out


def machine() -> dict[str, Any]:
    """What this box is, so results from different machines are never pooled."""
    cpu = ""
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                cpu = line.split(":", 1)[1].strip()[:80]
                break
    except OSError:
        cpu = platform.processor()[:80]
    return {
        "cpu": cpu,
        "arch": platform.machine()[:20],
        "cores": os.cpu_count() or 0,
        "system": f"{platform.system()} {platform.release()}"[:60],
        "python": platform.python_version(),
    }


def check_job(job: dict[str, Any]) -> dict[str, Any]:
    """The job with its fields as the types this file uses. Raises ValueError when it is not
    one this box runs."""
    jid, family, variant = str(job["id"]), str(job["family"]), str(job.get("variant", ""))
    n, instances, seed = int(job["n"]), int(job["instances"]), int(job["seed"])
    alpha, p0 = float(job["alpha"]), float(job.get("p0", 0.08))
    timeout_s = float(job["timeout_s"])
    if not jid or len(jid) > 64 or not jid.replace("-", "").isalnum():
        raise ValueError("job id")
    if family not in FAMILIES:
        raise ValueError(f"family {family!r}")
    if not 10 <= n <= MAX_N:
        raise ValueError(f"n {n}")
    if not 1 <= alpha <= 10:
        raise ValueError(f"alpha {alpha}")
    if not 0 <= p0 <= 0.25:
        raise ValueError(f"p0 {p0}")
    if not 1 <= instances <= MAX_INSTANCES:
        raise ValueError(f"instances {instances}")
    if not 1 <= timeout_s <= MAX_SOLVE_S:
        raise ValueError(f"timeout_s {timeout_s}")
    if variant not in VARIANTS:
        raise ValueError(f"variant {variant!r}")
    return {
        "id": jid, "family": family, "n": n, "alpha": alpha, "p0": p0, "instances": instances,
        "timeout_s": timeout_s, "seed": seed, "variant": variant,
    }  # fmt: skip


def satisfies(clauses: list[tuple[int, ...]], assignment: dict[int, bool]) -> bool:
    return all(any(assignment.get(abs(x)) == (x > 0) for x in c) for c in clauses)


def _run(args: list[str], timeout: float, cwd: str) -> str:
    """A command with an empty environment and no input: it sees no secret of this box."""
    done = subprocess.run(  # noqa: S603 - fixed arguments, no shell
        args, capture_output=True, text=True, env={}, cwd=cwd, timeout=timeout, check=False
    )
    return done.stdout


def spinsat_version(binary: str) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        version = _run([binary, "--version"], 10, tmp).strip()[:40]
    if not version.startswith("spinsat"):
        raise RuntimeError("the binary did not answer --version as SpinSAT does")
    return version


def run_job(job: dict[str, Any], binary: str) -> dict[str, Any]:
    """One job: `instances` fresh formulas from the seed, SpinSAT on each, every answer
    checked. The same shape as a row of the cloud lab's SpinSAT results."""
    job = check_job(job)
    version = spinsat_version(binary)
    rng = random.Random(job["seed"])
    runs = []
    with tempfile.TemporaryDirectory() as tmp:
        for k in range(job["instances"]):
            if job["family"] == "planted":
                clauses, hidden = lab_worker.planted_3sat(job["n"], job["alpha"], job["p0"], rng)
                if not satisfies([tuple(c) for c in clauses], dict(enumerate(hidden))):
                    raise RuntimeError("a planted formula is not satisfied by its solution")
            else:
                clauses = lab_worker.random_3sat(job["n"], job["alpha"], rng)
            cnf = Path(tmp) / "instance.cnf"
            cnf.write_text(
                f"p cnf {job['n']} {len(clauses)}\n"
                + "".join(" ".join(map(str, c)) + " 0\n" for c in clauses),
                encoding="ascii",
            )
            start = time.monotonic()
            try:
                text = _run(
                    [binary, "--timeout", str(job["timeout_s"]), "--seed",
                     str(job["seed"] * 1000 + k), *VARIANTS[job["variant"]], str(cnf)],
                    job["timeout_s"] + 30, tmp,
                )  # fmt: skip
            except subprocess.TimeoutExpired:
                text = ""
            seconds = round(time.monotonic() - start, 3)
            claimed = "s SATISFIABLE" in text
            values: dict[int, bool] = {}
            for line in text.splitlines():
                if line.startswith("v "):
                    for tok in line[2:].split():
                        if tok.lstrip("-").isdigit() and int(tok) != 0:
                            values[abs(int(tok))] = int(tok) > 0
            verified = claimed and satisfies([tuple(c) for c in clauses], values)
            runs.append({"claimed": claimed, "verified": verified, "seconds": seconds})
    return {"job": job, "runs": runs, "version": version}


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 - https from config
        data: bytes = resp.read()
    return data


def post(url: str, body: dict[str, Any]) -> None:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30):  # noqa: S310
        pass


def update(cfg: dict[str, Any]) -> bool:
    """True when new files were written (the caller exits so systemd restarts it). Only the
    agent's own code is replaced; config.json and the SpinSAT binary are the installer's."""
    manifest = json.loads(_get(cfg["manifest_url"]))
    if str(manifest.get("version")) == _installed_version():
        return False
    base = cfg["manifest_url"].rsplit("/", 1)[0]
    fetched = {}
    for name in manifest.get("files", {}):
        if name not in ("box_agent.py", "lab_worker.py"):
            raise ValueError(f"refusing file name {name!r}")
    for name, digest in manifest.get("files", {}).items():
        data = _get(f"{base}/{name}")
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"{name}: checksum does not match the manifest")
        fetched[name] = data
    for name, data in fetched.items():
        tmp = HOME / f".{name}.new"
        tmp.write_bytes(data)
        tmp.replace(HOME / name)
    (HOME / "version").write_text(str(manifest.get("version")), encoding="utf-8")
    return True


def _installed_version() -> str:
    try:
        return (HOME / "version").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def load_state() -> dict[str, Any]:
    try:
        out: dict[str, Any] = json.loads((HOME / STATE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"batch": "", "done": []}
    return out


def save_state(state: dict[str, Any]) -> None:
    tmp = HOME / f".{STATE}.new"
    tmp.write_text(json.dumps(state), encoding="utf-8")
    tmp.replace(HOME / STATE)


def work(cfg: dict[str, Any], *, stop_after: int | None = None) -> int:
    """Run the jobs of the current batch not yet done; post each result as it finishes.
    Returns how many ran."""
    listed = json.loads(_get(cfg["jobs_url"]))
    batch, jobs = str(listed.get("batch", "")), listed.get("jobs", [])
    state = load_state()
    if state.get("batch") != batch:
        state = {"batch": batch, "done": []}
    ran = 0
    for job in jobs if isinstance(jobs, list) else []:
        jid = str(job.get("id", "")) if isinstance(job, dict) else ""
        if not jid or jid in state["done"]:
            continue
        body: dict[str, Any] = {"batch": batch, "job_id": jid, "machine": machine()}
        try:
            body |= run_job(job, cfg["spinsat"])
        except Exception as exc:  # noqa: BLE001 - a refused or failed job is reported, not retried
            body["error"] = f"{type(exc).__name__}: {exc}"[:300]
        post(cfg["report_url"], body)
        state["done"].append(jid)
        save_state(state)
        ran += 1
        if stop_after is not None and ran >= stop_after:
            break
    return ran


def main() -> int:
    cfg = load_config()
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
            ran = work(cfg, stop_after=1)  # one job, then look at the update clock again
        except Exception as exc:  # noqa: BLE001 - try again later
            print(f"work: {type(exc).__name__}: {exc}", file=sys.stderr)
            ran = 0
        if not ran:
            time.sleep(IDLE_SECONDS)


if __name__ == "__main__":
    sys.exit(main())
