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

A box with a night (docs/box.md, "A box that works at night") runs several jobs at once
between its hours, and any test the owner asked for at any hour, then writes the time it wants to wake to sleep-until. A root helper that
install.sh put there, with limits of its own, sets the clock alarm and switches the box off.
This file has no power over the machine itself.

A box named in config/box.yaml also gets the nightly backtest on recorded order books
(docs/kalshi-books.md): one more file, checked against the SHA-256 in the list of jobs, that runs
first and by itself, and whose numbers are posted like any other result.

Every six hours, and at each start, it reads the manifest: when the version changed, it fetches the files the
manifest lists, checks each SHA-256, replaces them and exits, and systemd starts the new
version. Standard library only.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

HOME = Path(__file__).resolve().parent
try:  # on the box the generator is a file beside this one
    if __name__ == "__main__":  # `python3 -I` leaves this file's own folder off the path
        sys.path.append(str(HOME))
    import lab_worker  # type: ignore[import-not-found]
except ImportError:  # in the avatar's own tests it is in the package
    from research_scout import lab_worker

UPDATE_SECONDS = 6 * 3600
IDLE_SECONDS = 600
USER_AGENT = "avatar-box-agent"
STATE = "state.json"
USB_HELPER = Path("/usr/local/sbin/avatar-box-usb")  # box_usb.py, run by systemd as root
USB_ASK, USB_SAID = "usb-ask", "usb-said"
USB_SECONDS = 1900  # the first copy to a drive may take this long
SLEEP_FILE = "sleep-until"  # read and removed by the root helper (box.py, SLEEP)
AWAKE_SECONDS = 1800  # after someone starts it, it stays up this long so it can be reached
LOOK_SECONDS = 90  # after its own clock alarm started it, only long enough to look for work
SOONEST_WAKE = 900  # the root helper refuses a wake time under 600 s away
BOOKS = "book_lab.py"
BOOKS_SECONDS = 3 * 3600  # it is stopped after this long; the rest of the night is for the jobs
OVERRUN_S = 30.0  # how long past its limit a solve is given before it is stopped

# This file's own limits. The server's are the same or tighter (box.py; a test keeps them in
# step), but nothing the server sends can widen these.
MAX_N = 5000
MAX_SOLVE_S = 3600.0
MAX_INSTANCES = 20
MAX_WORKERS = 8
MAX_NIGHT_HOURS = 16.0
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
    if not cpu:  # an ARM board names itself here instead
        try:
            raw = Path("/proc/device-tree/model").read_bytes()
            cpu = raw.decode("utf-8", "replace").strip("\0 \n")[:80]
        except OSError:
            pass
    out: dict[str, Any] = {
        "cpu": cpu,
        "arch": platform.machine()[:20],
        "cores": os.cpu_count() or 0,
        "system": f"{platform.system()} {platform.release()}"[:60],
        "python": platform.python_version(),
    }
    try:  # a hot processor slows itself down, which changes the seconds
        milli = int(Path("/sys/class/thermal/thermal_zone0/temp").read_text(encoding="utf-8"))
        out["temp_c"] = round(milli / 1000)
    except (OSError, ValueError):
        pass
    return out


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
                    job["timeout_s"] + OVERRUN_S, tmp,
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
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310
        # urllib follows a redirect of a POST as a GET with no body, and a sign-in page is a
        # 200: neither took the result.
        moved = getattr(resp, "url", None) not in (None, url)
        if moved or resp.headers.get("Content-Type", "").startswith("text/html"):
            raise OSError("the post was not taken: redirected, or answered by a web page")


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
    _install({**fetched, "version": str(manifest.get("version")).encode()})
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


def check_night(raw: Any) -> dict[str, Any] | None:
    """The hours this box works, or None for a box that works around the clock. Raises
    ValueError when they are not hours this file accepts."""
    if raw is None:
        return None
    start, hours, workers = str(raw["start"]), float(raw["hours"]), int(raw["workers"])
    datetime.strptime(start, "%H:%M")
    ZoneInfo(str(raw["zone"]))
    if not 1 <= hours <= MAX_NIGHT_HOURS:
        raise ValueError(f"night hours {hours}")
    if not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f"workers {workers}")
    look = None if raw.get("look_at") is None else int(raw["look_at"])
    if look is not None and not 0 <= look <= 59:
        raise ValueError(f"look_at {look}")
    return {
        "start": start, "hours": hours, "workers": workers, "zone": str(raw["zone"]),
        "look_at": look,
    }  # fmt: skip


def night_at(night: dict[str, Any], now: float) -> tuple[float | None, float]:
    """(when the running night ends, or None by day; when the next night starts). Nights
    start by the wall clock of their own time zone, whatever the box's is set to."""
    zone = ZoneInfo(night["zone"])
    hour, minute = map(int, night["start"].split(":"))
    today = datetime.fromtimestamp(now, zone)
    starts = [
        (today + timedelta(days=d))
        .replace(hour=hour, minute=minute, second=0, microsecond=0, fold=0)
        .timestamp()
        for d in (-1, 0, 1, 2)
    ]
    ends = [t + night["hours"] * 3600 for t in starts if t <= now < t + night["hours"] * 3600]
    return (max(ends) if ends else None), min(t for t in starts if t > now)


def next_wake(night: dict[str, Any], now: float) -> float:
    """The next night, or sooner the next time by day it looks for a test: once an hour, at
    the minute `look_at`."""
    start = night_at(night, now)[1]
    if night.get("look_at") is None:
        return start
    hour = now - now % 3600 + night["look_at"] * 60
    looks = (hour + 3600 * k for k in range(26))
    by_day = (t for t in looks if t >= now + SOONEST_WAKE and night_at(night, t)[0] is None)
    return min(start, next(by_day, start))


def longest_s(job: Any) -> float:
    """The longest a job can take. 0 for one that is not a job: it is refused at once."""
    try:
        good = check_job(job)
    except (KeyError, TypeError, ValueError):
        return 0.0
    return float(good["instances"] * (good["timeout_s"] + OVERRUN_S))


def _attempt(job: dict[str, Any], binary: str) -> dict[str, Any]:
    try:
        out = run_job(job, binary)
    except Exception as exc:  # noqa: BLE001 - a refused or failed job is reported, not retried
        out = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    return out | {"machine": machine()}


def _post_patiently(url: str, body: dict[str, Any]) -> None:
    """Half an hour of solving is not lost to a minute without Wi-Fi."""
    for pause in (15, 60, 180):
        try:
            return post(url, body)
        except (OSError, http.client.HTTPException) as exc:  # a reply cut off is one
            print(f"post: {type(exc).__name__}: {exc}", file=sys.stderr)
            time.sleep(pause)
    post(url, body)


def fetch(cfg: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = json.loads(_get(cfg["jobs_url"]))
    return out


def work(
    cfg: dict[str, Any],
    *,
    stop_after: int | None = None,
    workers: int = 1,
    until: float | None = None,
    listed: dict[str, Any] | None = None,
    slot: str = "",
) -> int:
    """Run the jobs of the current batch not yet done, `workers` at a time, and post each
    result as it finishes. Returns how many ran. With `until`, a job starts only when it
    would end by then at its very longest, so no job is cut off and none is dropped for
    being slow: which formulas get run never depends on how hard they turn out to be.
    `slot` keeps what is done of a second list apart from the nightly batch."""
    listed = listed if listed is not None else fetch(cfg)
    batch, jobs = str(listed.get("batch", "")), listed.get("jobs", [])
    state = load_state()
    here = state.setdefault(slot, {}) if slot else state
    if here.get("batch") != batch:
        here |= {"batch": batch, "done": []}
    todo = [
        (str(job["id"]), job)
        for job in (jobs if isinstance(jobs, list) else [])
        if isinstance(job, dict) and job.get("id") and str(job["id"]) not in here["done"]
    ][:stop_after]
    ran = 0
    running: dict[Future[dict[str, Any]], str] = {}
    failed: Exception | None = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            while todo and len(running) < workers and failed is None:
                if until is not None and time.time() + longest_s(todo[0][1]) > until:
                    todo = []
                    break
                jid, job = todo.pop(0)
                running[pool.submit(_attempt, job, cfg["spinsat"])] = jid
            if not running:
                break
            for done in wait(running, return_when=FIRST_COMPLETED).done:
                jid = running.pop(done)
                try:
                    _post_patiently(
                        cfg["report_url"], {"batch": batch, "job_id": jid} | done.result()
                    )
                except Exception as exc:  # noqa: BLE001 - let the others finish, then say so
                    failed = exc
                    continue
                here["done"].append(jid)
                save_state(state)
                ran += 1
    if failed is not None:
        raise failed
    return ran


def books_night(cfg: dict[str, Any], job: dict[str, Any], tonight: str) -> bool:
    """The backtest on recorded order books, once a night. True when it ran. What it prints is
    reported, or why it failed; neither keeps the box from its other jobs."""
    state = load_state()
    if state.get("books") == tonight:
        return False
    save_state(state | {"books": tonight})
    try:
        path, want = HOME / BOOKS, str(job["sha256"])
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != want:
            data = _get(f"{cfg['report_url']}/{BOOKS}")
            if hashlib.sha256(data).hexdigest() != want:
                raise ValueError(f"{BOOKS}: checksum does not match the job")
            _install({BOOKS: data})
        done = subprocess.run(  # noqa: S603 - fixed arguments, no shell
            [sys.executable, "-I", str(path)], input=json.dumps(job), capture_output=True,
            text=True, env={}, cwd=HOME, timeout=BOOKS_SECONDS, check=False,
        )  # fmt: skip
        if done.returncode:
            raise RuntimeError((done.stderr.strip() or f"exit {done.returncode}").splitlines()[-1])
        result: dict[str, Any] = {"books": json.loads(done.stdout)}
    except Exception as exc:  # noqa: BLE001 - reported instead
        result = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    result["usb"] = usb_backup()
    body = {"batch": "books", "job_id": tonight, "machine": machine()}
    _post_patiently(cfg["report_url"], body | result)
    return True


def usb_backup() -> dict[str, Any]:
    """Asks the root helper to back the recording up to a USB drive, if one is plugged in."""
    if not USB_HELPER.exists():
        return {"state": "setup"}
    said = HOME / USB_SAID
    said.unlink(missing_ok=True)
    (HOME / USB_ASK).touch()
    until = time.monotonic() + USB_SECONDS
    while not said.exists():
        if time.monotonic() > until:
            return {"state": "error", "why": "no answer from the drive"}
        time.sleep(2)
    try:
        got = json.loads(said.read_text(encoding="utf-8"))
        return got if isinstance(got, dict) else {"state": "error"}
    except (OSError, ValueError) as exc:
        return {"state": "error", "why": type(exc).__name__}


def _uptime() -> float:
    try:
        return float(Path("/proc/uptime").read_text(encoding="ascii").split()[0])
    except (OSError, ValueError):
        return 0.0


def ask_to_sleep(wake: float) -> bool:
    """Leave the wake time for the root helper. Not in the first half hour after someone
    switched the box on, so it stays up long enough to reach. A start at the time this file
    last asked for was the clock alarm, and needs no such wait."""
    state, up = load_state(), _uptime()
    by_alarm = abs(time.time() - up - float(state.get("wake", 0))) < 300
    if up < (LOOK_SECONDS if by_alarm else AWAKE_SECONDS):
        return False
    save_state(state | {"wake": int(wake)})
    tmp = HOME / f".{SLEEP_FILE}.new"
    tmp.write_text(f"{int(wake)}\n", encoding="ascii")
    tmp.replace(HOME / SLEEP_FILE)
    return True


def night_turn(cfg: dict[str, Any], *, clock: Callable[[], float] = time.time) -> int | None:
    """One turn of a box that works at night; None when this box has no night. Tests that
    were asked for run at any hour, all cores. Then by night it runs what fits of the batch, by
    day nothing, except one job right after setup so the avatar can say the box works. With
    nothing left to run it asks to be switched off until it next has to look."""
    state = load_state()
    listed: dict[str, Any] | None = None
    try:
        listed = fetch(cfg)
        night = check_night(listed.get("night"))
        if state.get("night") != night:
            state["night"] = night
            save_state(state)
    except Exception as exc:  # noqa: BLE001 - offline by day it still switches off
        print(f"jobs: {type(exc).__name__}: {exc}", file=sys.stderr)
        listed, night = None, state.get("night")
    if night is None:
        return None if listed is not None else 0
    end, _ = night_at(night, clock())
    ran = 0
    cores = min(night["workers"], os.cpu_count() or 1)
    try:
        if listed is not None and isinstance(listed.get("tests"), dict):
            ran = work(cfg, workers=cores, listed=listed["tests"], slot="tests")
        if ran:
            pass  # look again before anything else: there may be another test
        elif listed is not None and not state.get("proved"):
            ran = work(cfg, stop_after=1, listed=listed)
            if ran:
                save_state(load_state() | {"proved": True})
        elif listed is not None and end is not None:
            if isinstance(listed.get("books"), dict):
                start = datetime.fromtimestamp(end, ZoneInfo(night["zone"])) - timedelta(
                    hours=night["hours"]
                )
                try:
                    books_night(cfg, listed["books"], f"{start:%Y-%m-%d}")
                except (OSError, http.client.HTTPException) as exc:
                    print(f"books: {type(exc).__name__}: {exc}", file=sys.stderr)
            ran = work(cfg, workers=cores, until=end, listed=listed)
    except Exception:
        if end is None:  # a day it cannot report in is not a reason to stay on
            ask_to_sleep(next_wake(night, clock()))
        raise
    if not ran and (listed is not None or end is None):
        ask_to_sleep(next_wake(night, clock()))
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
            ran = night_turn(cfg)
            if ran is None:
                ran = work(cfg, stop_after=1)  # one job, then look at the update clock again
        except Exception as exc:  # noqa: BLE001 - try again later
            print(f"work: {type(exc).__name__}: {exc}", file=sys.stderr)
            ran = 0
        if not ran:
            # a box that woke only to look is off again within a couple of minutes
            time.sleep(
                max(5.0, LOOK_SECONDS - _uptime()) if _uptime() < LOOK_SECONDS else IDLE_SECONDS
            )


if __name__ == "__main__":
    sys.exit(main())
