"""GitHub refusing to start jobs: tell the owner once, and start his builds again when it is over.

On 2026-12-24 the account's Actions budget ran out. Every workflow run then failed within seconds
without a runner: a Deploy, the checks, and it would have been the same for a `/build`. The dev
job reports on its issue when it stops, but a job that never starts reports nothing.

A refused job is told apart from one that failed by itself: it has no steps and no runner, and
GitHub leaves a note on it that says why. The interview job looks once an hour.

When a later run starts again, the `/build` runs that were refused are run again, once each: the owner
asked for them and nothing of them ran. It is the same run with the same task and model. No other
workflow is started from here, and never a Deploy.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

import httpx

from .errtext import error_text, plain
from .library import Library

CURSOR = "github:refused"
LOOK_BACK = timedelta(days=3)
MOST_RUNS = 6  # failed runs opened per look
BUILD_WORKFLOW = ".github/workflows/avatar-dev.yml"
BILLING = "https://github.com/settings/billing"

Push = Callable[[str, str, str], None]


def _when(run: dict[str, Any]) -> datetime:
    return datetime.fromisoformat(str(run.get("run_started_at") or run["created_at"]))


def refused_job(jobs: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The first job that GitHub did not start, if any."""
    for j in jobs:
        if j.get("conclusion") == "failure" and not j.get("steps") and not j.get("runner_id"):
            return j
    return None


def _why(gh: Any, job: dict[str, Any]) -> str:
    """GitHub's own words on the refused job; "" when they cannot be read."""
    try:
        notes = gh._ok("GET", f"/repos/{gh.repo}/check-runs/{int(job['id'])}/annotations")
        return plain(str(notes[0]["message"]), 200) if notes else ""
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError):
        return ""


def run_jobwatch(lib: Library, gh: Any, push: Push | None, now: datetime) -> dict[str, Any]:
    """One look. `gh` is the avatar's account on its own repository (propose.GitHubProposer)."""
    got = gh._ok("GET", f"/repos/{gh.repo}/actions/runs", params={"per_page": 50})
    if not isinstance(got, dict) or not isinstance(got.get("workflow_runs"), list):
        raise ValueError("GitHub did not answer with workflow runs")
    runs = [
        r
        for r in got["workflow_runs"]
        if r.get("status") == "completed" and now - _when(r) < LOOK_BACK
    ]
    saved = lib.get_cursor(CURSOR) or "{}"
    state = json.loads(saved)
    known: dict[str, bool] = state.get("runs") or {}  # run id/attempt -> was it refused
    names = {f"{r['id']}/{r.get('run_attempt', 1)}": r for r in runs}
    known = {k: v for k, v in known.items() if k in names}
    refused: list[tuple[str, dict[str, Any]]] = []
    why = str(state.get("why") or "")
    opened = 0
    for key, r in names.items():
        if r.get("conclusion") != "failure":
            continue
        if key not in known:
            if opened == MOST_RUNS:
                continue  # looked at in the next hour
            opened += 1
            jobs = gh._ok("GET", f"/repos/{gh.repo}/actions/runs/{int(r['id'])}/jobs")
            job = refused_job(jobs.get("jobs") or [])
            known[key] = job is not None
            if job is not None:
                why = _why(gh, job) or why
        if known[key]:
            refused.append((key, r))
    started = [_when(r) for k, r in names.items() if r.get("conclusion") == "success"]
    over = not refused or (bool(started) and max(started) > max(_when(r) for _, r in refused))
    out: dict[str, Any] = {"refused": len(refused)} if refused else {}
    told = bool(state.get("told"))
    if refused and not over and not told:
        kinds = sorted({plain(str(r.get("name")), 40) for _, r in refused})
        if push is not None:
            push(
                "GitHub is not starting my jobs",
                f"Not started: {', '.join(kinds)}. Builds, checks and deploys wait. "
                + (f"GitHub says: {why} " if why else "The usual cause is the Actions budget. ")
                + "Refused builds start again by themselves once GitHub runs jobs again.",
                BILLING,
            )
        told = True
    again: list[int] = list(state.get("again") or [])
    if over:
        told = False
        for _, r in refused:
            # The run's id stays the same when it is run again, so it is asked for once only.
            if str(r.get("path", "")).split("@")[0] != BUILD_WORKFLOW or r["id"] in again:
                continue
            again.append(int(r["id"]))
            answer = gh._call(
                "POST", f"/repos/{gh.repo}/actions/runs/{int(r['id'])}/rerun-failed-jobs"
            )
            if answer.status_code >= 300:
                out["rerun_error"] = f"GitHub answered {answer.status_code}"
            else:
                out["started_again"] = out.get("started_again", 0) + 1
    ids = {int(r["id"]) for r in runs}
    kept = {"told": told, "runs": known, "why": why, "again": [i for i in again if i in ids]}
    if json.dumps(kept) != saved:
        lib.set_cursor(CURSOR, json.dumps(kept))
    return out


def look(lib: Library, gh: Any, push: Push | None, now: datetime) -> dict[str, Any]:
    """`run_jobwatch` for a job: whatever goes wrong costs the look and nothing else."""
    try:
        return run_jobwatch(lib, gh, push, now)
    except Exception as exc:  # noqa: BLE001
        return {"error": error_text(exc)}
