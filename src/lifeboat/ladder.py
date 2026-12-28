"""The recovery ladder: what the watchdog does about a dead scout. Standard library only.

The scout has two bodies, the same image deployed as the same Cloud Run job in two regions:

* `primary`, in var.region, started by its daily schedule;
* `standby`, in var.standby_region, never scheduled. It runs only when this watchdog starts it.

Which body may work is written in one small object, the lease (`body/lease.json` in the library
bucket). The scout reads it first and does nothing when it is not the active body, so the two
never write the library at once. Only this watchdog writes the lease. No lease means primary.

Each round (every six hours), after STOP and the capture in `core.run_watchdog`:

1. **Stopped is not crashed.** STOP set, or the primary schedule paused, means someone turned
   the avatar off on purpose: do nothing, say nothing, exit 0.
2. **Retry.** The heartbeat is stale and the active body has not been restarted since its last
   heartbeat: start it once.
3. **Move.** It was restarted and is still dead, or its region would not even take the request:
   hand the lease to the other region's body and start that one.
4. **Safe mode only.** Both have been tried: keep capturing (core.py), push once a day, and
   leave it to the owner.

While standby holds the lease, this watchdog is its schedule (one run when the last heartbeat is
20 hours old), and it hands the lease back once the primary region has answered on two rounds in
a row, a day after the move at the earliest.

What it can never do, by construction: change a schedule, an image, a config, a permission or a
cap. Its identity may start these two existing jobs and read their state, nothing else. And it
starts at most MAX_RECOVERIES runs in 24 hours, so a body that dies on every start costs a few
bounded runs a day, not a loop.
"""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from .core import STOP, Result, Store, _iso

LEASE = "body/lease.json"
LADDER = "lifeboat/ladder.json"
BODIES = ("primary", "standby")
MAX_RECOVERIES = 3  # runs started to recover, per 24 hours
STANDBY_EVERY = timedelta(hours=20)  # standby's "daily" run, started by this watchdog
FAILBACK_AFTER = timedelta(hours=24)  # stay moved at least this long
REPEAT_PUSH = timedelta(hours=24)  # the same bad news at most once a day

Notify = Callable[[str, str], None]


class Cloud(Protocol):
    """What the watchdog may ask of the platform. Each answer is best effort."""

    def run_job(self, body: str) -> bool:
        """Start one execution of that body's job. False if the request was refused or failed."""

    def job_ready(self, body: str) -> bool:
        """The body's job exists and its region answers. False on any error."""

    def schedule_paused(self) -> bool | None:
        """Whether the primary's daily schedule is paused; None when it cannot be read."""


@dataclass
class Lease:
    active: str = "primary"
    since: str = ""
    why: str = ""


def read_lease(data: Store) -> Lease:
    raw = data.read(LEASE)
    if raw is None:
        return Lease()
    try:
        d = json.loads(raw)
        active = d.get("active")
        if active in BODIES:
            return Lease(active, str(d.get("since", "")), str(d.get("why", "")))
    except (ValueError, AttributeError):
        pass
    return Lease()  # an unreadable lease falls back to the default, never to "nobody"


def write_lease(data: Store, active: str, now: datetime, why: str) -> None:
    body = {"active": active, "since": now.isoformat(), "why": why}
    data.write(LEASE, json.dumps(body, sort_keys=True).encode())


def other(body: str) -> str:
    return "standby" if body == "primary" else "primary"


def ntfy_notify(
    topic: str, token: str = "", server: str = "https://ntfy.sh", *, quiet: bool = False
) -> Notify:
    def send(title: str, body: str) -> None:
        req = urllib.request.Request(
            f"{server.rstrip('/')}/{topic}",
            data=body.encode(),
            headers={"Title": title, "Tags": "rotating_light"}
            | ({"Authorization": f"Bearer {token}"} if token else {})
            | ({"Priority": "low"} if quiet else {}),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20):  # noqa: S310 - fixed https host
            pass

    return send


def run_ladder(
    data: Store,
    control: Store,
    watch: Result,
    cloud: Cloud,
    *,
    notify: Notify | None = None,
    now: datetime | None = None,
) -> Result:
    """Act on what core.run_watchdog found. Returns the round's result, with what was done."""
    now = now or datetime.now(UTC)
    if watch.state in ("stopped", "never_ran") or control.read(STOP) is not None:
        return watch
    lease = read_lease(data)
    raw = data.read(LADDER)
    try:
        state: dict[str, Any] = json.loads(raw or b"{}")
        recent = [t for t in state.get("recoveries", []) if now - _iso(t) < timedelta(hours=24)]
    except (ValueError, TypeError, AttributeError):
        state, recent = {}, []  # a damaged record must not stop the recovery
    detail = dict(watch.detail) | {"active": lease.active}
    actions: list[str] = []

    def save() -> None:
        state["recoveries"] = recent
        data.write(LADDER, json.dumps(state, sort_keys=True, indent=2).encode())

    def push(key: str, title: str, body: str) -> None:
        last = (state.get("pushed") or {}).get(key)
        if notify is None or (last and now - _iso(last) < REPEAT_PUSH):
            return
        try:
            notify(title, body)
        except Exception as exc:  # noqa: BLE001 - a failed push must not stop the ladder
            detail["push_error"] = f"{type(exc).__name__}: {exc}"[:200]
            return
        state.setdefault("pushed", {})[key] = now.isoformat()

    def start(body: str, *, recovery: bool) -> bool:
        if recovery:
            recent.append(now.isoformat())
        ok = cloud.run_job(body)
        actions.append(f"started {body}" if ok else f"could not start {body}")
        return ok

    # 1. A paused primary schedule is an off switch, like STOP. Unknown (its region may be the
    # one that is down) is not paused.
    if cloud.schedule_paused() is True:
        return Result("paused", 0, detail | {"note": "the daily schedule is paused; doing nothing"})

    if watch.state == "alive":
        if lease.active == "standby":
            age = timedelta(hours=float(watch.detail.get("age_hours", 0)))
            if age >= STANDBY_EVERY and len(recent) < MAX_RECOVERIES:
                start("standby", recovery=False)
            moved = _iso(lease.since) if lease.since else now
            if now - moved >= FAILBACK_AFTER and cloud.job_ready("primary"):
                if state.get("primary_ok_since"):
                    write_lease(data, "primary", now, "primary region answered twice in a row")
                    state.pop("primary_ok_since", None)
                    state.pop("retried_at", None)
                    state.pop("moved_at", None)
                    actions.append("handed the lease back to primary")
                    detail["active"] = "primary"
                    push(
                        "home",
                        "Avatar: back in its home region",
                        "The primary region answers again, so the scout runs there from its "
                        "next scheduled run. The standby's work is already in the library.",
                    )
                    (state.get("pushed") or {}).pop("moved", None)
                else:
                    state["primary_ok_since"] = now.isoformat()
            else:
                state.pop("primary_ok_since", None)
        save()
        return Result("alive", 0, detail | {"actions": actions})

    # Dead.
    last_hb = watch.detail.get("last_heartbeat")

    def since_hb(key: str) -> bool:
        t = state.get(key)
        if not t:
            return False
        return not last_hb or _iso(str(t)) > _iso(str(last_hb))

    body = lease.active
    if len(recent) >= MAX_RECOVERIES:
        actions.append("recovery budget for today used; safe mode only")
    elif not since_hb("retried_at"):
        state["retried_at"] = now.isoformat()
        if start(body, recovery=True):
            push(
                f"retry-{body}",
                "Avatar: the scout missed its run",
                f"No heartbeat for {detail.get('age_hours')} hours. I started the {body} body "
                "once. If it is still dead next round, I move it to the other region.",
            )
        else:  # its region would not even take the request: move now
            body = _move(data, lease, now, actions, detail)
            state["moved_at"] = now.isoformat()
            if start(body, recovery=True):
                push("moved", *_moved_text(body))
    elif not since_hb("moved_at"):
        body = _move(data, lease, now, actions, detail)
        state["moved_at"] = now.isoformat()
        if start(body, recovery=True):
            push("moved", *_moved_text(body))
    else:
        actions.append("both bodies tried; safe mode only")

    if actions and actions[-1].endswith("safe mode only"):
        push(
            "both",
            "Avatar: both bodies are down",
            "The scout has no heartbeat and restarting it did not help, in either region. The "
            "safe-mode body keeps capturing new items so nothing is lost; the diagnosis is in "
            "lifeboat/ in the library bucket. Nothing else will be tried until tomorrow.",
        )
    save()
    # Still non-zero: a dead scout fails this job, so the managed alert fires as well.
    return Result("dead", 1, detail | {"actions": actions})


def _move(
    data: Store, lease: Lease, now: datetime, actions: list[str], detail: dict[str, Any]
) -> str:
    target = other(lease.active)
    write_lease(data, target, now, f"{lease.active} did not come back")
    actions.append(f"moved the lease to {target}")
    detail["active"] = target
    return target


def _moved_text(body: str) -> tuple[str, str]:
    return (
        f"Avatar: moved to its {body} region",
        f"The scout did not come back where it was, so I started its {body} body in the other "
        "region, from the same library. It moves back by itself once the home region answers. "
        "Nothing for you to do.",
    )
