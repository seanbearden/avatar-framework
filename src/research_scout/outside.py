"""The watcher outside Google: decides when the avatar moves to AWS, and when it comes back.

It runs on GitHub's computers (.github/workflows/survival.yml, every six hours), so it is up when
all of Google Cloud is not. It signs in to AWS and, when it can, to Google, without stored keys.

Each run:

* **the owner's switches first.** `control/STOP` in the AWS bucket (the workflow's `stop` button), or
  STOP in Google's control bucket when Google can be read: the AWS body is switched off and
  nothing moves. The last STOP reading from Google is kept, as `control/GCP_STOP` when set.
* **Is Google alive?** Its heartbeat, when Google can be read, and the newest encrypted copy of the
  library in the AWS bucket, which the scout writes there after every saved run. Either one at
  most 36 hours old: alive.
* **Move** only when both are over 60 hours old (Google's own ladder has had a day to retry and
  change region), a copy exists to restore from, and Google was read within 30 days and said
  STOP was not set. Without that reading it will not move: it cannot tell "down" from "stopped".
* **Come back** as soon as Google is alive again: the AWS schedule goes off, the lease goes back,
  and what the AWS body found is copied into Google's `lifeboat/` for the full scout to merge.

* **The restore test** (restore_drill.py). While the avatar is at home on Google, the watcher
  starts the test when the last one is 30 days old and reads what it left. A reported failure is
  tried once more before the owner hears of it. No result after three hours is reported immediately.

It never deploys anything. It can turn one existing schedule on or off, start that one task and
the restore test's, and read and write two buckets.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

ALIVE = timedelta(hours=36)
DEAD = timedelta(hours=60)
STOP_READING = timedelta(days=30)
UNREADABLE_ALARM = timedelta(days=2)
REPEAT_PUSH = timedelta(hours=24)
STATE = "watch/state.json"
LEASE = "live/body/lease.json"

# The restore test. infra/aws writes DRILL_READY once its task exists: how to start it.
DRILL_READY = "drill/READY"
DRILL_RESULTS = "drill/results/"
DRILL_EVERY = timedelta(days=30)
DRILL_WAIT = timedelta(hours=3)  # the task is killed after 15 minutes; rounds are six hours apart
DRILL_RETRY = timedelta(days=7)  # while it keeps failing: once a week, and the owner hears each time

Notify = Callable[[str, str], None]
StartDrill = Callable[[dict[str, Any]], bool]


class Blobs(Protocol):
    def read(self, name: str) -> bytes | None: ...
    def write(self, name: str, data: bytes) -> None: ...
    def list(self, prefix: str) -> list[str]: ...
    def delete(self, name: str) -> None: ...


class AwsBody(Protocol):
    def set_schedule(self, enabled: bool) -> None: ...
    def run_now(self) -> bool: ...


class Google(Protocol):
    """Raises on any failure to read: unreadable is not the same as absent."""

    def stop_set(self) -> bool: ...
    def heartbeat(self) -> bytes | None: ...
    def put_lifeboat(self, name: str, data: bytes) -> None: ...


@dataclass
class Outcome:
    state: str
    exit_code: int = 0
    actions: list[str] = field(default_factory=list)
    detail: dict[str, Any] = field(default_factory=dict)


def _iso(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def newest_copy_age(s3: Blobs, now: datetime) -> timedelta | None:
    keys = [k for k in s3.list("replicas/manifests/") if k.endswith(".json")]
    if not keys:
        return None
    return now - _iso(json.loads(s3.read(keys[-1]) or b"{}")["created"])


def watch(
    s3: Blobs,
    body: AwsBody,
    google: Google | None,
    *,
    notify: Notify | None = None,
    now: datetime | None = None,
    action: str = "check",
    start_drill: StartDrill | None = None,
) -> Outcome:
    now = now or datetime.now(UTC)
    state: dict[str, Any] = json.loads(s3.read(STATE) or b"{}")
    out = Outcome("ok")

    def save() -> None:
        s3.write(STATE, json.dumps(state, indent=2, sort_keys=True).encode())

    def push(key: str, title: str, text: str) -> None:
        last = state.get("pushed", {}).get(key)
        if notify is None or (last and now - _iso(last) < REPEAT_PUSH):
            return
        try:
            notify(title, text)
            state.setdefault("pushed", {})[key] = now.isoformat()
        except Exception as exc:  # noqa: BLE001
            out.detail["push_error"] = f"{type(exc).__name__}: {exc}"[:200]

    def lease(active: str, why: str) -> None:
        s3.write(
            LEASE, json.dumps({"active": active, "since": now.isoformat(), "why": why}).encode()
        )

    def go_home(why: str) -> None:
        body.set_schedule(False)
        state.pop("starting", None)
        if current == "aws":
            lease("primary", why)
            out.actions.append(f"AWS body off, lease back to Google: {why}")

    def start_body() -> None:
        """When Amazon refuses here, the round ends in an error, and the next one comes back to
        it by `starting`. The lease alone would leave the body off, with nobody told."""
        body.set_schedule(True)
        started = body.run_now()
        del state["starting"]
        out.actions.append("AWS schedule on" + (", started" if started else ""))
        push(
            "moved",
            "Avatar: moved to AWS",
            "Nothing from Google Cloud for 60 hours, so the avatar now runs on AWS from "
            "its last encrypted copy. It comes back by itself when Google answers.",
        )
        out.state, out.exit_code = "moved_to_aws", 1  # a failed run gets GitHub to email too

    # the owner's own buttons in the workflow.
    if action == "stop":
        s3.write("control/STOP", b"")
        out.actions.append("STOP set outside Google")
    elif action == "resume":
        s3.delete("control/STOP")
        out.actions.append("STOP outside Google removed")

    current = json.loads(s3.read(LEASE) or b"{}").get("active", "primary")
    out.detail["active"] = current

    # What Google says, if it can be read.
    hb_age: timedelta | None = None
    try:
        if google is None:
            raise RuntimeError("no Google sign-in")
        stopped = google.stop_set()
        state["gcp_stop"] = {"stop": stopped, "at": now.isoformat()}
        if stopped:
            s3.write("control/GCP_STOP", b"")
        else:
            s3.delete("control/GCP_STOP")
        raw = google.heartbeat()
        if raw is not None:
            hb_age = now - _iso(json.loads(raw)["ts"])
        readable = True
    except Exception as exc:  # noqa: BLE001 - unreadable is a fact to weigh, not a crash
        readable = False
        out.detail["google"] = f"unreadable: {type(exc).__name__}: {exc}"[:200]

    # 1. Stopped beats everything, a copy that cannot be read too.
    if s3.read("control/STOP") is not None or (state.get("gcp_stop") or {}).get("stop"):
        go_home("stopped")
        out.state = "stopped"
        save()
        return out

    copy_age = newest_copy_age(s3, now)
    out.detail |= {
        "heartbeat_hours": None if hb_age is None else round(hb_age.total_seconds() / 3600, 1),
        "copy_hours": None if copy_age is None else round(copy_age.total_seconds() / 3600, 1),
    }
    ages = [a for a in (hb_age, copy_age) if a is not None]
    alive = any(a <= ALIVE for a in ages)
    dead = bool(ages) and all(a > DEAD for a in ages)

    if readable:
        state["read_at"] = now.isoformat()
    elif state.get("read_at") and now - _iso(state["read_at"]) > UNREADABLE_ALARM and alive:
        # Google is fine (fresh copies) but this watcher cannot read it: a sign-in problem.
        push(
            "unreadable",
            "Avatar watcher: cannot read Google Cloud",
            "The avatar is fine, but the outside watcher has not been able to read Google for "
            "two days, so it could not move the avatar to AWS if it had to.",
        )
        out.exit_code = 1

    if current == "aws":
        if alive:
            go_home("Google is alive again")
            push(
                "home",
                "Avatar: back on Google Cloud",
                "Google answers again, so the AWS "
                "body is off. What it found while away is merged on the next run.",
            )
        elif state.get("starting"):
            start_body()
        else:
            aws_hb = s3.read("live/heartbeat.json")
            aws_age = now - _iso(json.loads(aws_hb)["ts"]) if aws_hb else None
            out.detail["aws_heartbeat_hours"] = (
                None if aws_age is None else round(aws_age.total_seconds() / 3600, 1)
            )
            moved = state.get("moved_at")
            if (aws_age is None or aws_age > ALIVE) and moved and now - _iso(moved) > ALIVE:
                push(
                    "aws-dead",
                    "Avatar: the AWS body is not running either",
                    "Google is down and the body on AWS has not saved a run in 36 hours.",
                )
                out.state, out.exit_code = "aws_dead", 1
            else:
                out.state = "on_aws"
    elif dead:
        seen = state.get("gcp_stop")
        if not seen or seen.get("stop") or now - _iso(seen["at"]) > STOP_READING:
            push(
                "unsure",
                "Avatar: Google looks down, and I am not moving it",
                "I cannot confirm you did not stop it on purpose (no recent reading of STOP).",
            )
            out.state, out.exit_code = "dead_not_moved", 1
        elif copy_age is None:
            out.state, out.exit_code = "dead_no_copy", 1
        else:
            state["moved_at"], state["starting"] = now.isoformat(), True
            save()  # before the lease: from there on, the next round has to finish the move
            lease("aws", "Google silent for 60 hours")
            out.actions.append("lease to AWS")
            start_body()

    # The restore test, only while the avatar is at home: away, the AWS body restores for real.
    if current != "aws" and out.state == "ok":
        try:
            check_drill(s3, state, now, start_drill, notify, out)
        except Exception as exc:  # noqa: BLE001 - the test never stops the watcher
            out.detail["drill"] = f"not checked: {type(exc).__name__}"

    # What the AWS body found, into Google's lifeboat once Google can take it.
    try:
        if readable and google is not None:
            copied = set(state.get("copied", []))
            for key in s3.list("live/export/"):
                if key.endswith(".jsonl") and key not in copied:
                    data = s3.read(key)
                    if data is None:
                        raise FileNotFoundError(key)
                    google.put_lifeboat(key.rsplit("/", 1)[-1], data)
                    copied.add(key)
                    state["copied"] = sorted(copied)
                    out.actions.append(f"copied {key} to Google")
    finally:  # what was told and started this round is not told or started again
        save()
    return out


# ---- the restore test ------------------------------------------------------------------------


def _drill_time(key: str) -> datetime:
    stamp = key.rsplit("/", 1)[-1].removesuffix(".json")
    return datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)


def check_drill(
    s3: Blobs,
    state: dict[str, Any],
    now: datetime,
    start: StartDrill | None,
    notify: Notify | None,
    out: Outcome,
) -> None:
    """Start the restore test when one is due, and tell the owner when one has failed.

    `state["drill"]` holds `started` (when a test was last started), `retry` (that start followed
    a failure) and `told` (the failure the owner was last told of). A passing test says nothing, unless
    it follows a failure he was told of."""
    if DRILL_READY not in s3.list(DRILL_READY):
        out.detail["drill"] = "not set up"
        return
    spec: dict[str, Any] = json.loads(s3.read(DRILL_READY) or b"{}")
    d: dict[str, Any] = state.setdefault("drill", {})
    keys = [k for k in s3.list(DRILL_RESULTS) if k.endswith(".json")]
    at = _drill_time(keys[-1]) if keys else None
    started = _iso(d["started"]) if d.get("started") else None

    def begin(why: str, *, retry: bool) -> None:
        if start is None:
            return
        ok = start(spec)
        d.update(started=now.isoformat(), retry=retry, start_ok=ok)
        out.actions.append(f"restore test {'started' if ok else 'could not be started'}: {why}")

    def tell(event: str, text: str) -> None:
        if d.get("told") == event:
            return
        out.exit_code = 1  # a failed run gets GitHub to email too
        out.actions.append("restore test failed: told")
        try:
            if notify is not None:
                notify("Avatar: the restore test failed", text[:900])
        except Exception as exc:  # noqa: BLE001 - told again on the next round
            out.detail["push_error"] = f"{type(exc).__name__}: {exc}"[:200]
            return
        d["told"] = event

    rest = (
        " The live memory at Google was not touched. Until this passes, the copy at Amazon may "
        "not be usable if Google is lost."
    )
    # A test that was started and has left nothing.
    # Result filenames have only whole seconds; the watcher's start has microseconds.
    if started is not None and (at is None or at < started.replace(microsecond=0)):
        if now - started < DRILL_WAIT:
            out.detail["drill"] = "running"
            return
        how = "was started and left no result" if d.get("start_ok") else "could not be started"
        out.detail["drill"] = "no result"
        tell(
            f"silent:{d['started']}",
            f"The test that rebuilds the avatar's memory from its copy at Amazon {how}." + rest,
        )
        if now - started >= DRILL_RETRY:
            begin("weekly, while it fails", retry=True)
        return
    if at is None or not keys:
        out.detail["drill"] = "never run"
        begin("the first one", retry=False)
        return
    try:
        last: dict[str, Any] = json.loads(s3.read(keys[-1]) or b"{}")
    except ValueError:
        last = {"ok": False, "problems": ["its result cannot be read"]}
    age = now - at
    out.detail["drill"] = {
        "ok": bool(last.get("ok")),
        "days_ago": round(age.total_seconds() / 86400, 1),
    }
    if last.get("ok"):
        if d.get("told") and notify is not None:
            try:
                notify(
                    "Avatar: the restore test passes again",
                    "The avatar's memory was rebuilt from its copy at Amazon and checked.",
                )
            except Exception as exc:  # noqa: BLE001
                out.detail["push_error"] = f"{type(exc).__name__}: {exc}"[:200]
            else:
                del d["told"]
        d["retry"] = False
        if age >= DRILL_EVERY:
            begin("a month since the last", retry=False)
        return
    event = keys[-1].rsplit("/", 1)[-1]
    if d.get("told") == event:
        if age >= DRILL_RETRY:
            begin("weekly, while it fails", retry=True)
        return
    if start is not None and not d.get("retry"):
        begin("once more after a failure", retry=True)  # the owner hears only if this one fails too
        return
    why = "; ".join(str(p) for p in last.get("problems") or []) or "no reason was recorded"
    tell(
        event,
        "The test that rebuilds the avatar's memory from its copy at Amazon failed, and failed "
        f"again when it was run once more: {why}." + rest,
    )


def run_drill_task(spec: dict[str, Any], region: str, ecs: Any = None) -> bool:
    """Start the restore test's task, as infra/aws described it in DRILL_READY."""
    try:
        if ecs is None:
            import boto3

            ecs = boto3.client("ecs", region_name=region)
        r = ecs.run_task(
            cluster=spec["cluster"],
            taskDefinition=spec["task_definition"],
            launchType="FARGATE",
            count=1,
            networkConfiguration={
                "awsvpcConfiguration": {
                    "subnets": spec["subnets"],
                    "securityGroups": spec.get("security_groups", []),
                    "assignPublicIp": "ENABLED",
                }
            },
        )
    except Exception as exc:  # noqa: BLE001 - the next round says it left no result
        print(f"restore test not started: {type(exc).__name__}")
        return False
    return bool(r.get("tasks"))


# ---- the real clients ------------------------------------------------------------------------


class AwsSchedule:
    """The AWS body's EventBridge schedule (created disabled by infra/aws/) and its task."""

    def __init__(self, name: str, region: str, scheduler: Any = None, ecs: Any = None) -> None:
        import boto3

        self.name = name
        self._sch = scheduler or boto3.client("scheduler", region_name=region)
        self._ecs = ecs or boto3.client("ecs", region_name=region)

    def set_schedule(self, enabled: bool) -> None:
        s = self._sch.get_schedule(Name=self.name)
        want = "ENABLED" if enabled else "DISABLED"
        if s.get("State") == want:
            return
        keep = (
            "GroupName",
            "ScheduleExpression",
            "ScheduleExpressionTimezone",
            "FlexibleTimeWindow",
            "Target",
            "Description",
        )
        self._sch.update_schedule(Name=self.name, State=want, **{k: s[k] for k in keep if k in s})

    def run_now(self) -> bool:
        t = self._sch.get_schedule(Name=self.name)["Target"]
        p = t["EcsParameters"]
        vpc = p["NetworkConfiguration"]["awsvpcConfiguration"]
        try:
            r = self._ecs.run_task(
                cluster=t["Arn"],
                taskDefinition=p["TaskDefinitionArn"],
                launchType="FARGATE",
                count=1,
                networkConfiguration={
                    "awsvpcConfiguration": {
                        "subnets": vpc["Subnets"],
                        "securityGroups": vpc.get("SecurityGroups", []),
                        "assignPublicIp": vpc.get("AssignPublicIp", "ENABLED"),
                    }
                },
            )
        except Exception:  # noqa: BLE001
            return False
        if not r.get("tasks"):
            raise RuntimeError("ECS started no task for the AWS body")
        return True


class GoogleBuckets:
    def __init__(self, project: str) -> None:
        from google.cloud import storage

        c = storage.Client(project=project)
        self._lib = c.bucket(f"{project}-avatar-research-scout")
        self._ctl = c.bucket(f"{project}-avatar-control")

    def stop_set(self) -> bool:
        return self._ctl.get_blob("STOP") is not None

    def heartbeat(self) -> bytes | None:
        b = self._lib.get_blob("heartbeat.json")
        return None if b is None else bytes(b.download_as_bytes())

    def put_lifeboat(self, name: str, data: bytes) -> None:
        self._lib.blob(f"lifeboat/{name}").upload_from_string(data)
