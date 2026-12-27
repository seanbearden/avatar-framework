"""Google Cloud's own alerts, told by the avatar instead of by email (docs/cloud-alerts.md).

Cloud Monitoring in the owner's `spinsat` project publishes its alerts to a Pub/Sub topic. This reads
the avatar's own subscription to that topic, once in every pass of the mail job, so there is no
public address to forge and nothing is lost while the avatar is down: the subscription keeps a
message until it is acknowledged, for up to a week.

It does not pass every alert on. "No heartbeat for 15 minutes" fires after every benchmark, also one
that ended well and whose machine is already deleted. So for a benchmark machine it asks Compute
Engine first, and the owner hears about it only when something is left:

- the machine is gone: nothing is said;
- it is stopped: one line, because its disk still costs money and may hold results;
- it still runs after the auto-stop in that project had its chance: that is said plainly.

A finished benchmark is one line with its score. Any other alert on the topic is passed on in its
own words, so a new alert needs only that topic as its notification channel.

The text of an alert is data: no model reads it, and what goes into a request to Google is checked
first. This account can read one subscription and look at a machine; it cannot stop or delete one.
"""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from .blobs import Blobs
from .errtext import error_text, plain

PROJECT = "spinsat"
SUBSCRIPTION = f"projects/{PROJECT}/subscriptions/avatar-alerts"
MAX_MESSAGES = 50  # one pass; what is left waits for the next one
# With nothing waiting, Google holds the call open, and the job pays for every second of that (live,
# its runs average over Cloud Run's one-minute minimum). A message handed over as this gives up comes
# again at the next pass.
PULL_TIMEOUT = httpx.Timeout(15.0, read=5.0)
# How long a machine that still runs, or could not be looked up, is given before the owner hears. The
# project's own auto-stop acts on the same alert.
PATIENCE = timedelta(minutes=10)

TOLD_PREFIX = "cloud-alerts/told/"  # one marker per message, so none is told twice
READY = "cloud-alerts/ready"  # written once the subscription has answered
STOPPED = frozenset({"TERMINATED", "STOPPED", "SUSPENDED"})
GONE = "GONE"

_VM = re.compile(r"[a-z][a-z0-9-]{0,62}")
_ZONE = re.compile(r"[a-z]+-[a-z]+\d+-[a-z]")


class NotSetUp(RuntimeError):
    """The subscription does not exist, or this account may not read it."""


@dataclass(frozen=True)
class Message:
    ack_id: str
    id: str
    at: datetime | None
    body: Any  # the JSON it carried, or None


def _when(text: Any) -> datetime | None:
    try:
        at = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None
    return at if at.tzinfo else at.replace(tzinfo=UTC)


class Cloud:
    """The three calls this makes, signed in as the job's own account. Quota and enabled APIs are
    those of the alerting project (`x-goog-user-project`), so the avatar's needs neither."""

    def __init__(self, token: str, client: httpx.Client | None = None) -> None:
        self._http = client or httpx.Client(timeout=15.0)
        self._headers = {"Authorization": f"Bearer {token}", "x-goog-user-project": PROJECT}

    def pull(self) -> list[Message]:
        try:
            resp = self._http.post(
                f"https://pubsub.googleapis.com/v1/{SUBSCRIPTION}:pull",
                headers=self._headers,
                json={"maxMessages": MAX_MESSAGES},
                timeout=PULL_TIMEOUT,
            )
        except httpx.ReadTimeout:
            return []  # with nothing waiting, Google holds the call open
        if resp.status_code in (403, 404):
            raise NotSetUp(f"the subscription answered {resp.status_code}")
        resp.raise_for_status()
        out = []
        for row in resp.json().get("receivedMessages") or []:
            m = row.get("message") or {}
            try:
                body = json.loads(base64.b64decode(m.get("data") or ""))
            except ValueError:
                body = None
            out.append(
                Message(row["ackId"], str(m.get("messageId")), _when(m.get("publishTime")), body)
            )
        return out

    def ack(self, ack_ids: list[str]) -> None:
        self._http.post(
            f"https://pubsub.googleapis.com/v1/{SUBSCRIPTION}:acknowledge",
            headers=self._headers,
            json={"ackIds": ack_ids},
        ).raise_for_status()

    def status(self, zone: str, vm: str) -> str:
        """Compute Engine's word for the machine's state, or GONE."""
        resp = self._http.get(
            f"https://compute.googleapis.com/compute/v1/projects/{PROJECT}/zones/{zone}/instances/{vm}",
            headers=self._headers,
            params={"fields": "status"},
        )
        if resp.status_code == 404:
            return GONE
        resp.raise_for_status()
        return str(resp.json().get("status") or "unknown")


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _machine(incident: dict[str, Any]) -> tuple[str, str] | None:
    """The zone and name of the benchmark machine an alert is about, if it is about one."""
    labels = _dict(_dict(incident.get("resource")).get("labels"))
    vm = str(_dict(_dict(incident.get("metric")).get("labels")).get("instance_name") or "")
    zone = str(labels.get("zone") or "")
    if labels.get("project_id", PROJECT) != PROJECT or not vm.startswith("spinsat-bench-"):
        return None
    return (zone, vm) if _VM.fullmatch(vm) and _ZONE.fullmatch(zone) else None


WAIT = "wait"


def notice(
    message: Message, status: Callable[[str, str], str], now: datetime
) -> tuple[str, str] | str | None:
    """What the owner is told: a title and a text, None for nothing, or WAIT to look again next pass."""
    body = _dict(message.body)
    if body.get("type") == "benchmark_completion":
        score = (
            f"{plain(str(body.get('solved')), 12)} of {plain(str(body.get('total_instances')), 12)}"
        )
        partial = " It ended early, so some results are missing." * (
            body.get("status") != "SUCCESS"
        )
        return "SpinSAT benchmark finished", (
            f"{score} instances solved on {plain(str(body.get('instance_name')), 70)}.{partial}"
        )
    incident = _dict(body.get("incident"))
    if incident.get("state") != "open":
        return None  # an alert that closed, or something that is not an alert
    machine = _machine(incident)
    if machine is None:
        name = plain(str(incident.get("policy_name") or "an alert"), 120)
        said = plain(str(incident.get("summary") or "It gave no details."), 600)
        return f"Google Cloud alert: {name}", said
    zone, vm = machine
    try:
        state, trouble = status(zone, vm), ""
    except Exception as exc:  # noqa: BLE001 - told below, once it has lasted
        state, trouble = "", error_text(exc, 120)
    if state == GONE:
        return None
    if state in STOPPED:
        return "A SpinSAT machine stopped and was not deleted", (
            f"{vm} went quiet and is now stopped. It no longer costs compute time. Its disk still "
            "costs a little, and may hold results that were not collected."
        )
    if message.at is not None and now - message.at < PATIENCE:
        return WAIT
    if trouble:
        return "A SpinSAT machine went quiet", (
            f"{vm} stopped reporting, and I could not check whether it still runs ({trouble})."
        )
    return "A SpinSAT machine may be running for nothing", (
        f"{vm} stopped reporting and the automatic stop did not end it. Google says: "
        f"{plain(state, 30)}. It costs money while it runs, though it may still be working: the "
        "reports come from the computer that started it."
    )


def look(
    cloud: Cloud, blobs: Blobs, push: Callable[[str, str], None], now: datetime
) -> dict[str, Any]:
    """One pass over the waiting alerts. A message is acknowledged once it is dealt with; one that
    must wait is not, so Google hands it over again."""
    out: dict[str, Any] = {"told": 0, "quiet": 0, "waiting": 0, "errors": []}
    try:
        messages = cloud.pull()
    except NotSetUp as exc:
        if blobs.get(READY) is None:
            return out | {"skipped": "not set up yet"}
        out["errors"].append(str(exc))  # it worked before
        return out
    if blobs.get(READY) is None:
        blobs.put(READY, now.isoformat().encode())
    done: list[str] = []
    for m in messages:
        mark = TOLD_PREFIX + re.sub(r"[^\w-]", "", m.id)[:64]
        try:
            said = notice(m, cloud.status, now)
            if said == WAIT:
                out["waiting"] += 1
                continue
            if said is None:
                out["quiet"] += 1
            elif blobs.put(mark, b"", if_absent=True):
                try:
                    push(*said)
                except Exception:
                    blobs.delete(mark)
                    raise
                out["told"] += 1
            done.append(m.ack_id)
        except Exception as exc:  # noqa: BLE001 - one bad message never stops the rest
            out["errors"].append(error_text(exc, 160))
    if done:
        cloud.ack(done)
    return out


def look_from_job(blobs: Blobs, push: Callable[[str, str], None], now: datetime) -> dict[str, Any]:
    """`look` for the mail job: whatever goes wrong costs this look and nothing else."""
    try:
        import google.auth
        import google.auth.transport.requests

        creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        creds.refresh(google.auth.transport.requests.Request())
        return look(Cloud(creds.token), blobs, push, now)
    except Exception as exc:  # noqa: BLE001
        return {"errors": [error_text(exc, 160)]}
