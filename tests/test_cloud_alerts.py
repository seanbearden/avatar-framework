"""Google Cloud's alerts (docs/cloud-alerts.md): what reaches the owner, and what is left to wait."""

from __future__ import annotations

import base64
import json
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from research_scout import cloud_alerts as ca

NOW = datetime(2026, 12, 26, 20, 0, tzinfo=UTC)
VM = "spinsat-bench-20261225-011142"


class MemBlobs:
    def __init__(self) -> None:
        self.data: dict[str, bytes] = {}

    def put(self, name: str, data: bytes, *, if_absent: bool = False) -> bool:
        if if_absent and name in self.data:
            return False
        self.data[name] = data
        return True

    def get(self, name: str) -> bytes | None:
        return self.data.get(name)

    def delete(self, name: str) -> None:
        self.data.pop(name, None)

    def list(self, prefix: str) -> list[str]:
        return sorted(n for n in self.data if n.startswith(prefix))


def idle(vm: str = VM, zone: str = "us-central1-a", state: str = "open") -> dict[str, Any]:
    """The alert the owner was emailed, as Cloud Monitoring publishes it (schema 1.2)."""
    return {
        "version": "1.2",
        "incident": {
            "incident_id": "0.abc",
            "state": state,
            "policy_name": "SpinSAT: Benchmark VM Idle (no heartbeat for 15min)",
            "resource": {
                "type": "gce_instance",
                "labels": {"instance_id": vm, "project_id": "spinsat", "zone": zone},
            },
            "metric": {
                "type": "custom.googleapis.com/spinsat/benchmark_active",
                "labels": {"instance_name": vm},
            },
            "summary": "benchmark_active is absent",
        },
    }


class Google:
    """Pub/Sub and Compute Engine: a message is handed over until it is acknowledged."""

    def __init__(self, *bodies: Any, vm: str | int = 404, age: timedelta = timedelta(0)) -> None:
        self.waiting = {
            f"ack{i}": {
                "messageId": str(100 + i),
                "publishTime": (NOW - age).isoformat().replace("+00:00", "Z"),
                "data": base64.b64encode(
                    b if isinstance(b, bytes) else json.dumps(b).encode()
                ).decode(),
            }
            for i, b in enumerate(bodies)
        }
        self.vm = vm
        self.pull_status = 200
        self.looked: list[str] = []
        self.ack_fails = False

    def __call__(self, r: httpx.Request) -> httpx.Response:
        assert r.headers["authorization"] == "Bearer t"
        assert r.headers["x-goog-user-project"] == "spinsat"
        if r.url.path == f"/v1/{ca.SUBSCRIPTION}:pull":
            rows = [{"ackId": k, "message": m} for k, m in self.waiting.items()]
            return httpx.Response(self.pull_status, json={"receivedMessages": rows} if rows else {})
        if r.url.path.endswith(":acknowledge"):
            if self.ack_fails:
                return httpx.Response(503)
            for k in json.loads(r.content)["ackIds"]:
                self.waiting.pop(k)
            return httpx.Response(200, json={})
        self.looked.append(r.url.path)
        if isinstance(self.vm, int):
            return httpx.Response(self.vm, json={})
        return httpx.Response(200, json={"status": self.vm})


def look(google: Google, blobs: MemBlobs | None = None) -> tuple[dict[str, Any], list[Any]]:
    told: list[Any] = []
    cloud = ca.Cloud("t", httpx.Client(transport=httpx.MockTransport(google)))
    out = ca.look(cloud, blobs or MemBlobs(), lambda t, b: told.append((t, b)), NOW)
    return out, told


def test_a_machine_that_is_gone_is_no_news() -> None:
    google = Google(idle())
    out, told = look(google)
    assert told == [] and out["quiet"] == 1 and not out["errors"]
    assert google.looked == [f"/compute/v1/projects/spinsat/zones/us-central1-a/instances/{VM}"]
    assert not google.waiting


@pytest.mark.parametrize("status", sorted(ca.STOPPED))
def test_a_stopped_machine_is_told_for_its_disk(status: str) -> None:
    _, told = look(Google(idle(), vm=status))
    assert len(told) == 1 and "disk" in told[0][1] and VM in told[0][1]


def test_a_running_machine_waits_for_the_auto_stop_and_is_then_told_once() -> None:
    young = Google(idle(), vm="RUNNING", age=timedelta(minutes=2))
    out, told = look(young)
    assert told == [] and out["waiting"] == 1 and young.waiting

    old, blobs = Google(idle(), vm="RUNNING", age=timedelta(minutes=12)), MemBlobs()
    old.ack_fails = True  # told, but Google hands it over again
    cloud = ca.Cloud("t", httpx.Client(transport=httpx.MockTransport(old)))
    said: list[Any] = []
    with pytest.raises(httpx.HTTPStatusError):
        ca.look(cloud, blobs, lambda t, b: said.append((t, b)), NOW)
    old.ack_fails = False
    ca.look(cloud, blobs, lambda t, b: said.append((t, b)), NOW)
    assert len(said) == 1 and "RUNNING" in said[0][1] and not old.waiting


def test_a_look_that_fails_waits_and_is_then_told() -> None:
    out, told = look(Google(idle(), vm=503, age=timedelta(minutes=1)))
    assert told == [] and out["waiting"] == 1
    _, told = look(Google(idle(), vm=503, age=timedelta(minutes=11)))
    assert "could not check" in told[0][1] and "503" in told[0][1]


def test_a_finished_benchmark_and_any_other_alert_are_told() -> None:
    done = {
        "type": "benchmark_completion",
        "instance_name": VM,
        "status": "PARTIAL",
        "total_instances": 50,
        "solved": 40,
    }
    other = {"incident": {"state": "open", "policy_name": "SQL disk full", "summary": "92% used"}}
    out, told = look(Google(done, other))
    assert out["told"] == 2
    assert told[0][1].startswith("40 of 50") and "ended early" in told[0][1]
    assert told[1] == ("Google Cloud alert: SQL disk full", "92% used")


def test_closed_alerts_and_noise_are_dropped() -> None:
    google = Google(idle(state="closed"), b"not json", [1], {"incident": "x"})
    out, told = look(google)
    assert told == [] and out["quiet"] == 4 and not google.waiting


@pytest.mark.parametrize(
    "alert", [idle(vm="spinsat-bench-1/../../x"), idle(zone="../../../evil"), idle(vm="other-vm")]
)
def test_a_name_that_does_not_fit_never_reaches_a_request(alert: dict[str, Any]) -> None:
    google = Google(alert)
    _, told = look(google)
    assert google.looked == [] and len(told) == 1


def test_a_push_that_failed_is_tried_again() -> None:
    google, blobs = Google(idle(), vm="STOPPED"), MemBlobs()
    cloud = ca.Cloud("t", httpx.Client(transport=httpx.MockTransport(google)))

    def broken(title: str, body: str) -> None:
        raise RuntimeError("refused")

    assert ca.look(cloud, blobs, broken, NOW)["errors"] and google.waiting
    assert look(google, blobs)[1] and not google.waiting


def test_not_set_up_is_quiet_until_it_has_worked() -> None:
    google, blobs = Google(), MemBlobs()
    google.pull_status = 403
    assert look(google, blobs)[0]["skipped"] and not look(google, blobs)[0]["errors"]
    google.pull_status = 200
    look(google, blobs)
    google.pull_status = 403
    assert look(google, blobs)[0]["errors"]


def test_nothing_waiting_holds_the_call_open() -> None:
    def slow(r: httpx.Request) -> httpx.Response:
        assert r.extensions["timeout"]["read"] <= 5  # the job pays for the wait
        raise httpx.ReadTimeout("nothing yet")

    cloud = ca.Cloud("t", httpx.Client(transport=httpx.MockTransport(slow)))
    out = ca.look(cloud, MemBlobs(), lambda t, b: None, NOW)
    assert not out["errors"]
