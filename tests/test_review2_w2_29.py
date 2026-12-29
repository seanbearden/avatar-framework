"""Watcher recovery and the delivery account at time boundaries."""

import json
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest

from research_scout import flow, outside
from research_scout.library import Library

NOW = datetime(2026, 12, 20, 12, tzinfo=UTC)
ROUND = timedelta(hours=6)


class Bucket:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def read(self, name: str) -> bytes | None:
        return self.objects.get(name)

    def write(self, name: str, data: bytes) -> None:
        self.objects[name] = data

    def list(self, prefix: str) -> list[str]:
        return sorted(name for name in self.objects if name.startswith(prefix))

    def delete(self, name: str) -> None:
        self.objects.pop(name, None)


def readable_google() -> Mock:
    google = Mock(spec=outside.Google)
    google.stop_set.return_value = False
    google.heartbeat.return_value = None
    return google


def test_refused_ecs_start_must_not_finish_the_move() -> None:
    pytest.importorskip("boto3")  # optional in the public copy
    store = Bucket()
    store.write("replicas/manifests/a.json", b'{"created":"2026-12-16T00:00:00Z"}')
    scheduler = Mock()
    scheduler.get_schedule.return_value = {
        "State": "ENABLED",
        "Target": {
            "Arn": "cluster",
            "EcsParameters": {
                "TaskDefinitionArn": "body",
                "NetworkConfiguration": {"awsvpcConfiguration": {"Subnets": ["s1"]}},
            },
        },
    }
    ecs = Mock()
    ecs.run_task.side_effect = [
        {"tasks": [], "failures": [{"reason": "capacity"}]},
        {"tasks": [{}]},
    ]
    body = outside.AwsSchedule("avatar-body", "us-west-2", scheduler, ecs)
    google = readable_google()
    with pytest.raises(RuntimeError, match="no task"):
        outside.watch(store, body, google, now=NOW)
    assert outside.watch(store, body, google, now=NOW + ROUND).state == "moved_to_aws"
    outside.watch(store, body, google, now=NOW + 2 * ROUND)
    assert ecs.run_task.call_count == 2


def test_missing_export_is_not_copied_as_empty_and_skipped_forever() -> None:
    key = "live/export/finds.jsonl"

    class VanishingBucket(Bucket):
        vanished = False

        def read(self, name: str) -> bytes | None:
            if name == key and not self.vanished:
                self.delete(key)
                self.vanished = True
            return super().read(name)

    store = VanishingBucket()
    google, body = readable_google(), Mock(spec=outside.AwsBody)
    store.write(key, b"{}\n")
    with pytest.raises(FileNotFoundError):
        outside.watch(store, body, google, now=NOW)
    google.put_lifeboat.assert_not_called()
    store.write(key, b"{}\n")
    outside.watch(store, body, google, now=NOW + ROUND)
    google.put_lifeboat.assert_called_once_with("finds.jsonl", b"{}\n")


def passing_drill() -> Bucket:
    store = Bucket()
    store.write(outside.DRILL_READY, b"{}")
    store.write(outside.DRILL_RESULTS + "20261220T120000Z.json", b'{"ok":true}')
    return store


def test_failed_recovery_push_is_not_forgotten_on_the_next_round() -> None:
    store = passing_drill()
    store.write(outside.STATE, b'{"drill":{"told":"previous.json"}}')
    notify = Mock(side_effect=[ConnectionError(), None])
    for n in range(3):
        outside.watch(store, Mock(spec=outside.AwsBody), None, now=NOW + n * ROUND, notify=notify)
    assert notify.call_count == 2
    assert notify.call_args.args[0] == "Avatar: the restore test passes again"


def test_result_in_the_start_second_is_not_reported_missing() -> None:
    store = passing_drill()
    started = NOW + timedelta(microseconds=1)
    store.write(outside.STATE, json.dumps({"drill": {"started": started.isoformat()}}).encode())
    result = outside.watch(store, Mock(spec=outside.AwsBody), None, now=NOW + ROUND)
    assert result.exit_code == 0
    assert result.detail["drill"]["ok"] is True


def test_late_old_report_does_not_evict_a_newer_run() -> None:
    runs = [flow.report_of({}, NOW + n * ROUND) for n in range(flow.MAX_REPORTS)]
    account = flow.add_report(json.dumps(runs), flow.report_of({}, NOW - ROUND))
    assert json.loads(account) == runs


def test_future_report_does_not_trigger_or_explain_yesterdays_silence() -> None:
    lib = Library(":memory:")
    flow.watch(lib, NOW - flow.WEEK)
    future = flow.report_of({"why": "quiet hours"}, NOW + ROUND)
    flow.remember_reports(lib, json.dumps([future]))
    assert not flow.silence(lib, NOW, expected=False).flags
    assert "quiet hours" not in "\n".join(flow.lines(lib, NOW))
