"""The shared time and bucket helpers: the edges every caller leans on."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest

from research_scout.blobs import read_json, stop_switch
from research_scout.clock import day_and_month, day_start, parse_ts, utc_iso, week_span


class Bucket:
    def __init__(self, objects: dict[str, bytes], *, down: bool = False) -> None:
        self.objects, self.down = objects, down

    def put(self, name: str, data: bytes, *, if_absent: bool = False) -> bool:
        self.objects[name] = data
        return True

    def get(self, name: str) -> bytes | None:
        if self.down:
            raise ConnectionError("no bucket")
        return self.objects.get(name)

    def delete(self, name: str) -> None:
        self.objects.pop(name, None)

    def list(self, prefix: str) -> list[str]:
        return sorted(n for n in self.objects if n.startswith(prefix))


def test_a_stored_time_is_utc_and_reads_back_as_itself() -> None:
    t = datetime(2026, 12, 24, 4, 0, tzinfo=timezone(timedelta(hours=-8)))
    assert utc_iso(t) == "2026-12-24T12:00:00+00:00"
    assert parse_ts(utc_iso(t)) == t


@pytest.mark.parametrize("ts", ["2026-12-24T12:00:00Z", "2026-12-24T12:00:00"])
def test_a_z_and_no_offset_both_mean_utc(ts: str) -> None:
    assert parse_ts(ts) == datetime(2026, 12, 24, 12, tzinfo=UTC)


@pytest.mark.parametrize("ts", [None, "", "soon", 7])
def test_what_is_not_a_time_is_none(ts: object) -> None:
    assert parse_ts(ts) is None


def test_the_day_and_the_month_start_at_midnight_eastern() -> None:
    now = datetime(2026, 12, 1, 4, 30, tzinfo=UTC)  # still November 30 in New York
    assert utc_iso(day_start(now)) == "2026-11-30T05:00:00+00:00"
    day, month = day_and_month(now)
    # The month began before the clocks went back, so its midnight is an hour earlier in UTC.
    assert day == day_start(now) and utc_iso(month) == "2026-11-01T04:00:00+00:00"


def test_a_week_in_words() -> None:
    assert week_span("2026-12-21") == "Mon Dec 21 to Sun Dec 27"


def test_an_object_that_is_missing_or_not_json_reads_as_none() -> None:
    blobs = Bucket({"a": b'{"x": 1}', "b": b"{"})
    assert read_json(blobs, "a") == {"x": 1}
    assert read_json(blobs, "b") is None and read_json(blobs, "c") is None


def test_the_stop_switch_is_read_each_time_and_counts_as_set_when_unreadable() -> None:
    flags = Bucket({})
    stopped = stop_switch(flags)
    assert not stopped()
    flags.put("STOP", b"")  # an empty object is a set switch
    assert stopped()
    assert stop_switch(Bucket({}, down=True))()
