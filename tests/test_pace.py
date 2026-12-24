"""A lane with nothing for the owner in two weeks runs once a week (pace.py)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from research_scout import pace
from research_scout.library import Library

DAY0 = datetime(2026, 12, 26, 11, 0, tzinfo=UTC)  # a Saturday, 6 AM Eastern


@pytest.fixture
def lib(tmp_path: Path) -> Library:
    return Library(tmp_path / "l.sqlite")


def ran_on(lib: Library, lane: str, days: range) -> list[int]:
    return [d for d in days if not pace.resting(lib, lane, DAY0 + timedelta(days=d))]


def test_a_silent_lane_slows_to_fridays_after_two_weeks(lib: Library) -> None:
    assert ran_on(lib, "funding", range(28)) == [*range(14), 20, 27]
    assert "nothing for the owner since 2026-12-26" in pace.resting(
        lib, "funding", DAY0 + timedelta(days=28)
    )


def test_a_lane_that_brings_something_is_back_at_once(lib: Library) -> None:
    ran_on(lib, "funding", range(21))
    friday = DAY0 + timedelta(days=20)
    pace.ran(lib, "funding", {"push": None}, friday)
    assert pace.resting(lib, "funding", friday + timedelta(days=1))
    pace.ran(lib, "funding", {"push": ("Funding: 1 thing for you", "x")}, friday)
    assert ran_on(lib, "funding", range(21, 36)) == [*range(21, 35)] + []


def test_measurements_are_never_paced(lib: Library) -> None:
    for lane in ("lab", "charts", "skills", "depth"):
        assert ran_on(lib, lane, range(40)) == [*range(40)]
