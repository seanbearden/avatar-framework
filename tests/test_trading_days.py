"""The exchange's holiday rules against what it published and against days it did or didn't trade."""

from __future__ import annotations

from datetime import date

import pytest

from research_scout.trading_days import days_after, holidays, trading_day

# NYSE Group, December 2026: holidays of 2027, 2028 and 2029.
PUBLISHED = {
    2027: "01-01 01-18 02-15 03-26 05-31 06-18 07-05 09-06 11-25 12-24",
    2028: "01-17 02-21 04-14 05-29 06-19 07-04 09-04 11-23 12-25",
    2029: "01-01 01-15 02-19 03-30 05-28 06-19 07-04 09-03 11-22 12-25",
}


@pytest.mark.parametrize("year", PUBLISHED)
def test_the_rules_give_the_published_holidays(year: int) -> None:
    assert sorted(f"{d:%m-%d}" for d in holidays(year)) == PUBLISHED[year].split()


def test_days_known_to_be_open_or_closed() -> None:
    for shut in ("2026-12-25", "2027-01-01", "2026-12-26", "2025-01-09", "2021-12-24"):
        assert not trading_day(date.fromisoformat(shut))
    # Juneteenth was no holiday before 2022; a New Year's Day on a Saturday is not made up for
    for open_ in ("2026-12-24", "2021-06-18", "2021-12-31", "2027-12-31"):
        assert trading_day(date.fromisoformat(open_))


def test_twenty_trading_days_pass_over_the_holidays() -> None:
    assert days_after(date(2026, 12, 23), 20) == date(2027, 1, 25)
    assert days_after(date(2026, 12, 31), 20) == date(2027, 2, 1)
    assert days_after(date(2026, 12, 25), 1) == date(2026, 12, 28)
