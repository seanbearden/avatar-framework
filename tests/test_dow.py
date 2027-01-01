"""Dow theory's four rules (dow.py), each on a path drawn for it."""

from __future__ import annotations

from research_scout.dow import DOWN, NONE, UP, dow, trend


def test_the_trend_turns_up_past_the_last_high_after_a_higher_low() -> None:
    # low 100, high 110, low 104, then 109 is still below the high and 111 is past it
    path = [105, 100, 110, 104, 109, 111]
    assert trend(path) == [NONE] * 5 + [UP]


def test_it_turns_down_the_other_way_round() -> None:
    assert trend([95, 105, 110, 100, 106, 101, 99]) == [NONE] * 6 + [DOWN]


def test_moves_under_three_percent_are_no_swings() -> None:
    assert set(trend([100, 102, 100.5, 102.5, 101, 103, 101.5])) == {NONE}


def test_a_lower_low_alone_does_not_turn_it() -> None:
    up = [105, 100, 110, 104, 111, 120]
    # down through 104 from a higher high: rule 3 asks for a lower high first
    assert trend([*up, 103])[-1] == UP
    assert trend([*up, 103, 112, 102])[-1] == DOWN


def test_no_day_reads_a_later_one() -> None:
    path = [105, 100, 110, 104, 111, 120, 103, 112, 102, 108, 101, 115]
    whole = trend(path)
    assert all(trend(path[: i + 1])[-1] == whole[i] for i in range(len(path)))


def test_the_main_trend_waits_for_both_averages() -> None:
    days = [f"2026-01-{d:02d}" for d in range(1, 8)]
    first = dict(zip(days, [105, 100, 110, 104, 111, 112, 113], strict=True))
    second = dict(zip(days, [105, 100, 110, 104, 109, 109, 111], strict=True))
    second["2026-01-09"] = 120.0  # a day only one has is left out
    got = dow(first, second)
    assert [s.main for s in got] == [NONE] * 6 + [UP]
    assert got[-1].since == "2026-01-07" and got[-1].confirmed and not got[-2].confirmed
    assert dow({}, second) == []
