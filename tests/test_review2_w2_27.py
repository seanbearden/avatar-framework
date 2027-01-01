"""Second review: review citations, historical price data and saved library copies."""

import sqlite3
from pathlib import Path
from unittest.mock import Mock

import pytest
from test_chart_backtest import CFG, H, bars_file, stock

from research_scout import chart_backtest as cb
from research_scout import mirror, review_agent
from research_scout.charts import WARMUP


def test_replay_does_not_learn_of_a_delisting_the_day_after_the_last_close() -> None:
    i = WARMUP
    failed = stock("A", [100.0] * (i + 1) + [80.0, 90.0])
    live = stock("B", [100.0] * (i + 2 * H))
    pattern = "golden_cross"
    signals = {"A": [(i, pattern)], "B": [(i + 3, pattern), (i + 15, pattern)]}
    _, early, later = cb.replay([failed, live], signals, CFG)
    assert early.p_model == early.p_base
    assert later.p_model < later.p_base


def test_duplicate_ticker_cannot_serve_as_its_own_benchmark() -> None:
    a = stock("A", [100.0] * (WARMUP + H))
    with pytest.raises(cb.PriceError):
        cb.backtest([a, a], CFG, 0)


def test_benchmark_does_not_include_a_price_move_after_the_trade_ends() -> None:
    i = WARMUP
    a = stock("A", [100.0] * (i + H + 2))
    b = stock("B", [100.0] * (i + H + 2))
    late = stock("C", [100.0] * (i + H) + [200.0])
    # C misses the second day of the trade. It doubles the day after A and B exit.
    late.series.dates = a.series.dates[: i + 2] + a.series.dates[i + 3 :]
    signals = {"A": [(i, "golden_cross")], "B": [], "C": []}
    (trade,) = cb.trades([a, b, late], signals, H)
    assert trade.excess == 0


def test_bars_reject_impossible_calendar_dates(tmp_path: Path) -> None:
    with pytest.raises(cb.PriceError):
        cb.read_bars(bars_file(tmp_path, ["A,2025-02-29,1,1,1,1,1"]))


def test_invalid_tradable_flag_does_not_silently_exclude_a_stock(tmp_path: Path) -> None:
    with pytest.raises(cb.PriceError):
        cb.read_bars(bars_file(tmp_path, ["A,2025-02-28,1,1,1,1,2"]))


def test_review_does_not_cite_a_partial_match_on_a_changed_line() -> None:
    assert review_agent.locate("return 1\nreturn 10", "return 1", frozenset({2})) == 1
    assert review_agent.locate("return 10", "return 1", frozenset()) == 0


def test_listing_a_dot_folder_does_not_show_its_non_dot_namesake() -> None:
    tree = review_agent.Tree(files={".config/a": "", "config/b": ""})
    assert tree.listing(".config") == "a"
    assert tree.listing(".") == ".config/\nconfig/"


def test_mirror_reads_the_literal_library_filename_including_hash(tmp_path: Path) -> None:
    path = tmp_path / "library#2.sqlite"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE feedback AS SELECT 1 AS id")
    db.close()
    assert mirror.mirror(path, Mock(), "p.d")["rows"]["feedback"] == 1


def test_out_of_range_utc_time_becomes_null_instead_of_losing_the_table() -> None:
    assert mirror._timestamp("0001-01-01T00:00:00+01:00") is None
