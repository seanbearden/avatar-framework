"""The chart scout: pattern detection without lookahead, the estimate, the ledger, scoring, the
once-a-day rhythm and the one-push cap. No network: prices are synthetic."""

from __future__ import annotations

import math
import random
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from research_scout import caps, charts
from research_scout.charts import (
    ChartsConfig,
    Detector,
    Series,
    estimate,
    load_charts_config,
    run_charts,
    score,
)
from research_scout.library import Library

REPO = Path(__file__).resolve().parents[1]
MORNING = datetime(2026, 12, 21, 11, 0, tzinfo=UTC)  # Monday 6 AM ET


@pytest.fixture
def lib(tmp_path: Path) -> Library:
    return Library(tmp_path / "lib.sqlite")


def business_days(n: int, end: date = date(2026, 12, 18)) -> list[str]:
    out, d = [], end
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d -= timedelta(days=1)
    return out[::-1]


def bars_from(closes: list[float], spread: float = 0.005) -> list[dict[str, object]]:
    days = business_days(len(closes))
    return [
        {"date": d, "close": c, "high": c * (1 + spread), "low": c * (1 - spread)}
        for d, c in zip(days, closes, strict=True)
    ]


def walk(n: int, seed: int, drift: float = 0.0003, vol: float = 0.015) -> list[float]:
    rnd = random.Random(seed)
    x, out = 100.0, []
    for _ in range(n):
        x *= math.exp(drift + vol * rnd.gauss(0, 1))
        out.append(x)
    return out


def cfg(**kw: object) -> ChartsConfig:
    return ChartsConfig(enabled=True, symbols=["AAA", "BBB", "CCC"], **kw)


@pytest.mark.skipif(not (REPO / "config").exists(), reason="reads config/, which is private")
def test_repo_config_loads_and_respects_the_symbol_cap() -> None:
    c = load_charts_config(REPO / "config" / "charts.yaml")
    assert c.enabled is False  # the deploy switches it on once the key exists
    assert 0 < len(c.symbols) <= caps.CHARTS_MAX_SYMBOLS


def test_caps_are_pinned() -> None:
    assert caps.CHARTS_MAX_SYMBOLS == 45  # Tiingo free plan: 50 requests an hour
    assert caps.CHARTS_MAX_PUSHES_PER_DAY == 1


def test_too_many_symbols_is_refused() -> None:
    with pytest.raises(ValidationError):
        ChartsConfig(symbols=[f"S{i}" for i in range(caps.CHARTS_MAX_SYMBOLS + 1)])
    with pytest.raises(ValidationError):
        ChartsConfig(symbols=["AAPL", "aapl"])


def test_no_order_code() -> None:
    """Paper only: the module must not grow a way to trade."""
    src = (REPO / "src" / "research_scout" / "charts.py").read_text().lower()
    for word in (
        "place_order",
        "submit_order",
        "alpaca",
        "ib_insync",
        "robinhood",
        "/orders",
        "buy(",
        "sell(",
    ):
        assert word not in src


def test_detection_never_looks_ahead() -> None:
    """What the detector says about day i is the same whether or not later bars exist."""
    closes = walk(700, seed=3, vol=0.025)
    full = Series.from_bars("AAA", bars_from(closes))
    c = cfg()
    d_full = Detector(full, c)
    seen = 0
    for cut in range(charts.WARMUP + 5, 700, 37):
        part = Series.from_bars("AAA", bars_from(closes[: cut + 1]))
        # bars_from dates the last bar on the same day, so align by position only
        d_part = Detector(part, c)
        assert d_part.at(cut) == d_full.at(cut)
        seen += len(d_full.at(cut))
    assert any(d_full.signals(699))  # the walk does produce patterns somewhere


def test_golden_cross_found_on_its_day() -> None:
    closes = [100 - 0.1 * i for i in range(300)] + [70 + 0.8 * i for i in range(120)]
    s = Series.from_bars("AAA", bars_from(closes))
    d = Detector(s, cfg())
    hits = [i for i, p in d.signals(len(s) - 1) if p == "golden_cross"]
    assert len(hits) == 1
    i = hits[0]
    assert d.sma50[i] > d.sma200[i] and d.sma50[i - 1] <= d.sma200[i - 1]


def test_double_bottom_breaks_its_neckline() -> None:
    base = [100.0] * 260
    dip = [100 - i for i in range(1, 16)] + [85 + i for i in range(1, 16)]  # 85 low, back to 100
    up = [100 + 0.5 * i for i in range(1, 20)]  # top of the middle bounce ~109.5
    mid = [109.5 - i * 1.5 for i in range(1, 17)]  # back down to ~85.5
    rise = [85.5 + i * 2 for i in range(1, 15)]  # through 109.5
    closes = base + dip + up + mid + rise
    s = Series.from_bars("AAA", bars_from(closes, spread=0.001))
    d = Detector(s, cfg(pivot_order=3))
    found = {p for _, p in d.signals(len(s) - 1)}
    assert "double_bottom" in found


def test_estimate_is_the_base_rate_without_history() -> None:
    """With no past signals of a pattern the model forecast is the symbol's base rate."""
    closes = [100 - 0.1 * i for i in range(300)] + [70 + 0.8 * i for i in range(55)]
    c = ChartsConfig(enabled=True, symbols=["AAA"])
    s = Series.from_bars("AAA", bars_from(closes))
    d = Detector(s, c)
    last = len(s) - 1
    if not d.at(last):
        pytest.skip("synthetic series did not complete a pattern on its last bar")
    sigs, record = estimate([s], {"AAA": d}, c)
    for g in sigs:
        if record[g.pattern][1] == 0:
            assert g.p_model == pytest.approx(g.p_base, abs=1e-4)


def test_shrinkage_moves_with_the_record() -> None:
    c = cfg(prior_strength=10)
    series = [
        Series.from_bars(sym, bars_from(walk(760, seed=k, vol=0.03)))
        for k, sym in enumerate(c.symbols)
    ]
    dets = {s.symbol: Detector(s, c) for s in series}
    _, record = estimate(series, dets, c)
    assert sum(n for _, n in record.values()) > 0
    for u, n in record.values():
        assert 0 <= u <= n


class FakeFeed:
    def __init__(self, closes: dict[str, list[float]], upto: int) -> None:
        self.closes, self.upto, self.calls = closes, upto, 0

    def __call__(self, symbol: str, start: date) -> list[dict[str, object]]:
        self.calls += 1
        if symbol == "BAD":
            raise RuntimeError("404")
        bars = bars_from(self.closes[symbol])
        return bars[: self.upto]


def test_one_pass_a_day_logs_scores_and_pushes_once(lib: Library) -> None:
    c = ChartsConfig(enabled=True, symbols=["AAA", "BBB", "CCC", "BAD"], horizon_days=5)
    closes = {s: walk(800, seed=10 + k, vol=0.03) for k, s in enumerate(["AAA", "BBB", "CCC"])}
    # Walk forward bar by bar, one "day" per bar, so signals get logged and later settled.
    pushes = 0
    logged = 0
    for k, upto in enumerate(range(700, 800)):
        feed = FakeFeed(closes, upto)
        now = MORNING + timedelta(days=k)
        out = run_charts(lib, c, fetch=feed, now=now)
        assert out["summary"]["ran"]
        assert "BAD" in out["summary"]["failed"]
        logged += out["summary"]["signals"]
        pushes += out["push"] is not None
        # The same day again: nothing fetched, nothing pushed.
        again = run_charts(lib, c, fetch=feed, now=now + timedelta(minutes=30))
        assert not again["summary"]["ran"] and again["push"] is None
    assert logged > 0
    assert 0 < pushes <= 100  # at most one a day
    sc = score(lib)
    assert sc is not None and sc.n > 0
    assert set(sc.brier) == {"model", "base", "lore"}
    assert all(0 <= v <= 1 for v in sc.brier.values())
    report = out["files"]["charts/report.md"]
    assert "Base rate (baseline)" in report and charts.NOTICE in report


def test_no_push_before_morning_and_without_a_key(lib: Library) -> None:
    c = ChartsConfig(enabled=True, symbols=["AAA"], horizon_days=5)
    early = datetime(2026, 12, 21, 8, 0, tzinfo=UTC)  # 3 AM ET
    feed = FakeFeed({"AAA": walk(800, seed=1)}, 800)
    assert not run_charts(lib, c, fetch=feed, now=early)["summary"]["ran"]
    assert feed.calls == 0
    out = run_charts(lib, c, fetch=None, now=MORNING)
    assert "error" in out["summary"] and out["push"] is None


def test_digest_lines() -> None:
    assert charts.digest_lines(None) == []
    assert charts.digest_lines({"ran": False}) == []
    lines = charts.digest_lines(
        {"ran": True, "signals": 2, "resolved": 1, "open": 5, "top": ["SPY x"], "verdict": "v"}
    )
    assert lines[0] == "## Chart scout (paper)" and "- SPY x" in lines
