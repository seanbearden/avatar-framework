"""The chart scout: pattern detection without lookahead, the estimate, the ledger, scoring, the
once-a-day rhythm and the one-push cap. No network: prices are synthetic."""

from __future__ import annotations

import math
import random
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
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
from research_scout.trading_days import trading_day

REPO = Path(__file__).resolve().parents[1]
MORNING = datetime(2026, 12, 21, 11, 0, tzinfo=UTC)  # Monday 6 AM ET


@pytest.fixture
def lib(tmp_path: Path) -> Library:
    return Library(tmp_path / "lib.sqlite")


def business_days(n: int, end: date = date(2026, 12, 18)) -> list[str]:
    out, d = [], end
    while len(out) < n:
        if trading_day(d):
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


def test_a_day_without_any_prices_is_not_over(lib: Library) -> None:
    """Every request had failed, and the day was marked as done: no second try, and a digest that
    read like a quiet day."""
    c = ChartsConfig(enabled=True, symbols=["AAA", "BBB"], horizon_days=5)

    def down(symbol: str, start: date) -> list[dict[str, object]]:
        raise RuntimeError("503 from https://prices.test/?token=s3cret")

    out = run_charts(lib, c, fetch=down, now=MORNING)
    said = out["summary"]["error"]
    assert "no prices for any symbol" in said and "s3cret" not in said
    assert "failed" in "".join(charts.digest_lines(out["summary"])) and out["files"] == {}
    feed = FakeFeed({s: walk(800, seed=k) for k, s in enumerate(["AAA", "BBB"])}, 800)
    later = run_charts(lib, c, fetch=feed, now=MORNING + timedelta(hours=2))
    assert later["summary"]["ran"] and later["summary"]["fetched"] == 2


def test_digest_lines() -> None:
    assert charts.digest_lines(None) == []
    assert charts.digest_lines({"ran": False}) == []
    lines = charts.digest_lines(
        {"ran": True, "signals": 2, "resolved": 1, "open": 5, "top": ["SPY x"], "verdict": "v"}
    )
    assert lines[0] == "## Chart scout (paper)" and "- SPY x" in lines


# ---- each pattern on its own bar, and near misses ----------------------------------------------


def path(*points: tuple[int, float]) -> Series:
    """260 quiet days at 100, then straight lines: (days to get there, close)."""
    closes = [100.0] * 260
    for days, to in points:
        start = closes[-1]
        closes += [start + (to - start) * k / days for k in range(1, days + 1)]
    return Series.from_bars("AAA", bars_from(closes, spread=0.0))


def flipped(s: Series) -> Series:
    """The same picture upside down: every bullish pattern becomes its bearish twin."""
    up = [200 - c for c in s.close]
    return Series(s.symbol, s.dates, up, [200 - x for x in s.low], [200 - x for x in s.high])


def when(s: Series, pattern: str) -> list[int]:
    return [i - 259 for i, p in Detector(s, cfg()).signals(len(s) - 1) if p == pattern]


DOUBLE = ((10, 90.0), (10, 100.0), (10, 90.0), (15, 105.0))
SHOULDERS = ((10, 90.0), (10, 100.0), (10, 80.0), (10, 100.0), (10, 90.0), (15, 105.0))


def test_a_double_bottom_and_a_double_top_complete_at_the_neck() -> None:
    s = path(*DOUBLE)
    assert when(s, "double_bottom") == [41] and when(flipped(s), "double_top") == [41]
    assert when(s, "double_top") == [] and when(flipped(s), "double_bottom") == []


@pytest.mark.parametrize(
    "points",
    [
        ((10, 90.0), (10, 100.0), (10, 86.0), (15, 105.0)),  # the bottoms are not about equal
        ((10, 90.0), (10, 92.0), (10, 90.0), (15, 105.0)),  # hardly a bounce between them
        ((10, 90.0), (50, 100.0), (50, 90.0), (15, 105.0)),  # too far apart
        ((10, 90.0), (3, 100.0), (6, 90.0), (15, 105.0)),  # too close together
        ((10, 90.0), (10, 100.0), (10, 90.0), (35, 98.0), (3, 105.0)),  # too long ago
    ],
)
def test_what_only_looks_like_a_double(points: tuple[tuple[int, float], ...]) -> None:
    s = path(*points)
    assert when(s, "double_bottom") == [] and when(flipped(s), "double_top") == []


def test_head_and_shoulders_complete_at_the_neck_either_way_up() -> None:
    s = path(*SHOULDERS)
    assert when(s, "inverse_head_shoulders") == [61]
    assert when(flipped(s), "head_shoulders") == [61]
    assert when(s, "head_shoulders") == [] and when(flipped(s), "inverse_head_shoulders") == []


@pytest.mark.parametrize(
    "points",
    [
        # the head does not stand clear of the shoulders
        ((10, 90.0), (10, 100.0), (10, 89.0), (10, 100.0), (10, 90.0), (15, 105.0)),
        # one shoulder is much higher than the other
        ((10, 90.0), (10, 100.0), (10, 75.0), (10, 100.0), (10, 82.0), (15, 105.0)),
        # more than 120 days from shoulder to shoulder
        ((10, 90.0), (35, 100.0), (35, 80.0), (35, 100.0), (35, 90.0), (15, 105.0)),
        # the right shoulder is more than 30 days old
        ((10, 90.0), (10, 100.0), (10, 80.0), (10, 100.0), (10, 90.0), (35, 98.0), (3, 105.0)),
    ],
)
def test_what_only_looks_like_head_and_shoulders(points: tuple[tuple[int, float], ...]) -> None:
    s = path(*points)
    assert when(s, "inverse_head_shoulders") == []
    assert when(flipped(s), "head_shoulders") == []


def test_the_neck_is_the_nearer_of_the_two_bounces() -> None:
    s = path((10, 90.0), (10, 96.0), (10, 80.0), (10, 100.0), (10, 90.0), (15, 105.0))
    assert when(s, "inverse_head_shoulders") == [57]  # the first close over 96
    assert when(flipped(s), "head_shoulders") == [57]


def test_a_year_high_a_year_low_and_the_crosses_come_once_on_their_day() -> None:
    s = path((5, 105.0))
    assert when(s, "breakout_52w") == [1] and when(s, "golden_cross") == [1]
    assert when(s, "breakdown_52w") == [] and when(s, "death_cross") == []
    low = flipped(s)
    assert when(low, "breakdown_52w") == [1] and when(low, "death_cross") == [1]
    assert when(low, "breakout_52w") == [] and when(low, "golden_cross") == []


# ---- what is fetched, settled, scored and told -------------------------------------------------


def test_the_price_answer_is_read_as_adjusted_bars_and_anything_else_is_an_error() -> None:
    row = {"date": "2026-12-18T00:00:00Z", "adjClose": 10, "adjHigh": 11, "adjLow": 9, "close": 99}
    answers = [
        httpx.Response(200, json=[row, row | {"adjClose": None}]),
        httpx.Response(200, json={"detail": "x"}),
        httpx.Response(429, json=[]),
    ]
    asked: list[httpx.Request] = []

    def answer(req: httpx.Request) -> httpx.Response:
        asked.append(req)
        return answers[len(asked) - 1]

    fetch = charts.tiingo_fetcher(httpx.Client(transport=httpx.MockTransport(answer)), "tok")
    want = [{"date": "2026-12-18", "close": 10.0, "high": 11.0, "low": 9.0}]
    assert fetch("AAA", date(2024, 1, 2)) == want
    assert "tok" not in str(asked[0].url) and asked[0].url.params["startDate"] == "2024-01-02"
    with pytest.raises(ValueError, match="unexpected answer"):
        fetch("AAA", date(2024, 1, 2))
    with pytest.raises(httpx.HTTPStatusError):
        fetch("AAA", date(2024, 1, 2))
    for bad in ("A B", "ABCDEFGHIJK", "../x"):
        with pytest.raises(ValidationError, match="not a ticker"):
            ChartsConfig(symbols=[bad])


def test_a_signal_is_logged_settled_on_its_day_and_told_once(lib: Library) -> None:
    c = ChartsConfig(enabled=True, symbols=["AAA", "NEW"], horizon_days=5)
    bars = bars_from([100.0] * 300 + [103.0, 104.0, 105.0, 106.0, 107.0, 90.0])
    starts: list[date] = []

    def feed(upto: int) -> charts.Fetch:
        def fetch(symbol: str, start: date) -> list[dict[str, object]]:
            starts.append(start)
            return bars[:upto] if symbol == "AAA" else bars[:50]  # NEW has no history yet

        return fetch

    out = run_charts(lib, c, fetch=feed(301), now=MORNING)
    assert starts[0] == date(2026, 12, 21) - timedelta(days=c.history_days)
    assert out["summary"]["failed"] == ["NEW"] and out["summary"]["signals"] == 2
    assert out["push"] is not None and out["push"][0] == "Chart scout: 2 paper signal(s)"
    brief = out["files"]["charts/briefs/2026-12-21.md"]
    assert f"| AAA | breakout_52w | {bars[300]['date']} |" in brief
    told = "\n".join(charts.digest_lines(out["summary"]))
    assert "- 2 new signal(s), 0 settled, 2 open." in told and "- No data for: NEW" in told
    # asked again by hand on the same day: nothing new, and no second push even if there were
    again = run_charts(lib, c, fetch=feed(301), now=MORNING, force=True)
    assert again["summary"]["signals"] == 0 and again["push"] is None
    assert "No pattern completed" in again["files"]["charts/briefs/2026-12-21.md"]
    lib.set_cursor(charts.CURSOR_BAR, "")
    with lib.db:
        lib.db.execute("DELETE FROM chart_forecasts")
    third = run_charts(lib, c, fetch=feed(301), now=MORNING, force=True)
    assert third["summary"]["signals"] == 2 and third["push"] is None
    # four days later it is still open, on the fifth it is settled at that day's close
    early = run_charts(lib, c, fetch=feed(305), now=MORNING + timedelta(days=4))
    assert early["summary"]["resolved"] == 0
    done = run_charts(lib, c, fetch=feed(306), now=MORNING + timedelta(days=5))
    assert done["summary"]["resolved"] >= 2
    first = lib.db.execute(
        "SELECT outcome, close0, close_h FROM chart_forecasts WHERE bar_date = ?",
        (bars[300]["date"],),
    ).fetchall()
    assert {tuple(r) for r in first} == {(0, 103.0, 90.0)}


def test_a_forecast_of_a_symbol_without_prices_stays_open(lib: Library) -> None:
    signal = charts.Signal("GONE", "2026-12-01", "golden_cross", "bullish", 1, 0.6, 0.5, 0.6, 0, 0)
    assert charts.log_signals(lib, [signal], cfg(), MORNING) == 1
    s = path((5, 105.0))
    assert charts.resolve(lib, {"AAA": s}, MORNING) == 0
    assert charts.resolve(lib, {"GONE": Series("GONE", [], [], [], [])}, MORNING) == 0


def test_the_score_is_worked_out_by_hand(lib: Library) -> None:
    rows = [
        ("AAA", "2026-01-05", "golden_cross", 0.7, 0.5, 0.6, 1),
        ("BBB", "2026-01-05", "death_cross", 0.4, 0.5, 0.4, 1),
        ("AAA", "2026-01-06", "golden_cross", 0.7, 0.5, 0.6, 0),
    ]
    for sym, day, pattern, model, base, lore, up in rows:
        g = charts.Signal(sym, day, pattern, "bullish", 1.0, model, base, lore, 0, 0)
        charts.log_signals(lib, [g], cfg(), MORNING)
        with lib.db:
            lib.db.execute(
                "UPDATE chart_forecasts SET outcome = ? WHERE symbol = ? AND bar_date = ?",
                (up, sym, day),
            )
    sc = score(lib)
    assert sc is not None and (sc.n, sc.days) == (3, 2)
    assert sc.brier["model"] == pytest.approx((0.09 + 0.36 + 0.49) / 3)
    assert sc.brier["base"] == pytest.approx(0.25)
    assert sc.skill == pytest.approx(1 - (0.94 / 3) / 0.25)
    # by day: (-0.16 + 0.11) / 2 = -0.025, and 0.24
    assert sc.diff_mean == pytest.approx(0.1075)
    assert sc.diff_se == pytest.approx(0.1325)
    assert [(b[0], b[1], b[3]) for b in sc.reliability] == [
        ("0.40-0.45", 1, 1),
        ("0.60-1.00", 2, 0.5),
    ]
    assert sc.by_pattern["golden_cross"] == (2, pytest.approx(0.29), pytest.approx(0.25))
    assert sc.by_pattern["death_cross"][0] == 1


@pytest.mark.parametrize(
    ("shown", "se", "says"),
    [
        (1.0, 0.35, "beat the base rate (skill"),
        (-1.0, 0.35, "do worse than"),
        (0.6, 0.35, "No evidence"),
        (-0.6, 0.35, "No evidence"),
        (3.0, 0.36, "Too early to judge: 900 scored, 98% of what a fair verdict needs"),
        (9.0, 4.0, "Too early to judge: 900 scored, under 1% of"),
    ],
)
def test_the_verdict_needs_enough_forecasts_and_two_standard_errors(
    shown: float, se: float, says: str
) -> None:
    brier = {"model": 0.2, "base": 0.25, "lore": 0.3}
    sc = charts.Score(900, 20, brier, 0.2, 0.0, 0.01, [], {}, shown, se)
    assert says in charts.verdict(sc)


# ---- what waits, what counts as evidence, the Dow's trend (2027-01-01) ---------------------------


def signal(symbol: str, day: str, model: float = 0.6) -> charts.Signal:
    return charts.Signal(symbol, day, "golden_cross", "bullish", 1.0, model, 0.5, 0.6, 0, 0)


def test_a_bar_for_christmas_makes_no_forecast_and_an_old_one_is_left_out(lib: Library) -> None:
    """Tiingo sent a bar for 2026-12-25 and later took it back: the forecast dated that day could
    never settle, and it was counted as open for good."""
    days = business_days(300, date(2026, 12, 24))
    bars = [{"date": d, "close": 100.0, "high": 100.5, "low": 99.5} for d in days]
    ghost = {"date": "2026-12-25", "close": 103.0, "high": 103.5, "low": 102.5}
    c = ChartsConfig(enabled=True, symbols=["AAA"])
    now = datetime(2026, 12, 26, 11, tzinfo=UTC)
    out = run_charts(lib, c, fetch=lambda *_: [*bars, ghost], now=now)
    assert out["summary"]["latest_bar"] == "2026-12-24" and out["summary"]["signals"] == 0
    charts.log_signals(lib, [signal("AAA", "2026-12-25"), signal("AAA", "2026-12-23")], c, now)
    w = charts.waiting(lib, "2026-12-31")
    assert (w.open, w.void, w.next_day, w.overdue) == (1, 1, "2027-01-25", [])
    assert w.line() == ("Waiting to be scored: 1. The next one settles at the close on Mon Jan 25.")
    late = charts.waiting(lib, "2027-01-25")
    assert late.overdue == ["AAA"] and "Overdue, no price: AAA" in late.line()


def test_the_message_says_what_waits_and_when(lib: Library) -> None:
    bars = bars_from([100.0] * 300 + [103.0])
    c = ChartsConfig(enabled=True, symbols=["AAA"])
    out = run_charts(lib, c, fetch=lambda *_: bars, now=MORNING)
    said = out["push"][1]
    assert "chance it is higher in 20 trading days, usually" in said
    assert "Waiting to be scored: 2. The next one settles at the close on Wed Jan 20." in said
    assert "Nothing scored yet." in said
    brief = out["files"]["charts/briefs/2026-12-21.md"]
    for text in (
        brief,
        out["files"]["charts/report.md"],
        "\n".join(charts.digest_lines(out["summary"])),
    ):
        assert "The next one settles at the close on Wed Jan 20." in text


def test_old_symbols_and_the_averages_are_fetched_but_not_searched(lib: Library) -> None:
    c = ChartsConfig(
        enabled=True, symbols=["AAA"], averages={"industrial": "DIA", "transport": "IYT"}
    )
    charts.log_signals(lib, [signal("OLD", "2026-12-17")], c, MORNING)
    bars, asked = bars_from([100.0] * 300 + [103.0]), []

    def fetch(symbol: str, start: date) -> list[dict[str, object]]:
        asked.append(symbol)
        return bars

    run_charts(lib, c, fetch=fetch, now=MORNING)
    assert asked == ["AAA", "DIA", "IYT", "OLD"]
    made = lib.db.execute("SELECT DISTINCT symbol FROM chart_forecasts ORDER BY 1").fetchall()
    assert [r[0] for r in made] == ["AAA", "OLD"]


def test_the_share_of_the_lift_counts_shared_moves_once() -> None:
    row = ("2026-01-05", "AAA", 20, 0.1, 0.5, 1)
    share, se = charts.lift_shown([row])
    assert share == pytest.approx(0.5 / 0.1) and se == pytest.approx(0.5 / 0.1)
    # the same stock on the same day is the same evidence twice
    assert charts.lift_shown([row, row])[1] == pytest.approx(se)
    # another stock that day adds a little, and the same stock 20 trading days on is new evidence
    other = ("2026-01-05", "BBB", 20, 0.1, 0.5, 1)
    assert charts.lift_shown([row, other])[1] == pytest.approx(se * math.sqrt(1.2 / 2))
    later = ("2026-02-03", "AAA", 20, 0.1, 0.5, 0)
    share, se2 = charts.lift_shown([later, row])
    assert share == 0 and se2 == pytest.approx(se / math.sqrt(2))
    half = ("2026-01-20", "AAA", 20, 0.1, 0.5, 0)  # 10 trading days on: half the window is shared
    assert charts.lift_shown([row, half])[1] == pytest.approx(se * math.sqrt(1.5 / 2))
    assert charts.lift_shown([("2026-01-05", "AAA", 20, 0.0, 0.5, 1)]) == (0.0, math.inf)


def test_thirty_forecasts_are_a_sliver_of_the_evidence(lib: Library) -> None:
    for k, day in enumerate(business_days(30)):
        charts.log_signals(lib, [signal(f"S{k}", day, 0.53)], cfg(), MORNING)
    lib.db.execute("UPDATE chart_forecasts SET outcome = 1")
    sc = score(lib)
    assert sc is not None and sc.shown > 1 and charts.evidence(sc) < 0.05
    assert charts.standing(sc) == "early"


def test_the_trend_line_says_when_the_averages_disagree() -> None:
    assert charts.dow_line(None) == ""
    both = charts.DowState("2026-12-31", -1, -1, -1, "2026-11-17")
    assert charts.dow_line(both) == (
        "Main trend by Dow theory: down since Nov 17, 2026, and both averages agree."
    )
    split = charts.DowState("2026-12-31", 1, -1, -1, "2026-11-17")
    assert "not confirmed now (Industrials up, Transports down)" in charts.dow_line(split)
    assert "not set yet" in charts.dow_line(charts.DowState("2026-12-31", 1, 0, 0, ""))
