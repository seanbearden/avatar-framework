"""The chart backtest: prices from Sharadar, no lookahead, delisted stocks counted, honest errors.
No network: prices are synthetic."""

from __future__ import annotations

import math
import random
from datetime import date, timedelta
from pathlib import Path

import httpx
import pytest

from research_scout import chart_backtest as cb
from research_scout.chart_backtest import (
    Mean,
    PriceError,
    Prices,
    backtest,
    holm,
    mean_by_day,
    parse_bars,
    replay,
    run_backtest,
    sharadar_prices,
    trades,
)
from research_scout.charts import WARMUP, ChartsConfig, Detector, Series, estimate

CFG = ChartsConfig()
H = CFG.horizon_days


def days(n: int) -> list[str]:
    out, d = [], date(2020, 1, 1)
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def stock(symbol: str, closes: list[float], opens: list[float] | None = None) -> Prices:
    s = Series(
        symbol, days(len(closes)), closes, [c * 1.005 for c in closes], [c * 0.995 for c in closes]
    )
    return Prices(s, opens or list(closes))


def walk(n: int, seed: int, vol: float = 0.02) -> list[float]:
    rnd, x, out = random.Random(seed), 100.0, []
    for _ in range(n):
        x *= math.exp(0.0002 + vol * rnd.gauss(0, 1))
        out.append(x)
    return out


def cut(p: Prices, n: int) -> Prices:
    s = p.series
    return Prices(Series(s.symbol, s.dates[:n], s.close[:n], s.high[:n], s.low[:n]), p.open[:n])


def signals_of(universe: list[Prices]) -> dict[str, list[tuple[int, str]]]:
    return {p.series.symbol: Detector(p.series, CFG).signals(len(p.series) - 1) for p in universe}


# ---- prices ------------------------------------------------------------------------------------

ROW = {"ticker": "AAA", "date": "2024-01-02", "open": "50", "high": "52", "low": "49"} | {
    "close": "51",
    "closeadj": "25.5",
}


def test_every_price_of_a_day_gets_the_same_adjustment() -> None:
    p = parse_bars("AAA", [ROW])
    assert (p.open, p.series.high, p.series.low, p.series.close) == ([25], [26], [24.5], [25.5])


@pytest.mark.parametrize(
    "rows",
    [
        [ROW, ROW],
        [ROW | {"ticker": "BBB"}],
        [ROW | {"open": ""}],
        [ROW | {"close": "0"}],
        [ROW | {"closeadj": "nan"}],
    ],
    ids=["a day twice", "another ticker", "no open", "a zero", "not a number"],
)
def test_bad_prices_stop_the_run(rows: list[dict[str, str]]) -> None:
    with pytest.raises(PriceError):
        parse_bars("AAA", rows)


def as_csv(rows: list[dict[str, str]]) -> str:
    return "\n".join([cb.FIELDS, *[",".join(r[k] for k in cb.FIELDS.split(",")) for r in rows]])


def test_a_long_history_is_read_page_by_page(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cb, "PAGE", 3)
    rows = [ROW | {"date": d} for d in days(7)]
    asked = []

    def answer(request: httpx.Request) -> httpx.Response:
        q = request.url.params
        asked.append(int(q["skip"]))
        assert q["from"] == "2020-01-01" and q["sort"] == "date.asc"
        return httpx.Response(200, text=as_csv(rows[int(q["skip"]) :][: int(q["limit"])]))

    with httpx.Client(transport=httpx.MockTransport(answer)) as client:
        p = sharadar_prices(client, "k", "AAA", date(2020, 1, 1), date(2021, 1, 1))
    assert p.series.dates == days(7) and asked == [0, 3, 6]


def test_the_key_never_shows_in_an_error() -> None:
    def broken(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"cannot reach {request.url}")

    answers = [
        broken,
        lambda _: httpx.Response(403),
        lambda _: httpx.Response(200, text="Exceeds free tier for s3cret"),
    ]
    for answer in answers:
        with httpx.Client(transport=httpx.MockTransport(answer)) as client:
            with pytest.raises(PriceError) as err:
                sharadar_prices(client, "s3cret", "AAA", date(2020, 1, 1), date(2021, 1, 1))
        assert "s3cret" not in str(err.value)
        assert err.value.__context__ is None or err.value.__suppress_context__


# ---- trades ------------------------------------------------------------------------------------


def test_entry_is_the_next_open_and_the_yardstick_is_the_other_stocks() -> None:
    n, i = 300, 260
    opens = [100.0] * n
    opens[i + 1] = 110.0  # the jump after the signal is not earned
    closes = [100.0] * n
    closes[i + H] = 121.0
    universe = [stock("AAA", closes, opens), stock("BBB", [100.0] * n), stock("CCC", [100.0] * n)]
    signals = {"AAA": [(i, "golden_cross"), (i, "death_cross")], "BBB": [], "CCC": []}
    got = {t.pattern: t.excess for t in trades(universe, signals, H)}
    assert got["golden_cross"] == pytest.approx(0.10)
    assert got["death_cross"] == pytest.approx(-0.10)


def test_a_stock_that_fails_is_counted_at_its_last_close() -> None:
    n, end = 340, 280
    failing = [100.0] * 271 + [5.0] * (end - 271)
    universe = [stock("DEAD", failing), stock("BBB", [100.0] * n), stock("CCC", [100.0] * n)]
    signals = {"DEAD": [(269, "golden_cross")], "BBB": [], "CCC": []}
    (t,) = trades(universe, signals, H)
    assert t.delisted and t.excess == pytest.approx(-0.95)
    (f,) = replay(universe, signals, CFG)
    assert f.outcome == 0


def test_a_signal_still_open_is_left_out() -> None:
    universe = [stock("AAA", [100.0] * 300), stock("BBB", [100.0] * 300)]
    signals = {"AAA": [(290, "golden_cross")], "BBB": []}
    assert trades(universe, signals, H) == [] and replay(universe, signals, CFG) == []


# ---- no lookahead --------------------------------------------------------------------------------


def test_the_replay_says_what_the_live_lane_would_have_said() -> None:
    """Cut the history at each signal's day, ask charts.estimate, and compare."""
    universe = [stock(f"S{k}", walk(600, seed=k)) for k in range(4)]
    said = replay(universe, signals_of(universe), CFG)
    assert len(said) > 10
    for day in sorted({f.day for f in said}):
        n = universe[0].series.dates.index(day) + 1
        past = [cut(p, n).series for p in universe]
        live, _ = estimate(past, {s.symbol: Detector(s, CFG) for s in past}, CFG)
        want = sorted((g.pattern, g.p_model, g.p_base) for g in live)
        assert sorted((f.pattern, f.p_model, f.p_base) for f in said if f.day == day) == want


# ---- statistics ----------------------------------------------------------------------------------


def test_errors_grow_when_signals_share_a_day_or_overlap() -> None:
    cal = days(40)
    apart = mean_by_day([(cal[0], 1.0), (cal[30], -1.0)] * 2, cal, 0)
    assert apart.se == pytest.approx(math.sqrt(8) / 4)  # two days, not four independent draws
    side = [(cal[0], 1.0), (cal[1], 1.0), (cal[30], -1.0), (cal[31], -1.0)]
    assert mean_by_day(side, cal, 5).se > mean_by_day(side, cal, 0).se


def test_holm() -> None:
    got = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert got == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    assert Mean(5, 1.0, 0.0).p == 1.0


def test_random_walks_show_no_edge() -> None:
    """False alarms over many worlds with nothing in them stay near what the test promises."""
    alarms = 0
    for world in range(12):
        universe = [stock(f"S{k}", walk(900, seed=1000 * world + k)) for k in range(10)]
        r = backtest(universe, CFG, 10)
        alarms += any(p < 0.05 for p in r.corrected.values())
    assert alarms <= 3


# ---- the whole run -------------------------------------------------------------------------------


def test_the_run_reports_that_survivors_flatter() -> None:
    world = {f"S{k}": walk(700, seed=k) for k in range(4)}

    def answer(request: httpx.Request) -> httpx.Response:
        q = request.url.params
        rows = [
            {"ticker": q["ticker"], "date": d} | dict.fromkeys(cb.FIELDS.split(",")[2:], f"{c:.4f}")
            for d, c in zip(days(700), world[q["ticker"]], strict=True)
        ]
        return httpx.Response(200, text=as_csv(rows))

    with httpx.Client(transport=httpx.MockTransport(answer)) as client:
        r, text = run_backtest(
            client, cb.SAMPLE_KEY, list(world), CFG, today=date(2022, 9, 6), years=3, cost_bps=10
        )
    assert r.symbols == 4 and r.delisted == 0
    assert "Data from Sharadar.com (free sample)" in text and "not as evidence" in text
    assert text.count("\n| ") == 9  # the header and the eight patterns


def test_too_little_history_is_said_plainly() -> None:
    with pytest.raises(PriceError, match="too little"):
        backtest([stock("AAA", [100.0] * (WARMUP + 1))], CFG, 10)


def test_no_order_code() -> None:
    src = Path(cb.__file__).read_text(encoding="utf-8").lower()
    assert not [w for w in ("place_order", "submit_order", "/orders", "buy(", "sell(") if w in src]


# ---- a file of bars, and what was tradable --------------------------------------------------


def bars_file(tmp_path: Path, lines: list[str], head: str | None = None) -> Path:
    path = tmp_path / "bars.csv"
    path.write_text((head or "symbol,date,open,high,low,close,tradable") + "\n" + "\n".join(lines))
    return path


def test_a_bars_file_is_read_with_its_tradable_days(tmp_path: Path) -> None:
    path = bars_file(
        tmp_path,
        [
            "AAA,2024-01-02,10,11,9,10.5,0",
            "AAA,2024-01-03,10.5,12,10,11,1",
            "BBB,2024-01-02,5,6,4,5,1",
        ],
    )
    a, b = cb.read_bars(path)
    assert (a.series.symbol, a.series.close, a.open, a.tradable) == (
        "AAA",
        [10.5, 11.0],
        [10.0, 10.5],
        [False, True],
    )
    assert b.series.dates == ["2024-01-02"] and not a.ok(0) and a.ok(1)
    (plain,) = cb.read_bars(
        bars_file(tmp_path, ["AAA,2024-01-02,10,11,9,10.5"], "symbol,date,open,high,low,close")
    )
    assert plain.tradable is None and plain.ok(0)


@pytest.mark.parametrize(
    "lines",
    [
        ["AAA,2024-01-03,1,1,1,1,1", "AAA,2024-01-02,1,1,1,1,1"],  # out of order
        [
            "AAA,2024-01-02,1,1,1,1,1",
            "BBB,2024-01-02,1,1,1,1,1",
            "AAA,2024-01-03,1,1,1,1,1",
        ],  # split up
        ["AAA,2024-01-02,1,1,0,1,1"],  # a zero price
        ["AAA,2024-01-02,1,1,,1,1"],
    ],
)
def test_a_bad_bars_file_stops_the_run(tmp_path: Path, lines: list[str]) -> None:
    with pytest.raises(PriceError):
        cb.read_bars(bars_file(tmp_path, lines))
    with pytest.raises(PriceError):
        cb.read_bars(bars_file(tmp_path, ["AAA,2024-01-02,1"], "symbol,date,open"))
    with pytest.raises(PriceError):
        cb.read_bars(tmp_path / "missing.csv")


def test_only_tradable_days_trade_or_set_the_yardstick() -> None:
    n, i = 300, 260
    closes = [100.0] * n
    closes[i + H] = 120.0
    aaa, bbb = stock("AAA", closes), stock("BBB", [100.0] * n)
    wild = stock("CCC", [100.0] * (i + H) + [900.0] * (n - i - H))  # huge, but not tradable then
    wild.tradable = [False] * n
    signals = {"AAA": [(i, "golden_cross")], "BBB": [], "CCC": []}
    (t,) = trades([aaa, bbb, wild], signals, H)
    assert t.excess == pytest.approx(0.20)
    aaa.tradable = [k != i for k in range(n)]
    assert cb.find([aaa], ChartsConfig()) == {
        "AAA": [s for s in signals_of([aaa])["AAA"] if s[0] != i]
    }
    assert trades([aaa, bbb, wild], signals, H) == []  # its own signal day was not tradable


def test_more_workers_find_the_same_signals() -> None:
    universe = [stock(f"S{k}", walk(400, k)) for k in range(4)]
    assert cb.find(universe, CFG, workers=2) == cb.find(universe, CFG) == signals_of(universe)
