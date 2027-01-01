"""Backtest of the chart scout's patterns on past daily prices (docs/chart-backtest.md).

Research only, run by hand: it reads past prices and writes a report. No broker and no orders.

It asks two questions of the detector in charts.py, unchanged:

1. Does a pattern's record beat the base rate? The live lane's forecast is replayed day by day,
   each one built only from outcomes already known on its signal day.
2. Would following a pattern have paid? Enter at the next open, leave at the close `horizon`
   trading days after the signal, and compare with the average of the other stocks over the same
   days, after a stated trading cost.

A stock that stops trading leaves at its last close and is counted, never dropped: dropping the
companies that failed is what makes a backtest look better than it was.
"""

from __future__ import annotations

import csv
import io
import math
import os
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from .charts import NOTICE, PATTERNS, WARMUP, ChartsConfig, Detector, Series

SHARADAR_URL = "https://api.sharadar.com/v1.0/data/stocks"
SAMPLE_KEY = "test-api-key"  # Sharadar's public sample key: 30 Dow companies, the last 5 years
SAMPLE_SYMBOLS = (
    "AAPL AMGN AMZN AXP BA CAT CRM CSCO CVX DIS GOOGL GS HD HON IBM JNJ JPM KO MCD MMM MRK MSFT "
    "NKE NVDA PG SHW TRV UNH V WMT"
).split()
PAGE = 10_000  # rows an answer holds at most
FIELDS = "ticker,date,open,high,low,close,closeadj"
GONE_AFTER_DAYS = 10  # last bar this much older than the newest one: it stopped trading
MIN_SIGNALS = 30  # below this a pattern is "too few to judge"


class PriceError(RuntimeError):
    """The price source refused or sent something unusable. Never carries the URL: the API takes
    its key there."""


@dataclass
class Prices:
    """Adjusted daily bars; `open` lines up with `series`. `tradable` says, bar by bar, whether
    the stock could have been picked that day; None means every day."""

    series: Series
    open: list[float]
    tradable: list[bool] | None = None

    def ok(self, i: int) -> bool:
        return self.tradable is None or self.tradable[i]


# ---- data ------------------------------------------------------------------------------------


def parse_bars(symbol: str, rows: Sequence[dict[str, str]]) -> Prices:
    """Bars adjusted for splits, dividends and spinoffs. Sharadar adjusts open, high, low and
    close for splits only, so each is scaled by closeadj / close of its own day."""
    out: dict[str, tuple[float, float, float, float]] = {}
    for row in rows:
        try:
            if row["ticker"] != symbol:
                raise PriceError(f"{symbol}: the answer holds another ticker")
            day = date.fromisoformat(row["date"]).isoformat()
            o, h, lo, c, adj = (float(row[k]) for k in ("open", "high", "low", "close", "closeadj"))
        except (KeyError, TypeError, ValueError):
            raise PriceError(f"{symbol}: a price row is missing a value") from None
        if not all(math.isfinite(x) and x > 0 for x in (o, h, lo, c, adj)):
            raise PriceError(f"{symbol}: a price on {day} is not a positive number")
        if day in out:
            raise PriceError(f"{symbol}: {day} appears twice")
        f = adj / c
        out[day] = (o * f, h * f, lo * f, adj)
    days = sorted(out)
    bars = [out[d] for d in days]
    return Prices(
        Series(symbol, days, [b[3] for b in bars], [b[1] for b in bars], [b[2] for b in bars]),
        [b[0] for b in bars],
    )


def sharadar_prices(client: Any, key: str, symbol: str, start: date, end: date) -> Prices:
    rows: list[dict[str, str]] = []
    while True:
        params: dict[str, str | int] = {
            "api_key": key,
            "ticker": symbol,
            "from": start.isoformat(),
            "to": end.isoformat(),
            "fields": FIELDS,
            "format": "csv",
            "sort": "date.asc",
            "limit": PAGE,
            "skip": len(rows),
        }
        try:
            r = client.get(SHARADAR_URL, params=params)
        except Exception as exc:  # the message may hold the URL, and the URL holds the key
            raise PriceError(f"{symbol}: no answer ({type(exc).__name__})") from None
        if r.status_code != 200:
            raise PriceError(f"{symbol}: Sharadar answered HTTP {r.status_code}")
        reader = csv.DictReader(io.StringIO(r.text))
        if not set(FIELDS.split(",")) <= set(reader.fieldnames or []):
            said = r.text.strip().replace(key, "[key]")[:80]
            raise PriceError(f"{symbol}: Sharadar sent no price table: {said!r}")
        page = list(reader)
        rows += page
        if len(page) < PAGE:
            return parse_bars(symbol, rows)


BAR_FIELDS = ("symbol", "date", "open", "high", "low", "close")


def read_bars(path: Path) -> list[Prices]:
    """Daily bars from a CSV file, already adjusted: symbol, date, open, high, low, close and,
    optionally, tradable (1 or 0). `tradable` must be decided from what was known before that
    day (price, volume), so that the stocks are the ones a trader could have picked then and not
    the ones still listed today. Rows of one symbol must be together and in date order."""
    out: list[Prices] = []
    try:
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames or []
            if not set(BAR_FIELDS) <= set(fields):
                raise PriceError(f"the bars file needs the columns {', '.join(BAR_FIELDS)}")
            marked = "tradable" in fields
            seen: set[str] = set()
            cur = None
            for n, row in enumerate(reader, start=2):
                try:
                    symbol = row["symbol"]
                    day = sys.intern(date.fromisoformat(row["date"]).isoformat())
                    o, h, lo, c = (float(row[k]) for k in ("open", "high", "low", "close"))
                except (TypeError, ValueError):
                    raise PriceError(f"the bars file, line {n}: missing or invalid value") from None
                if not all(math.isfinite(x) and x > 0 for x in (o, h, lo, c)):
                    raise PriceError(f"the bars file, line {n}: expected positive prices")
                if marked and row["tradable"] not in ("0", "1"):
                    raise PriceError(f"the bars file, line {n}: tradable must be 0 or 1")
                if cur is None or cur.series.symbol != symbol:
                    if symbol in seen:
                        raise PriceError(f"the bars file, line {n}: {symbol} is in two places")
                    seen.add(symbol)
                    cur = Prices(Series(symbol, [], [], [], []), [], [] if marked else None)
                    out.append(cur)
                elif day <= cur.series.dates[-1]:
                    raise PriceError(f"the bars file, line {n}: {symbol} is not in date order")
                cur.series.dates.append(day)
                cur.series.close.append(c)
                cur.series.high.append(h)
                cur.series.low.append(lo)
                cur.open.append(o)
                if cur.tradable is not None:
                    cur.tradable.append(row["tradable"] == "1")
    except OSError as exc:
        raise PriceError(f"the bars file could not be read ({type(exc).__name__})") from None
    return out


def key_from_env() -> str:
    return os.environ.get("SHARADAR_API_KEY") or SAMPLE_KEY


# ---- trades ----------------------------------------------------------------------------------


@dataclass
class Trade:
    symbol: str
    day: str  # the signal's day; entry is the next open
    pattern: str
    excess: float  # return above the other stocks', signed the way the pattern points
    delisted: bool  # left at the last close because trading stopped


@dataclass
class Forecast:
    day: str
    pattern: str
    p_model: float
    p_base: float
    outcome: int


@dataclass
class _Exit:
    bar: int
    delisted: bool
    known: str  # the first day the outcome was knowable


def gone(universe: Sequence[Prices]) -> set[str]:
    """Symbols whose prices stop well before the newest day."""
    newest = max(p.series.dates[-1] for p in universe)
    cut = (date.fromisoformat(newest) - timedelta(days=GONE_AFTER_DAYS)).isoformat()
    return {p.series.symbol for p in universe if p.series.dates[-1] < cut}


def _exit(s: Series, i: int, h: int, stopped: bool) -> _Exit | None:
    """Where a signal on bar i ends, or None while that is still open."""
    if i + h < len(s):
        return _Exit(i + h, False, s.dates[i + h])
    if stopped and i + 1 < len(s):
        after = date.fromisoformat(s.dates[-1]) + timedelta(days=GONE_AFTER_DAYS + 1)
        return _Exit(len(s) - 1, True, after.isoformat())
    return None


def trades(
    universe: Sequence[Prices], signals: dict[str, list[tuple[int, str]]], h: int
) -> list[Trade]:
    stopped = gone(universe)
    # A stock's peers are the others bought on the same day and out by its own last day: one with
    # a gap in its prices leaves a day later, and a move on that day is no part of the trade it
    # is compared with. A stock that fails leaves early; the others' whole trades are its peers.
    made: dict[tuple[str, int], tuple[float, bool, str]] = {}
    bought: dict[tuple[str, str], list[tuple[str, float, str]]] = defaultdict(list)
    for p in universe:
        s = p.series
        for i in range(WARMUP, len(s)):
            if not p.ok(i) or (x := _exit(s, i, h, s.symbol in stopped)) is None:
                continue
            ret = s.close[x.bar] / p.open[i + 1] - 1
            made[s.symbol, i] = (ret, x.delisted, s.dates[x.bar])
            bought[s.dates[i], s.dates[i + 1]].append((s.symbol, ret, s.dates[x.bar]))
    out = []
    for p in universe:
        s = p.series
        for i, pattern in signals[s.symbol]:
            day = s.dates[i]
            if (s.symbol, i) not in made:
                continue
            ret, delisted, last = made[s.symbol, i]
            peers = [
                r
                for symbol, r, out_on in bought[day, s.dates[i + 1]]
                if symbol != s.symbol and (delisted or out_on <= last)
            ]
            if not peers:
                continue
            others = sum(peers) / len(peers)
            sign = 1 if PATTERNS[pattern] == "bullish" else -1
            out.append(Trade(s.symbol, day, pattern, sign * (ret - others), delisted))
    return sorted(out, key=lambda t: (t.day, t.symbol, t.pattern))


# ---- the live forecast, replayed ---------------------------------------------------------------


def replay(
    universe: Sequence[Prices], signals: dict[str, list[tuple[int, str]]], cfg: ChartsConfig
) -> list[Forecast]:
    """What charts.estimate would have said on each signal day. An outcome counts toward the
    record only from the day it was known."""
    h, m = cfg.horizon_days, cfg.prior_strength
    stopped = gone(universe)
    known: list[tuple[str, str, str | None, int]] = []  # day known, symbol, pattern or None, up
    asked: list[tuple[str, str, str, int]] = []  # signal day, symbol, pattern, outcome
    for p in universe:
        s = p.series

        def settle(i: int, s: Series = s) -> tuple[_Exit, int] | None:
            x = _exit(s, i, h, s.symbol in stopped)
            return None if x is None else (x, int(s.close[x.bar] > s.close[i]))

        for i in range(WARMUP, len(s)):
            if p.ok(i) and (done := settle(i)):
                known.append((done[0].known, s.symbol, None, done[1]))
        for i, pattern in signals[s.symbol]:
            if done := settle(i):
                known.append((done[0].known, s.symbol, pattern, done[1]))
                asked.append((s.dates[i], s.symbol, pattern, done[1]))
    known.sort(key=lambda k: k[0])
    asked.sort()
    base: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    record: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    pool = [0, 0]
    out, k = [], 0
    for day, symbol, pattern, outcome in asked:
        while k < len(known) and known[k][0] <= day:
            _, sym, pat, up = known[k]
            for tally in (record[pat],) if pat else (base[sym], pool):
                tally[0] += up
                tally[1] += 1
            k += 1
        pooled = pool[0] / pool[1] if pool[1] else 0.5
        b = (base[symbol][0] + 1) / (base[symbol][1] + 2)
        u, n = record[pattern]
        lift = (u + m * pooled) / (n + m) - pooled
        p_model = round(min(0.98, max(0.02, b + lift)), 4)
        out.append(Forecast(day, pattern, p_model, round(b, 4), outcome))
    return out


# ---- statistics --------------------------------------------------------------------------------


@dataclass
class Mean:
    n: int
    mean: float
    se: float

    @property
    def p(self) -> float:
        """Two-sided, normal approximation."""
        if not self.se > 0:
            return 1.0
        return math.erfc(abs(self.mean / self.se) / math.sqrt(2))


def mean_by_day(values: Sequence[tuple[str, float]], calendar: Sequence[str], lags: int) -> Mean:
    """Mean of values that share days and overlap for `lags` days. Deviations are summed by day,
    then the daily sums' variance is taken with Bartlett weights (Newey and West, 1987), so
    signals that ride the same market move do not count as independent."""
    n = len(values)
    if not n:
        return Mean(0, float("nan"), float("nan"))
    mean = sum(v for _, v in values) / n
    at = {d: i for i, d in enumerate(calendar)}
    s = [0.0] * len(calendar)
    for day, v in values:
        s[at[day]] += v - mean
    var = sum(x * x for x in s)
    for lag in range(1, lags + 1):
        var += 2 * (1 - lag / (lags + 1)) * sum(a * b for a, b in zip(s, s[lag:], strict=False))
    return Mean(n, mean, math.sqrt(max(var, 0.0)) / n)


def holm(ps: dict[str, float]) -> dict[str, float]:
    """Holm's correction for asking several questions at once."""
    out, worst = {}, 0.0
    for rank, (name, p) in enumerate(sorted(ps.items(), key=lambda kv: kv[1])):
        worst = max(worst, min(1.0, p * (len(ps) - rank)))
        out[name] = worst
    return out


@dataclass
class Result:
    symbols: int
    first: str
    last: str
    delisted: int
    horizon: int
    cost: float
    patterns: dict[str, Mean]
    corrected: dict[str, float]  # Holm p-values, patterns with MIN_SIGNALS or more
    exits_at_delisting: int
    brier_model: float
    brier_base: float
    brier_diff: Mean


def _signals(job: tuple[Prices, ChartsConfig]) -> list[tuple[int, str]]:
    p, cfg = job
    found = Detector(p.series, cfg).signals(len(p.series) - 1)
    return [(i, pattern) for i, pattern in found if p.ok(i)]


def find(
    universe: Sequence[Prices], cfg: ChartsConfig, workers: int = 1
) -> dict[str, list[tuple[int, str]]]:
    """Every signal on a day the stock was tradable. The detector reads the whole history, so a
    stock that enters the list late still has its year of warm-up."""
    jobs = [(p, cfg) for p in universe]
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(workers) as pool:
            found = list(pool.map(_signals, jobs, chunksize=16))
    else:
        found = [_signals(j) for j in jobs]
    return {p.series.symbol: f for p, f in zip(universe, found, strict=True)}


def backtest(
    universe: Sequence[Prices], cfg: ChartsConfig, cost_bps: float, workers: int = 1
) -> Result:
    universe = [p for p in universe if len(p.series) > WARMUP + 1]
    if len({p.series.symbol for p in universe}) != len(universe):
        raise PriceError("each stock must appear only once")
    if len(universe) < 2:
        raise PriceError("too little price history to test: need two stocks with over a year")
    signals = find(universe, cfg, workers)
    calendar = sorted({d for p in universe for d in p.series.dates})
    h = cfg.horizon_days
    done = trades(universe, signals, h)
    patterns = {
        k: mean_by_day([(t.day, t.excess) for t in done if t.pattern == k], calendar, h)
        for k in PATTERNS
    }
    said = replay(universe, signals, cfg)
    bm = [(f.p_model - f.outcome) ** 2 for f in said]
    bb = [(f.p_base - f.outcome) ** 2 for f in said]
    diff = mean_by_day([(f.day, a - b) for f, a, b in zip(said, bm, bb, strict=True)], calendar, h)
    n = len(said)
    return Result(
        symbols=len(universe),
        first=calendar[0],
        last=calendar[-1],
        delisted=len(gone(universe)),
        horizon=h,
        cost=cost_bps / 10_000,
        patterns=patterns,
        corrected=holm({k: v.p for k, v in patterns.items() if v.n >= MIN_SIGNALS}),
        exits_at_delisting=sum(t.delisted for t in done),
        brier_model=sum(bm) / n if n else float("nan"),
        brier_base=sum(bb) / n if n else float("nan"),
        brier_diff=diff,
    )


# ---- the report --------------------------------------------------------------------------------


def _reading(r: Result, name: str) -> str:
    m = r.patterns[name]
    if name not in r.corrected:
        return f"too few ({m.n} of {MIN_SIGNALS})"
    if r.corrected[name] >= 0.05:
        return "within noise"
    if m.mean < 0:
        return "pointed the wrong way"
    return "beat the others" if m.mean > r.cost else "real, but smaller than the cost"


def forecast_verdict(r: Result) -> str:
    d = r.brier_diff
    if d.n < MIN_SIGNALS:
        return f"Too few settled forecasts to judge ({d.n} of {MIN_SIGNALS})."
    if d.p >= 0.05:
        return "No evidence the patterns beat the base rate."
    return f"The patterns {'beat' if d.mean < 0 else 'do worse than'} the base rate."


def render(r: Result, source: str) -> str:
    lines = [
        "# Chart pattern backtest",
        "",
        NOTICE,
        "",
        f"{source}. {r.symbols} stocks, {r.first} to {r.last}; {r.delisted} of them stopped "
        f"trading and {r.exits_at_delisting} signals ended at a last close.",
        "",
    ]
    if not r.delisted:
        lines += [
            "**Every stock here is still trading, so this result flatters whatever it tests. "
            "Read it as a check that the code works, not as evidence.**",
            "",
        ]
    d = r.brier_diff
    lines += [
        "## Does the pattern's record beat the base rate?",
        "",
        forecast_verdict(r),
        "",
        f"{d.n} forecasts, each made only from what was known that day. Brier score (lower is "
        f"better): {r.brier_model:.4f} with the pattern, {r.brier_base:.4f} without; difference "
        f"{d.mean:+.4f} ± {1.96 * d.se:.4f}.",
        "",
        "## Would following it have paid?",
        "",
        f"In at the next open, out at the close {r.horizon} trading days after the signal. "
        "Excess is the return above the other stocks' average over the same days, in the "
        f"direction the pattern points. Net takes off {r.cost:.2%} for the round trip.",
        "",
        "| Pattern | Reads as | Signals | Excess | ± 95% | Net | p, corrected | Reading |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k, m in r.patterns.items():
        if not m.n:
            lines.append(f"| {k} | {PATTERNS[k]} | 0 | | | | | {_reading(r, k)} |")
            continue
        p = f"{r.corrected[k]:.2f}" if k in r.corrected else ""
        lines.append(
            f"| {k} | {PATTERNS[k]} | {m.n} | {m.mean:+.2%} | {1.96 * m.se:.2%} "
            f"| {m.mean - r.cost:+.2%} | {p} | {_reading(r, k)} |"
        )
    lines += [
        "",
        f"Errors allow for signals that share days and overlap (Newey-West, {r.horizon} lags); "
        "p-values are corrected for testing several patterns (Holm).",
        "",
    ]
    return "\n".join(lines)


def run_backtest(
    client: Any,
    key: str,
    symbols: Sequence[str],
    cfg: ChartsConfig,
    *,
    today: date,
    years: int,
    cost_bps: float,
    say: Callable[[str], None] = lambda _: None,
) -> tuple[Result, str]:
    start = today - timedelta(days=round(365.25 * years))
    universe = []
    for symbol in symbols:
        p = sharadar_prices(client, key, symbol, start, today)
        say(f"{symbol}: {len(p.series)} days")
        if len(p.series):
            universe.append(p)
    r = backtest(universe, cfg, cost_bps)
    source = "Data from Sharadar.com" + (" (free sample)" if key == SAMPLE_KEY else "")
    return r, render(r, source)


def run_bars(
    path: Path, cfg: ChartsConfig, *, cost_bps: float, source: str, workers: int = 1
) -> tuple[Result, str]:
    r = backtest(read_bars(path), cfg, cost_bps, workers)
    return r, render(r, source)
