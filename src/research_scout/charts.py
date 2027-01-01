"""The chart scout (docs/charts.md): named chart patterns on daily bars, logged as paper forecasts
and scored on calibration.

Paper only. This lane reads end-of-day prices, writes forecasts into the library and reports
them. It has no broker, no account and no order code, and it must never gain any.

Once a day (the first scout run after 5 AM ET) it:

1. fetches about three years of adjusted daily bars for the 30 Dow stocks, and for two funds that
   stand for the two Dow averages, from Tiingo (free Starter plan: personal, internal use; 50
   requests an hour, 1,000 a day, 500 symbols a month, so a day's requests are capped at
   caps.CHARTS_MAX_SYMBOLS). A stock taken off the list is fetched until its forecasts settle;
2. resolves every logged forecast whose horizon has passed;
3. finds the patterns that completed on the latest bar (golden and death crosses, 52-week
   breakouts and breakdowns, double tops and bottoms, head and shoulders and its inverse);
4. logs each one as a forecast of the event "the adjusted close `horizon` trading days later
   is higher than today's", three ways (see the migration): the pattern's own record shrunk
   toward the base rate (p_model), the base rate alone (p_base, the baseline) and the textbook
   reading (p_lore);
5. writes a brief and a scorecard (Brier score, skill against the baseline, reliability), and
   sends at most one push a day.

The estimate. For pattern k, over every past day where k completed on any symbol in the list
with its outcome already known, let n_k be the count, u_k the number followed by a higher close
and b the pooled base rate over all known days. The pattern's lift is shrunk with a Beta prior
of strength m centred on b:  lift_k = (u_k + m b) / (n_k + m) - b. For symbol s with base rate
b_s, p_model = clip(b_s + lift_k, 0.02, 0.98). With few past signals p_model is the base rate;
it moves away only as far as the pattern's own record earns.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .caps import CHARTS_MAX_PUSHES_PER_DAY, CHARTS_MAX_SYMBOLS
from .clock import ET
from .dow import WORDS, DowState, dow
from .errtext import error_text
from .library import Library
from .settings import load_yaml, validated
from .trading_days import days_after, trading_day

CURSOR_DAY = "charts:day"  # ET date of the last full pass
CURSOR_BAR = "charts:bar"  # latest bar date already searched for signals
CURSOR_PUSHED = "charts:pushed"  # JSON list of ET dates a push went out on
CURSOR_VERDICT = "charts:verdict"  # "beats", "worse", "none" or "early"; the scorecard reads it
TIINGO_URL = "https://api.tiingo.com/tiingo/daily/{symbol}/prices"
LORE = {"bullish": 0.60, "bearish": 0.40}
NOTICE = "Paper forecasts for calibration only. Not advice; this lane places no orders."

# Fetch(symbol, start) -> daily bars, oldest first: {"date", "close", "high", "low"} (adjusted).
Fetch = Callable[[str, date], list[dict[str, Any]]]


class Averages(BaseModel):
    """What stands for the Industrials and the Transports in Dow theory (dow.py)."""

    model_config = ConfigDict(extra="forbid")

    industrial: str = Field(pattern=r"^[A-Z]{1,5}$")
    transport: str = Field(pattern=r"^[A-Z]{1,5}$")


class ChartsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    symbols: list[str] = Field(default_factory=list)
    averages: Averages | None = None  # None: no Dow theory line
    horizon_days: int = Field(20, ge=5, le=60)
    history_days: int = Field(1100, ge=400, le=2000)  # calendar days fetched each pass
    prior_strength: float = Field(30.0, ge=1.0)  # m in the shrinkage above
    pivot_order: int = Field(5, ge=2, le=15)  # bars on each side of a swing high or low
    tolerance: float = Field(0.03, gt=0, le=0.1)  # "about equal" for tops, bottoms, shoulders
    cooldown_bars: int = Field(10, ge=1)  # one signal per pattern per symbol in this many bars
    run_after_hour_et: int = Field(5, ge=0, le=23)

    @field_validator("symbols")
    @classmethod
    def _symbols(cls, v: list[str]) -> list[str]:
        out = [s.strip().upper() for s in v if s.strip()]
        if len(set(out)) != len(out):
            raise ValueError("symbols repeat")
        if len(out) > CHARTS_MAX_SYMBOLS:
            raise ValueError(
                f"{len(out)} symbols: the free data plan allows {CHARTS_MAX_SYMBOLS} a day"
            )
        for s in out:
            if not s.replace("-", "").replace(".", "").isalnum() or len(s) > 10:
                raise ValueError(f"not a ticker: {s!r}")
        return out


def load_charts_config(path: Path) -> ChartsConfig:
    return validated(ChartsConfig, load_yaml(path), path)


# ---- data ------------------------------------------------------------------------------------


def tiingo_fetcher(client: Any, token: str) -> Fetch:
    """Adjusted daily bars from Tiingo's end-of-day endpoint. The token goes in a header, never
    in a URL that could be logged."""

    def fetch(symbol: str, start: date) -> list[dict[str, Any]]:
        r = client.get(
            TIINGO_URL.format(symbol=symbol.lower()),
            params={"startDate": start.isoformat()},
            headers={"Authorization": f"Token {token}", "Content-Type": "application/json"},
        )
        r.raise_for_status()
        rows = r.json()
        if not isinstance(rows, list):
            raise ValueError(f"{symbol}: unexpected answer")
        return [
            {
                "date": str(row["date"])[:10],
                "close": float(row["adjClose"]),
                "high": float(row["adjHigh"]),
                "low": float(row["adjLow"]),
            }
            for row in rows
            if row.get("adjClose") is not None
        ]

    return fetch


@dataclass
class Series:
    symbol: str
    dates: list[str]
    close: list[float]
    high: list[float]
    low: list[float]

    @classmethod
    def from_bars(cls, symbol: str, bars: Sequence[dict[str, Any]]) -> Series:
        # Tiingo has sent a bar for Christmas Day and taken it back later (2026-12-25).
        bars = sorted(
            (b for b in bars if trading_day(date.fromisoformat(b["date"]))),
            key=lambda b: b["date"],
        )
        dates = [b["date"] for b in bars]
        if len(set(dates)) != len(dates):
            raise ValueError(f"{symbol}: duplicate daily bar")
        if any(
            not math.isfinite(b[k]) or b[k] <= 0 for b in bars for k in ("close", "high", "low")
        ):
            raise ValueError(f"{symbol}: invalid adjusted price")
        return cls(
            symbol,
            dates,
            [b["close"] for b in bars],
            [b["high"] for b in bars],
            [b["low"] for b in bars],
        )

    def __len__(self) -> int:
        return len(self.dates)


# ---- patterns --------------------------------------------------------------------------------

PATTERNS: dict[str, str] = {
    "golden_cross": "bullish",
    "death_cross": "bearish",
    "breakout_52w": "bullish",
    "breakdown_52w": "bearish",
    "double_bottom": "bullish",
    "double_top": "bearish",
    "inverse_head_shoulders": "bullish",
    "head_shoulders": "bearish",
}
WARMUP = 253  # bars before the first day a pattern can be searched for (SMA200, 52 weeks)


def _sma(xs: list[float], n: int) -> list[float | None]:
    out: list[float | None] = [None] * len(xs)
    total = 0.0
    for i, x in enumerate(xs):
        total += x
        if i >= n:
            total -= xs[i - n]
        if i >= n - 1:
            out[i] = total / n
    return out


def _pivots(xs: list[float], k: int, high: bool) -> list[int]:
    """Indices j that are the strict extreme of xs[j-k : j+k+1]. A pivot is known only at
    j + k, which the detector respects."""
    out = []
    for j in range(k, len(xs) - k):
        window = xs[j - k : j + k + 1]
        best = max(window) if high else min(window)
        if xs[j] == best and window.count(best) == 1:
            out.append(j)
    return out


class Detector:
    """All patterns for one series, computed once and asked about any day i using only bars up
    to and including i."""

    def __init__(self, s: Series, cfg: ChartsConfig) -> None:
        self.s, self.cfg = s, cfg
        self.sma50 = _sma(s.close, 50)
        self.sma200 = _sma(s.close, 200)
        self.peaks = _pivots(s.high, cfg.pivot_order, True)
        self.troughs = _pivots(s.low, cfg.pivot_order, False)

    def _known(self, pivots: list[int], i: int) -> list[int]:
        return [j for j in pivots if j + self.cfg.pivot_order <= i]

    def _cross_below(self, i: int, level: float) -> bool:
        c = self.s.close
        return c[i] < level <= c[i - 1]

    def _cross_above(self, i: int, level: float) -> bool:
        c = self.s.close
        return c[i] > level >= c[i - 1]

    def _double(self, i: int, top: bool) -> bool:
        tol = self.cfg.tolerance
        ext, mid = (self.s.high, self.s.low) if top else (self.s.low, self.s.high)
        pivots = self._known(self.peaks if top else self.troughs, i)
        if len(pivots) < 2:
            return False
        a, b = pivots[-2], pivots[-1]
        if not 10 <= b - a <= 90 or i - b > 30:
            return False
        if abs(ext[a] - ext[b]) / max(ext[a], ext[b]) > tol:
            return False
        neck = min(mid[a : b + 1]) if top else max(mid[a : b + 1])
        depth = (min(ext[a], ext[b]) - neck) / neck if top else (neck - max(ext[a], ext[b])) / neck
        if depth < tol:  # the dip between the two must be real
            return False
        return self._cross_below(i, neck) if top else self._cross_above(i, neck)

    def _hs(self, i: int, top: bool) -> bool:
        tol = self.cfg.tolerance
        ext, mid = (self.s.high, self.s.low) if top else (self.s.low, self.s.high)
        pivots = self._known(self.peaks if top else self.troughs, i)
        if len(pivots) < 3:
            return False
        left, h, right = pivots[-3], pivots[-2], pivots[-1]
        if right - left > 120 or i - right > 30:
            return False
        # The head stands clear of both shoulders.
        if top and not ext[h] > max(ext[left], ext[right]) * (1 + tol):
            return False
        if not top and not ext[h] < min(ext[left], ext[right]) * (1 - tol):
            return False
        if abs(ext[left] - ext[right]) / max(ext[left], ext[right]) > 2 * tol:
            return False
        if top:
            neck = max(min(mid[left : h + 1]), min(mid[h : right + 1]))
            return self._cross_below(i, neck)
        neck = min(max(mid[left : h + 1]), max(mid[h : right + 1]))
        return self._cross_above(i, neck)

    def at(self, i: int) -> list[str]:
        """The patterns that completed on bar i."""
        if i < WARMUP:
            return []
        s, found = self.s, []
        f0, f1, s0, s1 = self.sma50[i - 1], self.sma50[i], self.sma200[i - 1], self.sma200[i]
        if None not in (f0, f1, s0, s1):
            if f1 > s1 and f0 <= s0:  # type: ignore[operator]
                found.append("golden_cross")
            if f1 < s1 and f0 >= s0:  # type: ignore[operator]
                found.append("death_cross")
        if self._cross_above(i, max(s.high[i - 252 : i])):
            found.append("breakout_52w")
        if self._cross_below(i, min(s.low[i - 252 : i])):
            found.append("breakdown_52w")
        if self._double(i, top=False):
            found.append("double_bottom")
        if self._double(i, top=True):
            found.append("double_top")
        if self._hs(i, top=False):
            found.append("inverse_head_shoulders")
        if self._hs(i, top=True):
            found.append("head_shoulders")
        return found

    def signals(self, upto: int) -> list[tuple[int, str]]:
        """(bar, pattern) for every bar up to `upto`, one per pattern per cooldown window."""
        last: dict[str, int] = {}
        out = []
        for i in range(WARMUP, upto + 1):
            for p in self.at(i):
                if i - last.get(p, -(10**9)) >= self.cfg.cooldown_bars:
                    out.append((i, p))
                last[p] = i
        return out


# ---- estimates -------------------------------------------------------------------------------


def up_after(s: Series, i: int, h: int) -> int | None:
    return None if i + h >= len(s) else int(s.close[i + h] > s.close[i])


def base_rate(s: Series, h: int, start: int = 0) -> tuple[int, int]:
    """(ups, n) of the event over every day of s whose outcome is known."""
    outs = [up_after(s, i, h) for i in range(start, len(s) - h)]
    return sum(o for o in outs if o is not None), len(outs)


@dataclass
class Signal:
    symbol: str
    bar_date: str
    pattern: str
    direction: str
    close0: float
    p_model: float
    p_base: float
    p_lore: float
    n_hist: int
    up_hist: int

    @property
    def edge(self) -> float:
        return self.p_model - self.p_base


def estimate(
    series: list[Series], detectors: dict[str, Detector], cfg: ChartsConfig
) -> tuple[list[Signal], dict[str, tuple[int, int]]]:
    """Today's signals with their three forecasts, and each pattern's (ups, n) record."""
    h = cfg.horizon_days
    record: dict[str, list[int]] = {p: [0, 0] for p in PATTERNS}
    pool_up = pool_n = 0
    todays: list[tuple[Series, str]] = []
    for s in series:
        last = len(s) - 1
        u, n = base_rate(s, h, WARMUP)
        pool_up, pool_n = pool_up + u, pool_n + n
        for i, p in detectors[s.symbol].signals(last):
            if i == last:
                todays.append((s, p))
            elif (o := up_after(s, i, h)) is not None:
                record[p][0] += o
                record[p][1] += 1
    pooled = pool_up / pool_n if pool_n else 0.5
    m = cfg.prior_strength
    out = []
    for s, p in todays:
        u, n = base_rate(s, h, WARMUP)
        b_s = (u + 1) / (n + 2)  # Laplace: never exactly 0 or 1
        up_k, n_k = record[p]
        lift = (up_k + m * pooled) / (n_k + m) - pooled
        out.append(
            Signal(
                s.symbol,
                s.dates[-1],
                p,
                PATTERNS[p],
                s.close[-1],
                round(min(0.98, max(0.02, b_s + lift)), 4),
                round(b_s, 4),
                LORE[PATTERNS[p]],
                n_k,
                up_k,
            )
        )
    return out, {p: (v[0], v[1]) for p, v in record.items()}


# ---- the ledger ------------------------------------------------------------------------------


def log_signals(lib: Library, signals: list[Signal], cfg: ChartsConfig, now: datetime) -> int:
    return len(_log_new(lib, signals, cfg, now))


def _log_new(lib: Library, signals: list[Signal], cfg: ChartsConfig, now: datetime) -> list[Signal]:
    added = []
    for g in signals:
        cur = lib.db.execute(
            "INSERT OR IGNORE INTO chart_forecasts (made_at, symbol, bar_date, pattern, direction,"
            " horizon, close0, p_model, p_base, p_lore, n_hist, up_hist)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                now.isoformat(),
                g.symbol,
                g.bar_date,
                g.pattern,
                g.direction,
                cfg.horizon_days,
                g.close0,
                g.p_model,
                g.p_base,
                g.p_lore,
                g.n_hist,
                g.up_hist,
            ),
        )
        if cur.rowcount:
            added.append(g)
    lib.db.commit()
    return added


def resolve(lib: Library, series: dict[str, Series], now: datetime) -> int:
    """Settle every open forecast whose horizon has passed in the bars just fetched."""
    done = 0
    rows = lib.db.execute(
        "SELECT id, symbol, bar_date, horizon FROM chart_forecasts WHERE outcome IS NULL"
    ).fetchall()
    for fid, symbol, bar_date, h in rows:
        s = series.get(symbol)
        if s is None or bar_date not in s.dates:
            continue
        i = s.dates.index(bar_date)
        o = up_after(s, i, h)
        if o is None:
            continue
        lib.db.execute(
            "UPDATE chart_forecasts SET outcome=?, close_h=?, resolved_at=? WHERE id=?",
            (o, s.close[i + h], now.isoformat(), fid),
        )
        done += 1
    lib.db.commit()
    return done


@dataclass
class Waiting:
    """The forecasts that are not scored yet."""

    open: int  # can still settle
    next_day: str  # the trading day whose close settles the next one; "" when none waits
    overdue: list[str]  # symbols whose day has come without a price to settle on
    void: int  # dated on a day without trading, so there is nothing to settle

    def line(self) -> str:
        if not self.open:
            return "No forecast is waiting."
        d = date.fromisoformat(self.next_day) if self.next_day else None
        said = f"Waiting to be scored: {self.open}."
        if d:
            said += f" The next one settles at the close on {d:%a %b} {d.day}."
        if self.overdue:
            said += f" Overdue, no price: {', '.join(self.overdue[:8])}."
        return said


def waiting(lib: Library, latest: str) -> Waiting:
    """What is open, given the last bar there are prices for."""
    due, overdue, void = [], set(), 0
    for symbol, bar_date, h in lib.db.execute(
        "SELECT symbol, bar_date, horizon FROM chart_forecasts WHERE outcome IS NULL"
    ).fetchall():
        made = date.fromisoformat(bar_date)
        if not trading_day(made):
            void += 1
            continue
        day = days_after(made, h).isoformat()
        due.append(day)
        if day <= latest:
            overdue.add(symbol)
    return Waiting(len(due), min((d for d in due if d > latest), default=""), sorted(overdue), void)


def off_list(lib: Library, cfg: ChartsConfig) -> list[str]:
    """Symbols no longer on the list that still have a forecast to settle, longest waiting
    first."""
    rows = lib.db.execute(
        "SELECT symbol, bar_date FROM chart_forecasts WHERE outcome IS NULL ORDER BY bar_date, id"
    ).fetchall()
    old = [s for s, d in rows if s not in cfg.symbols and trading_day(date.fromisoformat(d))]
    return list(dict.fromkeys(old))


# ---- scoring ---------------------------------------------------------------------------------

BINS = (0.0, 0.40, 0.45, 0.50, 0.55, 0.60, 1.0001)


@dataclass
class Score:
    n: int
    days: int
    brier: dict[str, float]
    skill: float  # 1 - Brier(model) / Brier(base)
    diff_mean: float  # mean daily Brier(model) - Brier(base); negative is better
    diff_se: float  # standard error, clustered by bar date (signals on one day move together)
    reliability: list[tuple[str, int, float, float]]  # bin, n, mean forecast, observed rate
    by_pattern: dict[str, tuple[int, float, float]]  # n, Brier model, Brier base
    shown: float = 0.0  # share of the forecast lift that came true: 1 as forecast, 0 base rate
    shown_se: float = math.inf  # its standard error if the base rate is right


def score(lib: Library) -> Score | None:
    rows = lib.db.execute(
        "SELECT bar_date, pattern, p_model, p_base, p_lore, outcome, symbol, horizon"
        " FROM chart_forecasts WHERE outcome IS NOT NULL"
    ).fetchall()
    if not rows:
        return None
    n = len(rows)

    def b(p: float, o: int) -> float:
        return (p - o) ** 2

    brier = {
        k: sum(b(r[col], r[5]) for r in rows) / n
        for k, col in (("model", 2), ("base", 3), ("lore", 4))
    }
    by_day: dict[str, list[float]] = {}
    for r in rows:
        by_day.setdefault(r[0], []).append(b(r[2], r[5]) - b(r[3], r[5]))
    daily = [sum(v) / len(v) for v in by_day.values()]
    k = len(daily)
    mean = sum(daily) / k
    se = math.sqrt(sum((d - mean) ** 2 for d in daily) / (k - 1) / k) if k > 1 else float("nan")
    rel = []
    for lo, hi in zip(BINS, BINS[1:], strict=False):
        inside = [r for r in rows if lo <= r[2] < hi]
        if inside:
            label = f"{lo:.2f}-{min(hi, 1.0):.2f}"
            rel.append(
                (
                    label,
                    len(inside),
                    sum(r[2] for r in inside) / len(inside),
                    sum(r[5] for r in inside) / len(inside),
                )
            )
    by_pattern = {}
    for p in PATTERNS:
        sub = [r for r in rows if r[1] == p]
        if sub:
            by_pattern[p] = (
                len(sub),
                sum(b(r[2], r[5]) for r in sub) / len(sub),
                sum(b(r[3], r[5]) for r in sub) / len(sub),
            )
    skill = 1 - brier["model"] / brier["base"] if brier["base"] else float("nan")
    shown, shown_se = lift_shown([(r[0], r[6], r[7], r[2] - r[3], r[3], r[5]) for r in rows])
    return Score(n, k, brier, skill, mean, se, rel, by_pattern, shown, shown_se)


TOGETHER = 0.2  # how alike two Dow stocks' 20-day outcomes are; 0.17 measured over 2022 to 2026
CERTAIN = 2.8  # standard errors: 80% power at a two-sided 5% test (1.96 + 0.84)


def lift_shown(rows: Sequence[tuple[str, str, int, float, float, int]]) -> tuple[float, float]:
    """(share of the forecast lift that came true, its standard error if the base rate is right).

    Each row is (bar date, symbol, horizon, lift l, base rate b, outcome o). The share is
    sum l (o - b) / sum l^2. Under the base rate o - b has mean 0 and variance b (1 - b), and two
    outcomes are correlated by the part of their windows that overlaps, times TOGETHER when they
    are of different stocks. So forecasts that ride the same move don't count as independent."""
    total = sum(r[3] ** 2 for r in rows)
    if not total:
        return 0.0, math.inf
    share = sum(r[3] * (r[5] - r[4]) for r in rows) / total
    first, last = (date.fromisoformat(f(r[0] for r in rows)) for f in (min, max))
    number, at, d = 0, {}, first
    while d <= last:
        number += trading_day(d)
        at[d.isoformat()] = number
        d += timedelta(days=1)
    own = sorted((at[r[0]], r[1], r[2], r[3] * math.sqrt(r[4] * (1 - r[4]))) for r in rows)
    var = 0.0
    for i, (t, symbol, h, w) in enumerate(own):
        var += w * w
        for u, other, g, v in own[i + 1 :]:
            span = max(h, g)
            if u - t >= 60:  # the longest horizon there is
                break
            if u - t < span:
                alike = 1.0 if other == symbol else TOGETHER
                var += 2 * alike * (1 - (u - t) / span) * w * v
    return share, math.sqrt(max(var, 0.0)) / total


def open_count(lib: Library) -> int:
    return waiting(lib, "").open


def evidence(sc: Score | None) -> float:
    """How far along the scoring is: 1 when a lift as large as the forecasts say would be found
    four times in five. It grows about evenly with time."""
    return 0.0 if sc is None or not sc.shown_se else (1 / sc.shown_se / CERTAIN) ** 2


def standing(sc: Score | None) -> str:
    if sc is None or evidence(sc) < 1:
        return "early"
    if sc.shown - 2 * sc.shown_se > 0 and sc.skill > 0:
        return "beats"
    return "worse" if sc.shown + 2 * sc.shown_se < 0 else "none"


def verdict(sc: Score | None) -> str:
    what = standing(sc)
    if sc is None:
        return "Nothing scored yet."
    if what == "early":
        done = evidence(sc)
        part = "under 1%" if done < 0.01 else f"{min(done, 0.99):.0%}"
        return f"Too early to judge: {sc.n} scored, {part} of what a fair verdict needs."
    if what == "beats":
        return f"The patterns beat the base rate (skill {sc.skill:+.1%}, beyond noise)."
    if what == "worse":
        return f"The patterns do worse than the base rate (skill {sc.skill:+.1%}, beyond noise)."
    return f"No evidence the patterns beat the base rate (skill {sc.skill:+.1%}, within noise)."


PAST = (
    "On past prices (1992 to March 2026, 252,000 forecasts) these patterns did not beat the base "
    "rate: docs/chart-backtest.md."
)


def dow_line(s: DowState | None) -> str:
    if s is None:
        return ""
    if not s.main:
        return "Main trend by Dow theory: not set yet."
    d = date.fromisoformat(s.since)
    said = f"Main trend by Dow theory: {WORDS[s.main]} since {d:%b} {d.day}, {d.year}"
    if s.confirmed:
        return f"{said}, and both averages agree."
    return (
        f"{said}, not confirmed now (Industrials {WORDS[s.industrial]}, "
        f"Transports {WORDS[s.transport]})."
    )


def render_report(
    sc: Score | None, record: dict[str, tuple[int, int]], wait: Waiting, trend: str = ""
) -> str:
    lines = ["# Chart scout scorecard", "", NOTICE, "", verdict(sc), "", wait.line(), "", PAST, ""]
    if trend:
        lines += [trend, ""]
    if wait.void:
        lines += [f"Left out: {wait.void} dated on a day without trading.", ""]
    if sc is not None:
        lines += [
            f"Settled forecasts: {sc.n} over {sc.days} signal days.",
            "",
            f"Of the lift the forecasts claimed, {sc.shown:+.0%} came true "
            f"(± {2 * sc.shown_se:.0%}): 100% is as forecast, 0% is the base rate.",
            "",
            "| Forecast | Brier (lower is better) |",
            "|---|---|",
            f"| Pattern record, shrunk to base rate | {sc.brier['model']:.4f} |",
            f"| Base rate (baseline) | {sc.brier['base']:.4f} |",
            f"| Textbook reading (0.60 / 0.40) | {sc.brier['lore']:.4f} |",
            "",
            f"Model minus baseline, mean over signal days: {sc.diff_mean:+.4f} "
            f"(± {2 * sc.diff_se:.4f}, two standard errors clustered by day).",
            "",
            "## Reliability (model)",
            "",
            "| Forecast bin | n | Mean forecast | Observed up |",
            "|---|---|---|---|",
            *[f"| {lab} | {k} | {p:.3f} | {o:.3f} |" for lab, k, p, o in sc.reliability],
            "",
            "## By pattern (settled)",
            "",
            "| Pattern | n | Brier model | Brier base |",
            "|---|---|---|---|",
            *[f"| {p} | {k} | {bm:.4f} | {bb:.4f} |" for p, (k, bm, bb) in sc.by_pattern.items()],
            "",
        ]
    lines += [
        "## Each pattern's past record in the fetched history",
        "",
        "In-sample and overlapping, so this is what the estimate is built on, not evidence.",
        "",
        "| Pattern | Reads as | Past signals | Higher close after |",
        "|---|---|---|---|",
        *[
            f"| {p} | {PATTERNS[p]} | {n} | {(u / n if n else float('nan')):.1%} |"
            for p, (u, n) in record.items()
        ],
        "",
    ]
    return "\n".join(lines)


def render_brief(
    signals: list[Signal],
    day: date,
    horizon: int,
    sc: Score | None,
    wait: Waiting,
    trend: str = "",
) -> str:
    lines = [f"# Chart signals, {day.isoformat()}", "", NOTICE, ""]
    if not signals:
        lines.append("No pattern completed on the latest bar.")
    else:
        lines += [
            f"Event forecast: the close {horizon} trading days later is above the signal close.",
            "",
            "| Symbol | Pattern | Bar | P(up) model | Base rate | Textbook | Past signals |",
            "|---|---|---|---|---|---|---|",
        ]
        for g in sorted(signals, key=lambda g: -abs(g.edge)):
            lines.append(
                f"| {g.symbol} | {g.pattern} | {g.bar_date} | {g.p_model:.2f} | {g.p_base:.2f} "
                f"| {g.p_lore:.2f} | {g.n_hist} |"
            )
    lines += ["", wait.line(), "", verdict(sc), ""]
    if trend:
        lines += [trend, ""]
    lines += ["Scorecard: `charts/report.md`.", ""]
    return "\n".join(lines)


def digest_lines(summary: dict[str, Any] | None) -> list[str]:
    """For the daily digest: one short section, or nothing when the lane is off."""
    if not summary:
        return []
    if summary.get("error"):
        return ["## Chart scout", "", f"- The chart scout failed: {summary['error']}", ""]
    if not summary.get("ran"):
        return []
    lines = ["## Chart scout (paper)", ""]
    picks = summary.get("top") or []
    lines.append(
        f"- {summary.get('signals', 0)} new signal(s), {summary.get('resolved', 0)} settled, "
        f"{summary.get('open', 0)} open."
    )
    lines += [f"- {t}" for t in picks]
    for key in ("waiting", "verdict", "dow"):
        if summary.get(key):
            lines.append(f"- {summary[key]}")
    if summary.get("failed"):
        lines.append(f"- No data for: {', '.join(summary['failed'][:8])}")
    lines += ["", "Brief and scorecard: `charts/`, next to this digest.", ""]
    return lines


# ---- one pass --------------------------------------------------------------------------------


def _due(lib: Library, cfg: ChartsConfig, now: datetime) -> tuple[bool, str]:
    local = now.astimezone(ET)
    day = local.date().isoformat()
    if lib.get_cursor(CURSOR_DAY) == day or local.hour < cfg.run_after_hour_et:
        return False, day
    return True, day


def _may_push(lib: Library, day: str) -> bool:
    pushed: list[str] = json.loads(lib.get_cursor(CURSOR_PUSHED) or "[]")
    return pushed.count(day) < CHARTS_MAX_PUSHES_PER_DAY


def _mark_pushed(lib: Library, day: str) -> None:
    pushed: list[str] = json.loads(lib.get_cursor(CURSOR_PUSHED) or "[]")
    lib.set_cursor(CURSOR_PUSHED, json.dumps([*pushed, day][-30:]))


def run_charts(
    lib: Library,
    cfg: ChartsConfig,
    *,
    fetch: Fetch | None,
    now: datetime | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """One pass. Same contract as the other watch lanes: {"summary", "files", "push"}."""
    now = now or datetime.now(UTC)
    due, day = _due(lib, cfg, now)
    summary: dict[str, Any] = {"ran": False, "symbols": len(cfg.symbols)}
    if fetch is None:
        return {
            "summary": summary | {"error": "no price data key (avatar-tiingo-key)"},
            "files": {},
            "push": None,
        }
    if not (due or force):
        return {"summary": summary, "files": {}, "push": None}
    start = now.astimezone(ET).date() - timedelta(days=cfg.history_days)
    series: dict[str, Series] = {}
    fetched: dict[str, Series] = {}
    failed: list[str] = []
    why = "too few days of prices"
    pair = [cfg.averages.industrial, cfg.averages.transport] if cfg.averages else []
    wanted = list(dict.fromkeys([*cfg.symbols, *pair, *off_list(lib, cfg)]))
    for sym in wanted[:CHARTS_MAX_SYMBOLS]:
        try:
            s = Series.from_bars(sym, fetch(sym, start))
        except Exception as exc:  # noqa: BLE001 - one bad symbol never stops the others
            why = error_text(exc, 120)
            failed.append(sym)
            continue
        fetched[sym] = s
        if sym not in cfg.symbols:
            continue
        if len(s) < WARMUP + cfg.horizon_days + 1:
            failed.append(sym)
            continue
        series[sym] = s
    # Settlement needs only the signal bar and its horizon, not the detector's warmup.
    resolved = resolve(lib, fetched, now) if fetched else 0
    if failed and not series:
        # No usable history for detection: the day stays open for another try. The stock
        # proposals (stocks.py) live on this day's signals.
        said = (
            f"too few days of prices for detection; {resolved} settled"
            if any(fetched.values())
            else f"no prices for any symbol: {why}"
        )
        summary.update(error=said, failed=failed, resolved=resolved)
        return {"summary": summary, "files": {}, "push": None}
    detectors = {sym: Detector(s, cfg) for sym, s in series.items()}
    signals, record = estimate(list(series.values()), detectors, cfg)
    latest = max((s.dates[-1] for s in series.values()), default="")
    searched = lib.get_cursor(CURSOR_BAR) or ""
    # The bar searched last is searched again: a symbol may have failed then. What is on file
    # is not logged twice.
    signals = [g for g in signals if latest >= searched and g.bar_date == latest]
    added = log_signals(lib, signals, cfg, now)
    if not added and latest <= searched:
        signals = []  # a bar already searched, and nothing new on it
    if latest:
        lib.set_cursor(CURSOR_BAR, max(latest, searched))
    lib.set_cursor(CURSOR_DAY, day)
    sc = score(lib)
    lib.set_cursor(CURSOR_VERDICT, standing(sc))
    wait = waiting(lib, latest)
    state = None
    if pair and all(p in fetched for p in pair):
        a, b = (dict(zip(fetched[p].dates, fetched[p].close, strict=True)) for p in pair)
        states = dow(a, b)
        state = states[-1] if states else None
    trend = dow_line(state)
    top = [
        f"{g.symbol} {g.pattern.replace('_', ' ')}: {g.p_model:.0%} chance it is higher in "
        f"{cfg.horizon_days} trading days, usually {g.p_base:.0%}"
        for g in sorted(signals, key=lambda g: -abs(g.edge))[:3]
    ]
    summary |= {
        "ran": True,
        "fetched": len(series),
        "failed": failed,
        "latest_bar": latest,
        "signals": added,
        "resolved": resolved,
        "open": wait.open,
        "void": wait.void,
        "waiting": wait.line(),
        "dow": trend,
        "scored": sc.n if sc else 0,
        "verdict": verdict(sc),
        "top": top,
    }
    if sc is not None:
        summary["brier"] = {k: round(v, 4) for k, v in sc.brier.items()}
    today = now.astimezone(ET).date()
    files = {
        "charts/report.md": render_report(sc, record, wait, trend),
        f"charts/briefs/{today}.md": render_brief(
            signals, today, cfg.horizon_days, sc, wait, trend
        ),
    }
    push: tuple[str, str] | None = None
    if added and _may_push(lib, day):
        message = [*top, wait.line(), verdict(sc), *([trend] if trend else []), NOTICE]
        push = (f"Chart scout: {added} paper signal(s)", "\n".join(message))
        _mark_pushed(lib, day)
    return {"summary": summary, "files": files, "push": push, "where": "charts/briefs/"}


def token_from_env() -> str | None:
    return os.environ.get("TIINGO_API_KEY") or None
