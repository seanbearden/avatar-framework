"""Dow theory as one small tool (docs/dow-theory.md): which way the market's main trend points,
read from two averages that have to agree.

Pure functions on daily closes. It makes no forecast and places nothing. The rules below were
written down before they were tried on past prices:

1. Closing prices only.
2. A swing ends when the close has turned back by `SWING` from its extreme. Smaller moves are
   ignored.
3. One average's trend turns up on the day it closes above its last swing high, if its last swing
   low was higher than the one before. It turns down on the day it closes below its last swing low,
   if its last swing high was lower than the one before. Otherwise it stays as it was.
4. The main trend turns only when both averages point the same new way. While they disagree it
   stays as it was, and it is called unconfirmed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

SWING = 0.03  # Hamilton is said to have passed over moves smaller than this
UP, DOWN, NONE = 1, -1, 0
WORDS = {UP: "up", DOWN: "down", NONE: "not set yet"}


def trend(close: Sequence[float], swing: float = SWING) -> list[int]:
    """One average's trend on every day, each from that day's close and earlier ones only."""
    out: list[int] = []
    highs: list[float] = []
    lows: list[float] = []
    top = bottom = close[0] if close else 0.0
    leg = now = NONE
    for c in close:
        top, bottom = max(top, c), min(bottom, c)
        if leg != DOWN and c <= top * (1 - swing):
            highs.append(top)
            leg, bottom = DOWN, c
        elif leg != UP and c >= bottom * (1 + swing):
            lows.append(bottom)
            leg, top = UP, c
        if len(highs) > 1 and len(lows) > 1:
            if c > highs[-1] and lows[-1] > lows[-2]:
                now = UP
            elif c < lows[-1] and highs[-1] < highs[-2]:
                now = DOWN
        out.append(now)
    return out


@dataclass
class DowState:
    day: str
    industrial: int
    transport: int
    main: int
    since: str  # the day the main trend turned to what it is

    @property
    def confirmed(self) -> bool:
        return self.main != NONE and self.industrial == self.transport == self.main


def dow(
    industrial: dict[str, float], transport: dict[str, float], swing: float = SWING
) -> list[DowState]:
    """The main trend on every day both averages have a close."""
    days = sorted(industrial.keys() & transport.keys())
    a = trend([industrial[d] for d in days], swing)
    b = trend([transport[d] for d in days], swing)
    main, since, out = NONE, "", []
    for d, x, y in zip(days, a, b, strict=True):
        if x == y != main:
            main, since = x, d
        out.append(DowState(d, x, y, main, since))
    return out
