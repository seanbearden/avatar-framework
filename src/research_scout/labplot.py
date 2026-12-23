"""The avatar's own plot: every run of its lab, solve time against size.

A paper's card carries the paper's figure (figures.py). A card about the avatar's own lab has
no paper, so it carries the plot the avatar can draw from its own numbers: each SpinSAT run on
planted 3-SAT as one dot, seconds against the number of variables, both axes logarithmic, with
the median of each size joined by a line. It is the lab's own version of the scaling figure
in Owner, Pei and Di Ventra (2020), at the sizes and the time limits the lab can afford.

How to read it, and what it does not show:

* A run that did not finish with a verified answer has no solve time. It is drawn as a ring
  on the line of its time limit, and it counts as "over the limit" in the median, so a median
  is drawn only where more than half of the runs were solved.
* Seconds are wall-clock seconds of the SpinSAT binary on the lab's machine, start-up
  included. At small sizes that start-up is most of the number, which flattens the left end.
* On logarithmic axes a power law t = a n^b is a straight line of slope b. `slope` fits one
  through the medians by least squares in log-log space and the caption gives b, when at least
  three sizes have a median. Three or four points fix a slope loosely and cannot tell a power
  law from an exponential, and the caption says so.
* Runs are pooled across lab rounds, and so across the solver's settings if a round changed
  them. The plot says what was run, not what one setting does.

Drawn with Pillow (in the image), sent as a silent photo under the lab's film (labfilm.py).
"""

from __future__ import annotations

import io
import math
import statistics
from dataclasses import dataclass
from typing import Any

SIZE = (720, 480)
SURFACE, INK, DIM, GRID, SERIES = (
    (25, 25, 25),
    (239, 239, 239),
    (156, 156, 156),
    (56, 56, 56),
    (51, 140, 237),
)
MIN_SIZES_FOR_SLOPE = 3
FLOOR_S = 0.01  # the clock's resolution: a faster run is drawn here


@dataclass(frozen=True)
class Runs:
    """One size: its solved runs' seconds, how many were not solved, and the time limit."""

    n: int
    solved: tuple[float, ...]
    unsolved: int
    timeout_s: float

    @property
    def median(self) -> float | None:
        cost = [*self.solved, *([math.inf] * self.unsolved)]
        m = statistics.median(cost) if cost else math.inf
        return m if math.isfinite(m) else None


def pool(results: list[dict[str, Any]], leave_out: int | None = None) -> list[Runs]:
    """Lab results (lab.py, kind spinsat_planted or a SpinSAT claim) pooled by size.
    `leave_out` is a size not to show: the one a prediction is still open about."""
    solved: dict[int, list[float]] = {}
    unsolved: dict[int, int] = {}
    limit: dict[int, float] = {}
    for result in results:
        for row in result.get("rows") or []:
            n = int(row["n"])
            limit[n] = float(row.get("timeout_s") or 0.0)
            for run in row.get("runs") or []:
                if run.get("verified"):
                    solved.setdefault(n, []).append(max(FLOOR_S, float(run["seconds"])))
                else:
                    unsolved[n] = unsolved.get(n, 0) + 1
    return [
        Runs(n, tuple(solved.get(n, [])), unsolved.get(n, 0), limit[n])
        for n in sorted(limit)
        if n != leave_out and (solved.get(n) or unsolved.get(n))
    ]


def slope(sizes: list[Runs]) -> float | None:
    """b of the least-squares line log t = log a + b log n through the medians, or None with
    fewer than MIN_SIZES_FOR_SLOPE medians."""
    pts = [(math.log(s.n), math.log(s.median)) for s in sizes if s.median is not None]
    if len(pts) < MIN_SIZES_FOR_SLOPE:
        return None
    mx, my = statistics.fmean(x for x, _ in pts), statistics.fmean(y for _, y in pts)
    sxx = sum((x - mx) ** 2 for x, _ in pts)
    return sum((x - mx) * (y - my) for x, y in pts) / sxx if sxx > 0 else None


def words(sizes: list[Runs], family: str) -> str:
    """The caption: what the dots are, and what the slope is worth."""
    runs = sum(len(s.solved) + s.unsolved for s in sizes)
    lines = [
        f"My own plot: all {runs} SpinSAT runs so far on {family}. One dot is one run, a ring "
        "on the dashed line is a run that hit its time limit, the line joins the medians. "
        "Both axes are logarithmic, so a power law would be a straight line."
    ]
    b = slope(sizes)
    if b is not None:
        k = sum(1 for s in sizes if s.median is not None)
        lines.append(
            f"A straight line through the {k} medians has slope {b:.1f} (time growing like "
            f"n^{b:.1f}). {k} points fix that loosely and cannot tell a power law from an "
            "exponential, and at the small sizes the solver's start-up is part of the time."
        )
    return "\n".join(lines)


def _ticks(lo: float, hi: float) -> list[float]:
    """1, 2, 5 steps of each decade inside [lo, hi]."""
    out: list[float] = []
    for e in range(math.floor(math.log10(lo)) - 1, math.ceil(math.log10(hi)) + 1):
        out.extend(m * 10.0**e for m in (1, 2, 5))
    return [t for t in out if lo * 0.999 <= t <= hi * 1.001]


def render(sizes: list[Runs], title: str) -> bytes:
    """The plot as a PNG. `sizes` must not be empty."""
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.load_default(size=18)
        small = ImageFont.load_default(size=14)
    except TypeError:  # a Pillow built without FreeType has only the small bitmap font
        font = small = ImageFont.load_default()
    w, h = SIZE
    x0, y0, x1, y1 = 76, 64, w - 36, h - 62
    ns = [s.n for s in sizes]
    times = [t for s in sizes for t in s.solved]
    limits = sorted({s.timeout_s for s in sizes if s.unsolved and s.timeout_s > 0})
    t_lo = min([*times, *limits, 1.0]) / 1.6
    t_hi = max([*times, *limits, t_lo * 10]) * 1.6
    n_lo, n_hi = min(ns) / 1.25, max(ns) * 1.25

    def px(n: float) -> float:
        return x0 + (x1 - x0) * math.log(n / n_lo) / math.log(n_hi / n_lo)

    def py(t: float) -> float:
        return y1 - (y1 - y0) * math.log(t / t_lo) / math.log(t_hi / t_lo)

    img = Image.new("RGB", SIZE, SURFACE)
    d = ImageDraw.Draw(img, "RGBA")
    d.text((x0, 18), title[:70], fill=INK, font=font)
    y_ticks = _ticks(t_lo, t_hi)
    if len(y_ticks) > 7:
        y_ticks = [t for t in y_ticks if round(math.log10(t), 6).is_integer()]
    for t in y_ticks:
        d.line([(x0, py(t)), (x1, py(t))], fill=GRID, width=1)
        label = f"{t:g}"
        d.text((x0 - 10 - d.textlength(label, font=small), py(t) - 8), label, fill=DIM, font=small)
    for n in ns:
        label = str(n)
        d.text((px(n) - d.textlength(label, font=small) / 2, y1 + 10), label, fill=DIM, font=small)
        d.line([(px(n), y1), (px(n), y1 + 5)], fill=DIM, width=1)
    d.line([(x0, y1), (x1, y1)], fill=DIM, width=1)
    d.text((x0, y1 + 32), "variables in the formula", fill=DIM, font=small)
    d.text((x0 - 60, y0 - 22), "seconds to a verified answer", fill=DIM, font=small)

    for limit in limits:
        y = py(limit)
        for dash in range(x0, x1, 12):
            d.line([(dash, y), (dash + 6, y)], fill=DIM, width=1)
        label = f"time limit {limit:g} s (rings: the runs that hit it)"
        d.text((x0 + 6, y - 20), label, fill=DIM, font=small)
    dot = (*SERIES, 150)
    for s in sizes:
        x: float = px(s.n)
        for t in s.solved:
            d.ellipse((x - 4, py(t) - 4, x + 4, py(t) + 4), fill=dot)
        if s.unsolved and s.timeout_s > 0:
            y = py(s.timeout_s)
            d.ellipse((x - 6, y - 6, x + 6, y + 6), outline=INK, width=2)
            label = f"{s.unsolved} of {s.unsolved + len(s.solved)}"
            d.text((x - d.textlength(label, font=small) / 2, y + 10), label, fill=DIM, font=small)
    med = [(px(s.n), py(s.median)) for s in sizes if s.median is not None]
    if len(med) > 1:
        d.line(med, fill=SERIES, width=2)
    for x, y in med:
        d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=SURFACE)  # a ring of the surface
        d.ellipse((x - 5, y - 5, x + 5, y + 5), fill=SERIES)
    if med:
        x, y = med[-1]
        label = "median"
        lx = min(x + 12, x1 - d.textlength(label, font=small))
        d.text((lx, y + 8), label, fill=INK, font=small)
    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()
