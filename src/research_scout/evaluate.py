"""Compare two judge versions on the same library items.

This is the selection step of "evolution": a challenger is only worth promoting if it ranks the
items the owner rated useful above the ones he did not, better than the champion does.

* Spearman rho and top-k overlap say how *different* two versions are. They say nothing about
  which is better.
* AUC against the owner's ratings says which is *better*: AUC = P(score(useful) > score(not useful)),
  ties counting half. 0.5 is chance. With n+ useful and n- not-useful ratings its standard error
  under the null is sqrt((n+ + n- + 1) / (12 n+ n-)) (Mann-Whitney), so with 10 and 10 it is
  about 0.13: differences smaller than ~0.26 between judges are noise at that sample size.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def _ranks(xs: list[float]) -> list[float]:
    """Average ranks (1-based), ties share the mean rank."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(a: list[float], b: list[float]) -> float | None:
    if len(a) != len(b) or len(a) < 2:
        return None
    ra, rb = _ranks(a), _ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=True))
    va = sum((x - ma) ** 2 for x in ra)
    vb = sum((y - mb) ** 2 for y in rb)
    if va == 0 or vb == 0:
        return None
    return cov / math.sqrt(va * vb)


def auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def auc_null_se(n_pos: int, n_neg: int) -> float | None:
    if n_pos == 0 or n_neg == 0:
        return None
    return math.sqrt((n_pos + n_neg + 1) / (12 * n_pos * n_neg))


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% by default).

    Inverts the normal test |p_hat - p| <= z * sqrt(p(1-p)/n) for p, which keeps the interval
    inside [0, 1] and behaves at p_hat = 0 or 1, where the plain p_hat +/- z*se interval
    collapses to a point.
    """
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass(frozen=True)
class Comparison:
    n_common: int
    spearman: float | None
    top_k: int
    top_k_overlap: float | None
    n_useful: int
    n_not_useful: int
    auc_a: float | None
    auc_b: float | None
    auc_null_se: float | None


def compare(
    a: dict[str, float], b: dict[str, float], labels: dict[str, bool], *, top_k: int = 10
) -> Comparison:
    """`a`, `b`: item id -> score. `labels`: item id -> True if the owner rated it useful."""
    common = sorted(set(a) & set(b))
    rho = spearman([a[i] for i in common], [b[i] for i in common])
    k = min(top_k, len(common))
    overlap = None
    if k:
        top_a = set(sorted(common, key=lambda i: (-a[i], i))[:k])
        top_b = set(sorted(common, key=lambda i: (-b[i], i))[:k])
        overlap = len(top_a & top_b) / k
    pos = [i for i in common if labels.get(i) is True]
    neg = [i for i in common if labels.get(i) is False]
    return Comparison(
        n_common=len(common),
        spearman=rho,
        top_k=k,
        top_k_overlap=overlap,
        n_useful=len(pos),
        n_not_useful=len(neg),
        auc_a=auc([a[i] for i in pos], [a[i] for i in neg]),
        auc_b=auc([b[i] for i in pos], [b[i] for i in neg]),
        auc_null_se=auc_null_se(len(pos), len(neg)),
    )
