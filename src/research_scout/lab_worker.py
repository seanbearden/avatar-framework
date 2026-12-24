"""The lab's worker: runs one experiment and prints the result as JSON.

It is run as a file in its own process (`python -I lab_worker.py`), with an empty environment,
so it must import nothing but the standard library and nothing from this package. It reads one
JSON spec on stdin, never opens a file or a socket, and stops by itself at `deadline_s`,
reporting what it finished (`partial: true`).

Experiments on uniform random 3-SAT (each clause: three distinct variables, each negated
with probability 1/2; m = round(alpha * n) clauses):

    threshold  for each alpha, how many of `instances` formulas a complete solver (DPLL with
               unit propagation) finds satisfiable
    scaling    for each n, how many flips WalkSAT (Selman, Kautz, Cohen 1994; noise 0.5)
               needs to satisfy each of `instances` formulas at one alpha, cut off at max_flips

With `p0` in a scaling spec the formulas are planted-solution ones instead (`planted_3sat`):
every formula has a solution by construction, so a run that does not finish is the solver's
failure and never the formula's.
"""

from __future__ import annotations

import json
import random
import sys
import time
from collections.abc import Sequence

Clause = tuple[int, int, int]


def random_3sat(n: int, alpha: float, rng: random.Random) -> list[Clause]:
    out: list[Clause] = []
    for _ in range(round(alpha * n)):
        a, b, c = rng.sample(range(1, n + 1), 3)
        out.append(
            (
                a if rng.random() < 0.5 else -a,
                b if rng.random() < 0.5 else -b,
                c if rng.random() < 0.5 else -c,
            )
        )
    return out


def random_ksat(n: int, k: int, alpha: float, rng: random.Random) -> list[tuple[int, ...]]:
    """Uniform random k-SAT: each clause is k distinct variables, each negated with
    probability 1/2. Separate from `random_3sat` so that function's formulas, and the stored
    results that came from them, stay exactly what they were."""
    return [
        tuple(v if rng.random() < 0.5 else -v for v in rng.sample(range(1, n + 1), k))
        for _ in range(round(alpha * n))
    ]


def planted_3sat(
    n: int, alpha: float, p0: float, rng: random.Random
) -> tuple[list[Clause], list[bool]]:
    """A formula with a hidden solution, and that solution (index 0 unused).

    Barthel, Hartmann, Leone, Ricci-Tersenghi, Weigt, Zecchina (2002), "Hiding solutions in
    random satisfiability problems". Fix a random assignment. For each clause take three
    distinct variables and choose how many of its literals the assignment makes true:
    all three with probability p0, exactly two with 3*p1, exactly one with 3*p2, where
    p1 = (1 - 4*p0) / 6 and p2 = (1 + 2*p0) / 6, so p0 + 3*p1 + 3*p2 = 1. No clause has zero
    true literals, so the assignment satisfies the formula. These weights make each literal
    agree with the hidden assignment exactly half the time, which is what hides it from a
    count of literal signs. 0 <= p0 <= 1/4.
    """
    if not 0 <= p0 <= 0.25:
        raise ValueError("p0 must be between 0 and 0.25")
    hidden = [False] + [rng.random() < 0.5 for _ in range(n)]
    three = p0
    two = three + (1 - 4 * p0) / 2  # 3 * p1
    out: list[Clause] = []
    for _ in range(round(alpha * n)):
        a, b, c = rng.sample(range(1, n + 1), 3)
        u = rng.random()
        false_count = 0 if u < three else 1 if u < two else 2
        wrong = set(rng.sample(range(3), false_count))
        lits = [
            (v if hidden[v] else -v) if k not in wrong else (-v if hidden[v] else v)
            for k, v in enumerate((a, b, c))
        ]
        out.append((lits[0], lits[1], lits[2]))
    return out, hidden


def _assign(clauses: list[tuple[int, ...]], lit: int) -> list[tuple[int, ...]] | None:
    """The formula with `lit` set true, or None if that empties a clause."""
    out = []
    for c in clauses:
        if lit in c:
            continue
        if -lit in c:
            c = tuple(x for x in c if x != -lit)
            if not c:
                return None
        out.append(c)
    return out


def dpll(clauses: list[tuple[int, ...]], deadline: float) -> bool | None:
    """True if satisfiable, False if not, None if the deadline passed first."""
    stack = [clauses]
    while stack:
        if time.monotonic() > deadline:
            return None
        cur: list[tuple[int, ...]] | None = stack.pop()
        while cur:  # unit propagation
            unit = next((c[0] for c in cur if len(c) == 1), None)
            if unit is None:
                break
            cur = _assign(cur, unit)
        if cur is None:
            continue
        if not cur:
            return True
        counts: dict[int, int] = {}
        for c in cur:
            for x in c:
                counts[x] = counts.get(x, 0) + 1
        lit = max(counts, key=lambda x: (counts[x], -abs(x), x))
        for choice in (-lit, lit):  # the commoner literal is tried first (popped last-in)
            nxt = _assign(cur, choice)
            if nxt is not None:
                stack.append(nxt)
    return False


def walksat(
    n: int, clauses: Sequence[tuple[int, ...]], rng: random.Random, max_flips: int, deadline: float
) -> int | None:
    """Flips used to satisfy the formula, or None if max_flips or the deadline came first."""
    value = [False] + [rng.random() < 0.5 for _ in range(n)]
    occurs: list[list[int]] = [[] for _ in range(n + 1)]
    for i, c in enumerate(clauses):
        for x in c:
            occurs[abs(x)].append(i)
    true_count = [sum(value[abs(x)] == (x > 0) for x in c) for c in clauses]
    unsat = [i for i, t in enumerate(true_count) if t == 0]
    where = {i: k for k, i in enumerate(unsat)}

    def breaks(v: int) -> int:
        # Clauses that flipping v would falsify: those where v is the only true literal.
        return sum(
            1
            for i in occurs[v]
            if true_count[i] == 1 and any(abs(x) == v and value[v] == (x > 0) for x in clauses[i])
        )

    for flips in range(max_flips + 1):
        if not unsat:
            return flips
        if flips % 1024 == 0 and time.monotonic() > deadline:
            return None
        c = clauses[unsat[rng.randrange(len(unsat))]]
        scores = [(breaks(abs(x)), abs(x)) for x in c]
        best = min(s for s, _ in scores)
        if best > 0 and rng.random() < 0.5:
            v = abs(c[rng.randrange(len(c))])
        else:
            v = rng.choice([var for s, var in scores if s == best])
        value[v] = not value[v]
        for i in occurs[v]:
            made_true = any(abs(x) == v and value[v] == (x > 0) for x in clauses[i])
            true_count[i] += 1 if made_true else -1
            if true_count[i] == 0:
                where[i] = len(unsat)
                unsat.append(i)
            elif true_count[i] == 1 and made_true:
                k = where.pop(i)
                last = unsat.pop()
                if last != i:
                    unsat[k] = last
                    where[last] = k
    return None


def run(spec: dict[str, object]) -> dict[str, object]:
    start = time.monotonic()
    deadline = start + float(spec.get("deadline_s", 30))  # type: ignore[arg-type]
    rng = random.Random(int(spec["seed"]))  # type: ignore[call-overload]
    kind = spec["kind"]
    out: dict[str, object] = {"kind": kind, "partial": False}
    instances = int(spec["instances"])  # type: ignore[call-overload]
    if kind == "threshold":
        n = int(spec["n"])  # type: ignore[call-overload]
        rows = []
        for alpha in spec["alphas"]:  # type: ignore[attr-defined]
            sat = done = 0
            for _ in range(instances):
                got = dpll([tuple(c) for c in random_3sat(n, float(alpha), rng)], deadline)
                if got is None:
                    out["partial"] = True
                    break
                done += 1
                sat += got
            rows.append({"alpha": float(alpha), "n": n, "instances": done, "sat": sat})
            if out["partial"]:
                break
        out["rows"] = rows
    elif kind == "scaling":
        alpha = float(spec["alpha"])  # type: ignore[arg-type]
        max_flips = int(spec["max_flips"])  # type: ignore[call-overload]
        p0 = None if spec.get("p0") is None else float(spec["p0"])  # type: ignore[arg-type]
        k = int(spec.get("k", 3))  # type: ignore[call-overload]
        if not 3 <= k <= 5 or (k != 3 and p0 is not None):
            raise ValueError("k is 3, 4 or 5, and planted formulas are 3-SAT only")
        rows = []
        for n in spec["ns"]:  # type: ignore[attr-defined]
            flips: list[int | None] = []
            for _ in range(instances):
                if time.monotonic() > deadline:
                    out["partial"] = True
                    break
                formula: Sequence[tuple[int, ...]]
                if k != 3:
                    formula = random_ksat(int(n), k, alpha, rng)
                elif p0 is None:
                    formula = random_3sat(int(n), alpha, rng)
                else:
                    formula = planted_3sat(int(n), alpha, p0, rng)[0]
                used = walksat(int(n), formula, rng, max_flips, deadline)
                if used is None and time.monotonic() > deadline:
                    out["partial"] = True  # the clock stopped it, not the flip limit
                    break
                flips.append(used)
            row: dict[str, object] = {
                "n": int(n), "alpha": alpha, "max_flips": max_flips, "flips": flips
            }  # fmt: skip
            if p0 is not None:
                row["p0"] = p0
            if k != 3:
                row["k"] = k
            rows.append(row)
            if out["partial"]:
                break
        out["rows"] = rows
    else:
        raise ValueError(f"unknown experiment {kind!r}")
    out["seconds"] = round(time.monotonic() - start, 3)
    return out


if __name__ == "__main__":
    json.dump(run(json.load(sys.stdin)), sys.stdout)
