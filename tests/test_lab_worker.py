"""The lab's solvers (lab_worker.py) against brute force, its generators, and its limits."""

from __future__ import annotations

import itertools
import json
import random
import subprocess
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from research_scout import lab_worker

FAR = float("inf")
THRESHOLD = {"kind": "threshold", "seed": 3, "n": 12, "alphas": [3.0, 5.0], "instances": 4}
SCALING = {"kind": "scaling", "seed": 3, "ns": [20, 30], "alpha": 4.0, "instances": 3,
           "max_flips": 2000}  # fmt: skip


def satisfied(clauses: Sequence[tuple[int, ...]], value: Sequence[bool]) -> bool:
    return all(any(value[abs(x)] == (x > 0) for x in c) for c in clauses)


def brute_force(n: int, clauses: Sequence[tuple[int, ...]]) -> bool:
    return any(
        satisfied(clauses, (False, *bits)) for bits in itertools.product((False, True), repeat=n)
    )


class Watched(list[tuple[int, ...]]):
    """A formula that notes the assignment `walksat` works on. It returns only the number of
    flips, so the list is taken from its frame as it first reads the clauses, and then changes
    in place until it returns."""

    value: list[bool]

    def __iter__(self) -> Iterator[tuple[int, ...]]:
        caller = sys._getframe(1)
        if caller.f_code is lab_worker.walksat.__code__:
            self.value = caller.f_locals["value"]
        return super().__iter__()


@pytest.mark.parametrize("k", [3, 4, 5])
def test_both_solvers_against_brute_force_on_many_small_formulas(k: int) -> None:
    rng = random.Random(k)
    threshold = {3: 4.3, 4: 9.9, 5: 21.1}[k]
    seen = set()
    for _ in range(150):
        n = rng.randint(k, 7)
        clauses = lab_worker.random_ksat(n, k, threshold * rng.uniform(0.5, 2.0), rng)
        truth = brute_force(n, clauses)
        seen.add(truth)
        assert lab_worker.dpll(clauses, FAR) is truth, clauses
        watched = Watched(clauses)
        flips = lab_worker.walksat(n, watched, rng, 300, FAR)
        if flips is not None:
            assert truth and satisfied(clauses, watched.value), clauses
        else:
            assert not truth, clauses  # at this size it finds every solvable one
    assert seen == {True, False}


def test_dpll_and_walksat_on_formulas_made_by_hand() -> None:
    every = [(a, b * 2, c * 3) for a, b, c in itertools.product((1, -1), repeat=3)]
    assert lab_worker.dpll(every, FAR) is False
    assert lab_worker.dpll(every[1:], FAR) is True
    assert lab_worker.dpll([], FAR) is True
    assert lab_worker.walksat(3, every, random.Random(1), 200, FAR) is None
    assert lab_worker.walksat(3, [], random.Random(1), 0, FAR) == 0


@pytest.mark.parametrize(("n", "k", "alpha"), [(3, 3, 1.0), (20, 3, 4.27), (9, 4, 0.5),
                                               (11, 5, 7.3), (10, 3, 0.0)])  # fmt: skip
def test_generators_give_the_clause_count_and_width_asked_for(n: int, k: int, alpha: float) -> None:
    rng = random.Random(8)
    made = [lab_worker.random_ksat(n, k, alpha, rng)]
    if k == 3:
        made += [lab_worker.random_3sat(n, alpha, rng)]
        made += [lab_worker.planted_3sat(n, alpha, 0.1, rng)[0]]
    for clauses in made:
        assert len(clauses) == round(alpha * n)
        for c in clauses:
            variables = {abs(x) for x in c}
            assert len(c) == len(variables) == k and variables <= set(range(1, n + 1))


@pytest.mark.parametrize("p0", [0.0, 0.08, 0.25])
def test_a_planted_formula_is_satisfied_by_its_planted_assignment(p0: float) -> None:
    for seed in range(100):
        clauses, hidden = lab_worker.planted_3sat(12, 6.0, p0, random.Random(seed))
        assert len(hidden) == 13 and satisfied(clauses, hidden)


@pytest.mark.parametrize(
    "spec",
    [THRESHOLD, SCALING, SCALING | {"p0": 0.08}, SCALING | {"k": 4, "alpha": 8.0}],
    ids=["threshold", "scaling", "planted", "k4"],
)
def test_the_same_seed_gives_the_same_result(spec: dict[str, object]) -> None:
    def result(seed: int) -> dict[str, object]:
        out = lab_worker.run(spec | {"seed": seed})
        assert out.pop("seconds") is not None and out["partial"] is False
        return out

    assert result(3) == result(3)
    formulas = [lab_worker.random_3sat(20, 4.0, random.Random(s)) for s in (3, 3, 4)]
    assert formulas[0] == formulas[1] != formulas[2]


# --- the time limit -------------------------------------------------------------------------


class Clock:
    """A monotonic clock that moves one second each time it is read."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    ticking = Clock()
    monkeypatch.setattr(lab_worker, "time", SimpleNamespace(monotonic=ticking))
    return ticking


def test_the_solvers_give_up_at_their_deadline(clock: Clock) -> None:
    every = [(a, b * 2, c * 3) for a, b, c in itertools.product((1, -1), repeat=3)]
    assert lab_worker.dpll(every, deadline=0.0) is None
    assert lab_worker.walksat(3, every, random.Random(1), 10_000, deadline=2.0) is None
    assert clock.now == 3.0  # read every 1024 flips: stopped at the second look, not the limit


@pytest.mark.parametrize("spec", [THRESHOLD, SCALING], ids=["threshold", "scaling"])
def test_a_run_out_of_time_says_partial_and_keeps_what_it_finished(
    clock: Clock, spec: dict[str, object]
) -> None:
    out: Any = lab_worker.run(spec | {"deadline_s": 0})
    assert out["partial"] is True and len(out["rows"]) == 1
    assert out["rows"][0].get("instances", 0) == 0 and out["rows"][0].get("flips", []) == []

    out = lab_worker.run(spec | {"deadline_s": 8})
    row = out["rows"][-1]
    done = row["instances"] if spec is THRESHOLD else len(row["flips"])
    assert out["partial"] is True and 0 < done + len(out["rows"]) - 1
    assert len(out["rows"]) == 1 or done < spec["instances"]  # type: ignore[operator]


def test_an_instance_the_clock_stopped_is_not_counted_as_unsolved(clock: Clock) -> None:
    spec = SCALING | {"ns": [20], "alpha": 20.0, "max_flips": 100_000, "deadline_s": 3}
    out: Any = lab_worker.run(spec)
    assert out["partial"] is True and out["rows"][0]["flips"] == []


def test_the_flip_limit_is_not_the_time_limit() -> None:
    out: Any = lab_worker.run(SCALING | {"ns": [10], "alpha": 20.0, "max_flips": 50})
    assert out["partial"] is False and out["rows"][0]["flips"] == [None, None, None]


# --- a wrong spec ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spec", "error"),
    [
        ({}, KeyError),
        (SCALING | {"kind": "nonsense"}, ValueError),
        ({k: v for k, v in SCALING.items() if k != "seed"}, KeyError),
        ({k: v for k, v in SCALING.items() if k != "instances"}, KeyError),
        ({k: v for k, v in SCALING.items() if k != "max_flips"}, KeyError),
        ({k: v for k, v in THRESHOLD.items() if k != "alphas"}, KeyError),
        (SCALING | {"seed": "one"}, ValueError),
        (SCALING | {"k": 2}, ValueError),
        (SCALING | {"k": 6}, ValueError),
        (SCALING | {"k": 4, "p0": 0.08}, ValueError),
        (SCALING | {"p0": 0.3}, ValueError),
        (SCALING | {"p0": -0.1}, ValueError),
        (SCALING | {"ns": [2]}, ValueError),
        (THRESHOLD | {"n": 2}, ValueError),
    ],
)
def test_a_wrong_spec_raises(spec: dict[str, object], error: type[Exception]) -> None:
    with pytest.raises(error):
        lab_worker.run(spec)


@pytest.mark.parametrize("stdin", ["not json", json.dumps({"kind": "nonsense"})])
def test_as_a_process_a_wrong_spec_exits_with_an_error_and_no_result(stdin: str) -> None:
    done = subprocess.run(
        [sys.executable, "-I", str(Path(lab_worker.__file__))],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert done.returncode != 0 and done.stdout == "" and "Error" in done.stderr
