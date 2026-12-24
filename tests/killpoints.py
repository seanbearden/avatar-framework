"""A lane killed at every step, then run again from what it saved (test_kill_*.py).

Cloud Run may stop a job at any moment and start it again. `sweep` runs a lane once to count its
steps (each outside effect, each library save), then for every step N, once just before it and
once just after it: a fresh world, the lane stopped at step N by `Killed`, a `BaseException` that
no `except Exception` hides, what the library had not saved thrown away as a dead process loses
it, and the lane run again to its end. The test's `check` then looks at the world: a public post
or a paid call never twice, a push at least once.

An outside effect is a method of a fake, named as (object, attribute). A library save is a commit
of a SQLite connection opened while the lane runs that had something to save.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, TypeVar

import pytest

W = TypeVar("W")
When = Literal["before", "after"]


class Killed(BaseException):
    """The process stopped. Not an `Exception`, so the lane's own error handling cannot catch it."""


@dataclass(frozen=True)
class Kill:
    n: int  # the step, counted from 1
    when: When
    step: str  # what the step was, for the failure message

    def __str__(self) -> str:
        return f"killed {self.when} step {self.n} ({self.step})"


@dataclass
class _Counter:
    kill_at: int | None = None
    when: When = "before"
    steps: list[str] = field(default_factory=list)
    connections: list[sqlite3.Connection] = field(default_factory=list)
    fired: Kill | None = None

    def step(self, name: str, act: Callable[[], Any]) -> Any:
        self.steps.append(name)
        n = len(self.steps)
        if n != self.kill_at:
            return act()
        self.fired = Kill(n, self.when, name)
        if self.when == "before":
            raise Killed(str(self.fired))
        act()
        raise Killed(str(self.fired))


def _connection_class(counter: _Counter) -> type[sqlite3.Connection]:
    class Counted(sqlite3.Connection):
        def commit(self) -> None:
            if not self.in_transaction:
                return super().commit()
            return counter.step("library save", super().commit)

        def __exit__(self, kind: Any, value: Any, tb: Any) -> Any:
            if kind is not None or not self.in_transaction:
                return super().__exit__(kind, value, tb)
            return counter.step(
                "library save", lambda: super(Counted, self).__exit__(None, None, None)
            )

    return Counted


@contextmanager
def _counting(counter: _Counter, effects: Sequence[tuple[object, str]]) -> Iterator[None]:
    connect = sqlite3.connect
    counted = _connection_class(counter)

    def connect_counted(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        kwargs.setdefault("factory", counted)
        db = connect(*args, **kwargs)
        counter.connections.append(db)
        return db

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sqlite3, "connect", connect_counted)
        for obj, name in effects:
            real = getattr(obj, name)
            label = (
                f"{type(obj).__name__}.{name}"
                if not isinstance(obj, type)
                else f"{obj.__name__}.{name}"
            )

            def wrapped(*args: Any, _real: Any = real, _label: str = label, **kwargs: Any) -> Any:
                return counter.step(_label, lambda: _real(*args, **kwargs))

            mp.setattr(obj, name, wrapped)
        yield


def _die(counter: _Counter) -> None:
    """What a killed process leaves: only what was committed."""
    for db in counter.connections:
        try:
            if db.in_transaction:
                db.rollback()
            db.close()
        except sqlite3.Error:
            pass


@dataclass
class Sweep(Generic[W]):
    steps: list[str]  # the steps of an unkilled run, in order
    kills: list[Kill]  # every kill that fired


def run_once(
    world: W,
    run: Callable[[W], Any],
    effects: Callable[[W], Sequence[tuple[object, str]]],
    *,
    kill_at: int | None = None,
    when: When = "before",
) -> tuple[list[str], Kill | None]:
    """Run the lane once, killed at step `kill_at` if it gets there. Returns its steps and the kill."""
    counter = _Counter(kill_at=kill_at, when=when)
    try:
        with _counting(counter, effects(world)):
            run(world)
    except Killed:
        assert counter.fired is not None
    finally:
        _die(counter)
    return counter.steps, counter.fired


def sweep(
    setup: Callable[[], W],
    run: Callable[[W], Any],
    effects: Callable[[W], Sequence[tuple[object, str]]],
    check: Callable[[W, Kill | None], None],
    *,
    min_steps: int = 1,
) -> Sweep[W]:
    """Kill the lane before and after each of its steps, run it again, and `check` the world.

    `setup` builds a fresh world (fakes, a library on disk); `run` is one run of the lane, opening
    the library itself; `effects` names the fakes' methods that act outside; `check` is called once
    for the unkilled run (kill None) and once for each kill, after the second run."""
    world = setup()
    steps, _ = run_once(world, run, effects)
    check(world, None)
    assert len(steps) >= min_steps, f"the lane took {len(steps)} steps: {steps}"
    kills: list[Kill] = []
    for n in range(1, len(steps) + 1):
        for when in ("before", "after"):
            world = setup()
            _, kill = run_once(world, run, effects, kill_at=n, when=when)  # type: ignore[arg-type]
            assert kill is not None, f"step {n} {when} never came: the lane is not deterministic"
            run_once(world, run, effects)
            try:
                check(world, kill)
            except AssertionError as e:
                raise AssertionError(f"{kill}: {e}") from e
            kills.append(kill)
    return Sweep(steps, kills)
