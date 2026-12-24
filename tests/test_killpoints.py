"""The helper that kills a lane at every step (killpoints.py) finds every step and only those."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pytest
from killpoints import Kill, Killed, run_once, sweep

from research_scout.library import Library


@dataclass
class Phone:
    pushes: list[str] = field(default_factory=list)

    def push(self, text: str) -> None:
        self.pushes.append(text)


@dataclass
class World:
    path: Path
    phone: Phone = field(default_factory=Phone)


def _lane(w: World, *, mark_first: bool) -> None:
    """Pushes once, marked in the library before or after the push."""
    lib = Library(w.path)
    try:
        if lib.get_cursor("pushed"):
            return
        if mark_first:
            lib.set_cursor("pushed", "1")
            w.phone.push("hello")
        else:
            w.phone.push("hello")
            lib.set_cursor("pushed", "1")
    finally:
        lib.close()


def _setup(tmp_path: Path) -> object:
    n = iter(range(1000))
    return lambda: World(tmp_path / f"{next(n)}.sqlite")


def test_steps_are_the_effects_and_the_saves(tmp_path: Path) -> None:
    w = World(tmp_path / "a.sqlite")
    steps, kill = run_once(w, lambda w: _lane(w, mark_first=False), lambda w: [(w.phone, "push")])
    assert steps == ["Phone.push", "library save"]
    assert kill is None and w.phone.pushes == ["hello"]
    # a second run has nothing to save and nothing to send
    steps, _ = run_once(w, lambda w: _lane(w, mark_first=False), lambda w: [(w.phone, "push")])
    assert steps == []


def test_a_kill_is_no_exception_and_loses_what_was_not_saved(tmp_path: Path) -> None:
    assert not issubclass(Killed, Exception)
    w = World(tmp_path / "a.sqlite")
    _, kill = run_once(
        w, lambda w: _lane(w, mark_first=True), lambda w: [(w.phone, "push")], kill_at=1
    )
    assert kill == Kill(1, "before", "library save")
    lib = Library(w.path)
    assert lib.get_cursor("pushed") is None
    lib.close()


def test_push_after_the_mark_can_be_lost(tmp_path: Path) -> None:
    def check(w: World, kill: Kill | None) -> None:
        assert w.phone.pushes == ["hello"]

    with pytest.raises(AssertionError, match="killed after step 1 .library save.: "):
        sweep(
            _setup(tmp_path),
            lambda w: _lane(w, mark_first=True),
            lambda w: [(w.phone, "push")],
            check,
        )  # type: ignore[arg-type]


def test_push_before_the_mark_comes_at_least_once(tmp_path: Path) -> None:
    def check(w: World, kill: Kill | None) -> None:
        assert 1 <= len(w.phone.pushes) <= 2

    done = sweep(
        _setup(tmp_path), lambda w: _lane(w, mark_first=False), lambda w: [(w.phone, "push")], check
    )  # type: ignore[arg-type]
    assert len(done.kills) == 4
