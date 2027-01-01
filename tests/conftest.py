"""Shared by every test: SQLite files that do not wait for the disk, and new libraries copied from
one that is ready.

A library is some fifty migrations, each its own commit, and SQLite waits for the disk at every
commit so that a power cut cannot lose it. No test cuts the power, and the files are thrown away.
Everything else about a commit (what is stored, what another connection sees) stays the same.
"""

from __future__ import annotations

import socket
import sqlite3
import sys
from collections.abc import Iterator
from typing import Any

import pytest

from research_scout import library

_connect = sqlite3.connect


def _connect_without_waiting(*args: Any, **kwargs: Any) -> sqlite3.Connection:
    db = _connect(*args, **kwargs)
    db.execute("PRAGMA synchronous = OFF")
    return db


sqlite3.connect = _connect_without_waiting

_migrate = library.Library.migrate
_steps = library.MIGRATIONS
_ready: list[sqlite3.Connection] = []


def _migrate_by_copy(self: library.Library) -> int:
    """An empty file gets the tables of one library that went through every migration, in 1 ms and
    not 17: the tests open thousands. A file with anything in it, or other migrations than the
    real ones, takes the real way (test_migrations.py takes it always)."""
    if (
        library.MIGRATIONS is not _steps
        or self.db.execute("SELECT 1 FROM sqlite_master").fetchone()
    ):
        return _migrate(self)
    if not _ready:
        first = library.Library.__new__(library.Library)
        first.db = _connect(":memory:", check_same_thread=False)
        _migrate(first)
        _ready.append(first.db)
    _ready[0].backup(self.db)
    return self.schema_version()


library.Library.migrate = _migrate_by_copy  # type: ignore[method-assign]


@pytest.fixture
def real_migrations(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(library.Library, "migrate", _migrate)


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Refuse every name lookup and connection, and fail the test that tried one.

    Refusing is not enough: parts of the scout catch any error and carry on, so each attempt is
    also noted and checked when the test ends. Yields the notes."""
    attempts: list[str] = []

    def refuse(*args: Any, **_: Any) -> None:
        attempts.append(repr(args))
        raise OSError("a test tried to use the network")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    yield attempts
    assert not attempts, f"a test tried to use the network: {attempts}"


@pytest.fixture(autouse=True)
def nobody_in_the_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """A new line in front of the models at home for every test: whose turn it is depends on the
    model that was asked last, and on a clock that some tests replace."""
    if agent := sys.modules.get("research_scout.reader_agent"):
        monkeypatch.setattr(agent, "TURNS", agent.Line())
