"""Shared by every test: SQLite files that do not wait for the disk.

A library is some fifty migrations, each its own commit, and SQLite waits for the disk at every
commit so that a power cut cannot lose it. No test cuts the power, and the files are thrown away.
Everything else about a commit (what is stored, what another connection sees) stays the same.
"""

from __future__ import annotations

import socket
import sqlite3
from collections.abc import Iterator
from typing import Any

import pytest

_connect = sqlite3.connect


def _connect_without_waiting(*args: Any, **kwargs: Any) -> sqlite3.Connection:
    db = _connect(*args, **kwargs)
    db.execute("PRAGMA synchronous = OFF")
    return db


sqlite3.connect = _connect_without_waiting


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
