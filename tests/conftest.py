"""Shared by every test: SQLite files that do not wait for the disk.

A library is some fifty migrations, each its own commit, and SQLite waits for the disk at every
commit so that a power cut cannot lose it. No test cuts the power, and the files are thrown away.
Everything else about a commit (what is stored, what another connection sees) stays the same.
"""

from __future__ import annotations

import sqlite3
from typing import Any

_connect = sqlite3.connect


def _connect_without_waiting(*args: Any, **kwargs: Any) -> sqlite3.Connection:
    db = _connect(*args, **kwargs)
    db.execute("PRAGMA synchronous = OFF")
    return db


sqlite3.connect = _connect_without_waiting
