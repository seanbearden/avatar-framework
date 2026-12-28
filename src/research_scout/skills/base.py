"""What a skill is, and the only things it can reach.

A skill is a class with a name, a one-line description, the gap it was written for, the hosts
it may read (often none) and a `run(ctx)` that returns a `SkillResult`. Everything outside the
skill comes through `ctx`:

- `ctx.query(sql, params)`: read-only SQL on the library (SELECT or WITH only; the connection
  is opened read-only, so a write fails whatever the SQL says). At most `MAX_ROWS` rows.
- `ctx.fetch(url)`: one HTTPS GET to a host the skill lists in `hosts`, text only, size- and
  count-limited. No cookies, no credentials, no redirects to other hosts.
- `ctx.now`: the time of the run, timezone-aware.

A query or a fetch that fails raises `SkillError`.

There is no model call, no file system, no environment, no secret and no other part of the
avatar here, and the guard refuses a skill that imports one. Skills report; they do not act.

A skill runs in a process of its own (skills_room.py) with a limit on its time (30 seconds) and its
memory (128 MB), after which it is killed. What it prints goes nowhere.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, ClassVar, Protocol

MAX_ROWS = 5000
# What a skill that reads a website may read of the library: what the scout found in public, and
# how it scored. A fetched address can carry words out, and the library also holds the owner's answers,
# people and figures. A table that is not named here is refused, so a new one starts private.
OUTWARD_TABLES: dict[str, frozenset[str]] = {  # table: the columns kept back
    "items": frozenset(),
    "sightings": frozenset(),
    "judgements": frozenset({"payload", "problem_id"}),  # these say what he cares about
    "escalations": frozenset(),
    "held_items": frozenset(),
    "figures": frozenset(),
    "lab_runs": frozenset(),
    "model_prices": frozenset(),
    "json_each": frozenset(),
    "json_tree": frozenset(),
}
MAX_TEXT = 8000
MAX_PUSH = 200


class SkillError(RuntimeError):
    """A skill asked for something it may not have (a host it did not list, a write)."""


@dataclass(frozen=True)
class SkillResult:
    text: str  # Markdown, the skill's report; kept in the library bucket under skills/
    push: str | None = None  # one line for the owner's phone, only when something changed
    public: bool = False  # True if the text holds nothing private: then the chat may quote it

    def clipped(self) -> SkillResult:
        push = self.push.strip()[:MAX_PUSH] if self.push and self.push.strip() else None
        return SkillResult(self.text[:MAX_TEXT], push, bool(self.public))


class Context(Protocol):
    now: datetime

    def query(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]: ...

    def fetch(self, url: str) -> str: ...


class Skill:
    name: ClassVar[str]
    version: ClassVar[int] = 1
    description: ClassVar[str]
    gap: ClassVar[str] = ""  # the gap key it was drafted for (skillsmith.py), "" if by hand
    hosts: ClassVar[tuple[str, ...]] = ()

    def run(self, ctx: Context) -> SkillResult:  # pragma: no cover - interface
        raise NotImplementedError


SKILLS: dict[str, type[Skill]] = {}


def register(cls: type[Skill]) -> type[Skill]:
    name = getattr(cls, "name", "")
    if not name or name in SKILLS:
        raise ValueError(f"skill name {name!r} is missing or taken")
    SKILLS[name] = cls
    return cls


def check_sql(sql: str) -> None:
    head = sql.lstrip().split(None, 1)[0].upper() if sql.strip() else ""
    if head not in ("SELECT", "WITH") or ";" in sql.strip().rstrip(";"):
        raise SkillError("only one SELECT (or WITH ... SELECT) statement")


def rows(conn: sqlite3.Connection, sql: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
    check_sql(sql)
    cur = conn.execute(sql, params)
    names = [d[0] for d in cur.description or ()]
    return [dict(zip(names, r, strict=True)) for r in cur.fetchmany(MAX_ROWS)]


def outward_only(conn: sqlite3.Connection) -> None:
    """From here on this connection reads OUTWARD_TABLES and nothing else."""

    def may(action: int, a: str | None, b: str | None, _db: str | None, _by: str | None) -> int:
        if action == sqlite3.SQLITE_READ:
            kept = OUTWARD_TABLES.get(a or "")
            return sqlite3.SQLITE_DENY if kept is None or (b or "") in kept else sqlite3.SQLITE_OK
        allowed = (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE)
        return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY

    conn.set_authorizer(may)


def library_for_tests() -> sqlite3.Connection:
    """An empty library in memory with the real schema, for a skill's tests to fill."""
    from ..library import Library

    return Library(":memory:").db


@dataclass
class FakeContext:
    """For a skill's tests: a library connection the test filled, and canned pages by URL."""

    db: sqlite3.Connection = field(default_factory=library_for_tests)
    pages: dict[str, str] = field(default_factory=dict)
    now: datetime = field(default_factory=lambda: datetime(2026, 12, 21, 12, tzinfo=UTC))
    hosts: tuple[str, ...] = ()
    fetched: list[str] = field(default_factory=list)

    def query(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        if not self.hosts:
            return rows(self.db, sql, params)
        outward_only(self.db)  # as in a real run; the test itself still fills any table
        try:
            return rows(self.db, sql, params)
        finally:
            self.db.set_authorizer(None)

    def fetch(self, url: str) -> str:
        self.fetched.append(url)
        if url not in self.pages:
            raise SkillError(f"no canned page for {url}")
        return self.pages[url]


def run_with(skill: type[Skill], ctx: Context) -> SkillResult:
    """Run one skill on a context and clip what it returns (what the runtime does too)."""
    out = skill().run(ctx)
    if not isinstance(out, SkillResult):
        raise SkillError(f"{skill.name} returned {type(out).__name__}, not SkillResult")
    return out.clipped()


Runner = Callable[[type[Skill], Context], SkillResult]
