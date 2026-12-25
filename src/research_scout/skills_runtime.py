"""Run the avatar's merged skills inside the scout job (docs/skills.md).

Each run, every registered skill gets a read-only view of the library and, if it lists hosts,
a GET-only fetcher for those hosts. It has `SKILL_SECONDS` to finish. What it returns becomes
`skills/<name>.md` in the library bucket; a push line goes to the owner's phone when it differs from
the skill's last one; a report the skill marks public may be quoted by the chat.

A skill that fails three runs in a row is benched: it stops running until its version changes,
and the skill builder (skillsmith.py) sees the failure as a gap to work on.
"""

from __future__ import annotations

import contextlib
import json
import signal
import sqlite3
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field

from .caps import SKILL_MAX_FETCHES, SKILL_MAX_SECONDS, SKILLS_MAX_PER_RUN
from .settings import SECTIONS, load_yaml, validated
from .skills.base import SKILLS, Skill, SkillError, SkillResult, rows, run_with

STATE_CURSOR = "skills:runtime"
BENCH_AFTER = 3
MAX_FETCH_BYTES = 1_000_000
REPORT_PREFIX = "skills/"
PUBLIC_CHARS = 1500


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    seconds_per_skill: int = Field(default=30, ge=1, le=SKILL_MAX_SECONDS)
    max_skills: int = Field(default=SKILLS_MAX_PER_RUN, ge=0, le=SKILLS_MAX_PER_RUN)
    fetches_per_skill: int = Field(default=5, ge=0, le=SKILL_MAX_FETCHES)


def load_run_config(path: Path) -> RunConfig:
    return validated(RunConfig, load_yaml(path), path, section="run", sections=SECTIONS["skills"])


class _Timeout(SkillError):
    pass


@contextlib.contextmanager
def deadline(seconds: int) -> Iterator[None]:
    """SIGALRM after `seconds`, in the main thread only (elsewhere no limit can be enforced)."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def _raise(signum: int, frame: Any) -> None:
        raise _Timeout(f"took longer than {seconds} s")

    old = signal.signal(signal.SIGALRM, _raise)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


@dataclass
class LiveContext:
    """The real context: the library opened read-only, and a fetcher for listed hosts."""

    db_path: Path
    hosts: tuple[str, ...]
    now: datetime
    max_fetches: int
    client: httpx.Client | None = None
    fetched: list[str] = field(default_factory=list)
    _conn: sqlite3.Connection | None = None

    def query(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        if self._conn is None:
            self._conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
            self._conn.execute("PRAGMA query_only = ON")
        return rows(self._conn, sql, params)

    def fetch(self, url: str) -> str:
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.hostname not in self.hosts or parts.port:
            raise SkillError(f"{url} is not on a host this skill lists")
        if len(self.fetched) >= self.max_fetches:
            raise SkillError(f"more than {self.max_fetches} fetches")
        self.fetched.append(url)
        client = self.client or httpx.Client(timeout=10, follow_redirects=False)
        r = client.get(url, headers={"User-Agent": "avatar-skill (the owner's AI)"})
        if r.status_code >= 300:
            raise SkillError(f"{url}: HTTP {r.status_code}")
        if not r.content:
            raise SkillError(f"{url}: empty answer")
        body = r.content[:MAX_FETCH_BYTES]
        return body.decode(r.encoding or "utf-8", "replace")

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()


class _Handle:
    """What a skill is given: the time, `query` and `fetch`. Its own code runs with this object in
    hand, so the hosts, the limits, the library's path and the HTTP client are not on it."""

    __slots__ = ("fetch", "now", "query")

    def __init__(self, ctx: LiveContext) -> None:
        def query(sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
            return ctx.query(sql, params)

        def fetch(url: str) -> str:
            return ctx.fetch(url)

        self.now, self.query, self.fetch = ctx.now, query, fetch


def _state(lib: Any) -> dict[str, Any]:
    raw = lib.get_cursor(STATE_CURSOR)
    try:
        data = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        data = {}
    return data if isinstance(data, dict) else {}


def benched(lib: Any) -> dict[str, dict[str, Any]]:
    """Skills that stopped running, with their last error (for the skill builder)."""
    return {
        n: s
        for n, s in (_state(lib).get("skills") or {}).items()
        if isinstance(s, dict) and s.get("benched")
    }


def run_skills(
    lib: Any,
    cfg: RunConfig,
    *,
    now: datetime | None = None,
    skills: dict[str, type[Skill]] | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """The scout job's `skills` lane. Same contract as the other watched lanes."""
    now = now or datetime.now(UTC)
    if not cfg.enabled:
        return {"summary": {"enabled": False}}
    skills = SKILLS if skills is None else skills
    state = _state(lib)
    per = state.setdefault("skills", {})
    summary: dict[str, Any] = {"ran": [], "failed": {}, "benched": [], "public": {}}
    files: dict[str, str] = {}
    pushes: list[str] = []
    lib.db.commit()  # the read-only connection must see what this run already wrote
    for name in sorted(skills)[: cfg.max_skills]:
        cls = skills[name]
        s = per.setdefault(name, {})
        if s.get("version") != cls.version:
            s.update(version=cls.version, fails=0, benched=False)
        if s.get("benched"):
            summary["benched"].append(name)
            continue
        ctx = LiveContext(
            Path(lib.path), tuple(cls.hosts), now, cfg.fetches_per_skill, client=client
        )
        t0 = time.monotonic()
        try:
            with deadline(cfg.seconds_per_skill):
                out: SkillResult = run_with(cls, _Handle(ctx))
        except Exception as exc:  # noqa: BLE001 - one broken skill never stops the others
            s["fails"] = int(s.get("fails", 0)) + 1
            s["error"] = f"{type(exc).__name__}: {exc}"[:300]
            s["benched"] = s["fails"] >= BENCH_AFTER
            summary["failed"][name] = s["error"]
            continue
        finally:
            ctx.close()
        s.update(fails=0, error="", seconds=round(time.monotonic() - t0, 2), ts=now.isoformat())
        summary["ran"].append(name)
        files[f"{REPORT_PREFIX}{name}.md"] = (
            f"<!-- {cls.description} | v{cls.version} | {now.isoformat()} -->\n{out.text}\n"
        )
        if out.public:
            summary["public"][name] = out.text[:PUBLIC_CHARS]
        if out.push and out.push != s.get("last_push"):
            s["last_push"] = out.push
            pushes.append(f"{name}: {out.push}")
    lib.set_cursor(STATE_CURSOR, json.dumps(state, sort_keys=True))
    if summary["failed"]:
        summary["errors"] = summary["failed"]
    result: dict[str, Any] = {"summary": summary, "files": files, "where": REPORT_PREFIX}
    if pushes:
        more = f"\n(and {len(pushes) - 3} more)" if len(pushes) > 3 else ""
        result["push"] = ("The avatar's skills", "\n".join(pushes[:3]) + more)
    return result
