"""Run the avatar's merged skills for the scout job (docs/skills.md).

The scout never executes a skill. Each one runs in a process of its own, without the scout's keys,
files or network (skills_room.py), and everything it asks for is answered from here.

Each run, every skill gets a read-only view of the library and, if it lists hosts,
a GET-only fetcher for those hosts. It has `seconds_per_skill` to finish, then its process is killed. What it returns becomes
`skills/<name>.md` in the library bucket; a push line goes to the owner's phone when it differs from
the skill's last one; a report the skill marks public may be quoted by the chat.

A skill that fails three runs in a row is benched: it stops running until its version changes,
and the skill builder (skillsmith.py) sees the failure as a gap to work on.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import select
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field

from . import skills_room
from .caps import SKILL_MAX_FETCHES, SKILL_MAX_MEMORY_MB, SKILL_MAX_SECONDS, SKILLS_MAX_PER_RUN
from .settings import SECTIONS, load_yaml, validated
from .skills.base import SkillError, SkillResult
from .skills_guard import ALLOWED_IMPORTS, GuardError, check_module

STATE_CURSOR = "skills:runtime"
BENCH_AFTER = 3
MAX_FETCH_BYTES = 1_000_000
MAX_ROWS_BYTES = 8_000_000  # one query's answer
MAX_MESSAGE_BYTES = 1_000_000  # anything a skill's room sends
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


# ---- the skills there are ------------------------------------------------------------------------


@dataclass(frozen=True)
class SkillSource:
    """A skill as text, with what the guard read off it. The scout holds skills only like this: no
    line of one is executed outside its room (skills_room.py)."""

    name: str
    text: str
    version: int = 1
    description: str = ""
    hosts: tuple[str, ...] = ()
    refused: str = ""  # why the guard will not have it; then it does not run


def read_skill(name: str, text: str) -> SkillSource:
    """Raises GuardError unless the module is inside the guard's lines."""
    attrs: dict[str, Any] = check_module(name, text)
    version = attrs.get("version", 1)
    if type(version) is not int:
        raise GuardError(f"{name}: `version` must be a whole number")
    return SkillSource(name, text, version, attrs["description"], tuple(attrs["hosts"]))


def installed() -> dict[str, SkillSource]:
    """The skills this image holds, by name."""
    found = {}
    for file in resources.files("research_scout").joinpath("skills").iterdir():
        name = file.name.removesuffix(".py")
        if name == file.name or name == "base" or name.startswith("_"):
            continue
        text = file.read_text(encoding="utf-8")
        try:
            found[name] = read_skill(name, text)
        except GuardError as exc:
            found[name] = SkillSource(name, text, refused=str(exc))
    return found


# ---- the rooms ------------------------------------------------------------------------------------


class _Late(Exception):
    """The skill's time is up."""


def _file(name: str) -> str:
    return resources.files("research_scout").joinpath(name).read_text(encoding="utf-8")


class Room:
    """One process with nothing (skills_room.py), and this end of its pipe. It is stopped from
    here: the kernel kills it, whatever it is doing, and nothing in it has a say."""

    def __init__(self, kind: str, until: float, **start: Any) -> None:
        self.until = until
        self.seconds = max(1, math.ceil(until - time.monotonic()))
        self.proc = subprocess.Popen(  # noqa: S603 - our own interpreter and our own file
            [sys.executable, "-I", "-B", "-c", _file("skills_room.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env={"LANG": "C.UTF-8"},  # none of the scout's keys
            cwd="/",
            start_new_session=True,
        )
        assert self.proc.stdin and self.proc.stdout
        self._in, self._out = self.proc.stdin.fileno(), self.proc.stdout.fileno()
        for fd in (self._in, self._out):
            os.set_blocking(fd, False)
        start |= {"room": kind, "base": _file("skills/base.py"), "seconds": self.seconds}
        try:
            self.send(start | {"memory_mb": SKILL_MAX_MEMORY_MB})
            self.filtered = self.receive().get("ready") is True
        except BaseException:
            self.close()
            raise

    def _wait(self, fd: int, event: int) -> None:
        left = self.until - time.monotonic()
        poll = select.poll()
        poll.register(fd, event)
        if left <= 0 or not poll.poll(left * 1000):
            raise _Late

    def send(self, message: Any) -> None:
        self.send_packed(skills_room.pack(message))

    def send_packed(self, data: bytes) -> None:
        view = memoryview(data)
        while view:
            self._wait(self._in, select.POLLOUT)
            try:
                view = view[os.write(self._in, view) :]
            except BlockingIOError:
                continue
            except BrokenPipeError:
                raise SkillError(self._ended()) from None

    def _exactly(self, n: int) -> bytes:
        got = bytearray()
        while len(got) < n:
            self._wait(self._out, select.POLLIN)
            chunk = os.read(self._out, min(n - len(got), 1 << 16))
            if not chunk:
                raise SkillError(self._ended())
            got += chunk
        return bytes(got)

    def receive_packed(self, most: int) -> bytes:
        head = self._exactly(4)
        size = int.from_bytes(head, "big")
        if size > most:
            raise SkillError(f"it sent a message of {size} bytes; {most} is the most")
        return head + self._exactly(size)

    def receive(self, most: int = MAX_MESSAGE_BYTES) -> dict[str, Any]:
        """Whatever is in the room may have written this, so it is data of an unknown shape."""
        try:
            got = skills_room.unpack(self.receive_packed(most)[4:])
        except (ValueError, RecursionError, TypeError):
            got = None
        if not isinstance(got, dict):
            raise SkillError("it sent something that is not a message")
        return got

    def _ended(self) -> str:
        try:
            code = self.proc.wait(5)
        except subprocess.TimeoutExpired:
            code = 0
        how = f"signal {-code}" if code < 0 else f"exit code {code}"
        return f"its process ended without a result ({how}); the most memory is {SKILL_MAX_MEMORY_MB} MB"

    def close(self) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self.proc.pid, signal.SIGKILL)
        for pipe in (self.proc.stdin, self.proc.stdout):
            if pipe:
                with contextlib.suppress(OSError):
                    pipe.close()
        self.proc.wait()


@dataclass
class LiveContext:
    """What the scout does for a skill in its room: its queries, in a room of their own, and GETs
    to the hosts it lists. The hosts, the limits and the library's path stay on this side."""

    db_path: Path
    hosts: tuple[str, ...]
    now: datetime
    max_fetches: int
    client: httpx.Client | None = None
    seconds: float = SKILL_MAX_SECONDS
    fetched: list[str] = field(default_factory=list)
    until: float = 0.0
    _reader: Room | None = None

    def __post_init__(self) -> None:
        self.until = time.monotonic() + self.seconds

    def query_packed(self, sql: Any, params: Any) -> bytes:
        """The reader's answer as it came, for the skill's room."""
        if self._reader is None:
            db = str(self.db_path.resolve())
            self._reader = Room(
                "reader", self.until, db=db, max_bytes=MAX_ROWS_BYTES, outward=bool(self.hosts)
            )
        self._reader.send({"query": sql, "params": params})
        return self._reader.receive_packed(MAX_ROWS_BYTES + 1000)

    def fetch(self, url: str) -> str:
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.hostname not in self.hosts or parts.port:
            raise SkillError(f"{url} is not on a host this skill lists")
        if len(self.fetched) >= self.max_fetches:
            raise SkillError(f"more than {self.max_fetches} fetches")
        self.fetched.append(url)
        # A server that sends one byte now and then keeps every read inside its own timeout. So the
        # GET runs beside us, and we stop waiting when the skill's time is up.
        got: list[str | Exception] = []

        def work() -> None:
            try:
                got.append(self._get(url))
            except Exception as exc:  # noqa: BLE001 - raised below, in the caller
                got.append(exc)

        thread = threading.Thread(target=work, name="skill-fetch", daemon=True)
        thread.start()
        thread.join(max(0.0, self.until - time.monotonic()))
        if not got:
            raise _Late
        if isinstance(got[0], Exception):
            raise got[0]
        return got[0]

    def _get(self, url: str) -> str:
        client = self.client or httpx.Client(timeout=10, follow_redirects=False)
        body = bytearray()
        try:
            headers = {"User-Agent": "avatar-skill (the owner's AI)"}
            with client.stream("GET", url, headers=headers) as r:
                if r.status_code >= 300:
                    raise SkillError(f"{url}: HTTP {r.status_code}")
                for chunk in r.iter_bytes():
                    body += chunk
                    if len(body) >= MAX_FETCH_BYTES or time.monotonic() > self.until:
                        break
                encoding = r.encoding or "utf-8"
        except httpx.HTTPError as exc:  # it would hand the skill the request and the reply
            raise SkillError(f"{url}: {type(exc).__name__}: {exc}"[:300]) from None
        finally:
            if self.client is None:
                client.close()
        if not body:
            raise SkillError(f"{url}: empty answer")
        return bytes(body[:MAX_FETCH_BYTES]).decode(encoding, "replace")

    def close(self) -> None:
        if self._reader is not None:
            self._reader.close()


def _modules() -> list[str]:
    return sorted(ALLOWED_IMPORTS - {"__future__"})


def _result(got: dict[str, Any]) -> SkillResult:
    text, push, public = got.get("text"), got.get("push"), got.get("public")
    if not isinstance(text, str) or not isinstance(push, str | None) or type(public) is not bool:
        raise SkillError("it did not return a report")
    # Half a surrogate pair is a string that no file and no push can hold.
    text, push = (t and t.encode("utf-8", "replace").decode() for t in (text, push))
    return SkillResult(text or "", push, public).clipped()


def run_in_room(skill: SkillSource, ctx: LiveContext) -> tuple[SkillResult, bool]:
    """Run one skill in a room of its own. Returns its report, and whether the kernel filtered the
    room's system calls."""
    if skill.refused:
        raise SkillError(f"the guard refused it: {skill.refused}")
    room = None
    try:
        room = Room("skill", ctx.until, modules=_modules())
        room.send({"name": skill.name, "source": skill.text, "now": ctx.now.isoformat()})
        while True:
            got = room.receive()
            if "failed" in got:
                raise SkillFailed(str(got["failed"])[:300])
            if "query" in got:
                room.send_packed(ctx.query_packed(got["query"], got.get("params")))
            elif "fetch" in got:
                try:
                    answer = {"value": ctx.fetch(str(got["fetch"]))}
                except (SkillError, ValueError, LookupError) as exc:
                    answer = {"error": str(exc)[:300]}
                room.send(answer)
            else:
                return _result(got), room.filtered
    except _Late:
        raise SkillError(f"took longer than {ctx.seconds:g} s") from None
    finally:
        if room is not None:
            room.close()
        ctx.close()


class SkillFailed(Exception):
    """What the skill itself raised, in its own words."""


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
    skills: dict[str, SkillSource] | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """The scout job's `skills` lane. Same contract as the other watched lanes."""
    now = now or datetime.now(UTC)
    if not cfg.enabled:
        return {"summary": {"enabled": False}}
    skills = installed() if skills is None else skills
    state = _state(lib)
    per = state.setdefault("skills", {})
    summary: dict[str, Any] = {"ran": [], "failed": {}, "benched": [], "public": {}}
    files: dict[str, str] = {}
    pushes: list[str] = []
    lib.db.commit()  # the reader must see what this run already wrote
    for name in sorted(skills)[: cfg.max_skills]:
        skill = skills[name]
        s = per.setdefault(name, {})
        if s.get("version") != skill.version:
            s.update(version=skill.version, fails=0, benched=False)
        if s.get("benched"):
            summary["benched"].append(name)
            continue
        ctx = LiveContext(
            Path(lib.path),
            tuple(skill.hosts),
            now,
            cfg.fetches_per_skill,
            client=client,
            seconds=cfg.seconds_per_skill,
        )
        t0 = time.monotonic()
        try:
            out, filtered = run_in_room(skill, ctx)
        except Exception as exc:  # noqa: BLE001 - one bad skill never stops the rest
            s["fails"] = int(s.get("fails", 0)) + 1
            kind = "" if isinstance(exc, SkillFailed) else f"{type(exc).__name__}: "
            s["error"] = f"{kind}{exc}"[:300]
            s["benched"] = s["fails"] >= BENCH_AFTER
            summary["failed"][name] = s["error"]
            continue
        if not filtered:
            summary["no_call_filter"] = True  # the limits held, the kernel's short list did not
        s.update(fails=0, error="", seconds=round(time.monotonic() - t0, 2), ts=now.isoformat())
        summary["ran"].append(name)
        files[f"{REPORT_PREFIX}{name}.md"] = (
            f"<!-- {skill.description} | v{skill.version} | {now.isoformat()} -->\n{out.text}\n"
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
