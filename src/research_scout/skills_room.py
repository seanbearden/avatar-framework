"""The room a skill runs in: a process of its own that has nothing (docs/skills.md, "The room").

The scout never executes a skill. It starts this file's text with `python -I -c` and an empty
environment, and hands the skill's source over a pipe once the room is shut. So this file may
import only the standard library, and nothing of the avatar's.

There are two rooms for each skill. In `skill` its code runs; what it asks of `ctx` goes over the
pipe to the scout, which decides (skills_runtime.py). In `reader` its SQL runs, on the library
opened read-only, because a query can use as much time and memory as any code.

Before either room reads anything a skill wrote, it opens what it will need and then gives up, for
good: the memory above its limit, new files and sockets (a limit of zero open files, so no
metadata server and no `/proc/<scout>/environ`), new processes, and root if it had it. On 64-bit
Intel and AMD Linux, where the scout runs, the kernel also refuses every call but a short list,
signals to the scout included. If a file or a socket still opens after that, it runs nothing.
"""

from __future__ import annotations

import _socket  # a file of its own in many Pythons, so not after `shut`: no file opens then
import base64
import contextlib
import ctypes
import datetime
import importlib
import json
import os
import platform
import resource
import signal
import sqlite3
import struct
import sys
import types
from typing import Any

NOBODY = 65534
PR_SET_PDEATHSIG, PR_SET_SECCOMP, PR_SET_NO_NEW_PRIVS = 1, 22, 38

# Linux system call numbers on x86_64 (arch/x86/entry/syscalls/syscall_64.tbl).
COMPUTE = {
    "read": 0, "write": 1, "close": 3, "fstat": 5, "lseek": 8, "mmap": 9, "mprotect": 10,
    "munmap": 11, "brk": 12, "rt_sigaction": 13, "rt_sigprocmask": 14, "rt_sigreturn": 15,
    "sched_yield": 24, "mremap": 25, "madvise": 28, "nanosleep": 35, "getpid": 39, "exit": 60,
    "gettimeofday": 96, "getrusage": 98, "times": 100, "sigaltstack": 131, "futex": 202,
    "restart_syscall": 219, "clock_gettime": 228, "clock_nanosleep": 230, "exit_group": 231,
    "getrandom": 318,
}  # fmt: skip
SQLITE = {
    "stat": 4, "lstat": 6, "pread64": 17, "access": 21, "fcntl": 72, "getcwd": 79, "getuid": 102,
    "geteuid": 107, "newfstatat": 262, "faccessat": 269, "statx": 332,
}  # fmt: skip


# ---- messages: a length, then JSON ---------------------------------------------------------------


def _plain(value: Any) -> Any:
    if isinstance(value, bytes | bytearray):
        return {"$bytes": base64.b64encode(value).decode()}
    if isinstance(value, datetime.datetime):  # what sqlite3 itself makes of these
        return value.isoformat(" ")
    if isinstance(value, datetime.date):
        return value.isoformat()
    raise TypeError(f"{type(value).__name__} cannot be passed on")


def _bytes(obj: dict[str, Any]) -> Any:
    return base64.b64decode(obj["$bytes"]) if set(obj) == {"$bytes"} else obj


def pack(message: Any) -> bytes:
    body = json.dumps(message, default=_plain).encode()
    return struct.pack(">I", len(body)) + body


def unpack(body: bytes) -> Any:
    return json.loads(body, object_hook=_bytes)


class Pipe:
    """The room's end. Never fd 1: a skill's `print` must not look like a message."""

    def __init__(self) -> None:
        self.inp, self.out = os.dup(0), os.dup(1)
        for fd in (0, 1):
            os.close(fd)
            os.open(os.devnull, os.O_RDWR)
        sys.stdout = sys.stderr = Nowhere()

    def _exactly(self, n: int) -> bytes:
        got = bytearray()
        while len(got) < n:
            chunk = os.read(self.inp, min(n - len(got), 1 << 16))
            if not chunk:
                os._exit(0)  # the scout is done with this room
            got += chunk
        return bytes(got)

    def receive(self) -> Any:
        return unpack(self._exactly(struct.unpack(">I", self._exactly(4))[0]))

    def send(self, message: Any) -> None:
        data = memoryview(pack(message))
        while data:
            data = data[os.write(self.out, data) :]


class Nowhere:
    def write(self, text: str) -> int:
        return len(text)

    def flush(self) -> None: ...


# ---- shutting the room ---------------------------------------------------------------------------


def preload(modules: list[str]) -> list[Any]:
    """Load what a skill may import, and what those modules only read when first used: afterwards
    no file opens. Returned so that it stays loaded."""
    kept: list[Any] = [importlib.import_module(m) for m in modules]
    kept += [importlib.import_module(m) for m in ("_strptime", "html.entities", "pyexpat")]
    folder = os.path.dirname(importlib.import_module("encodings").__file__ or "")
    for file in sorted(os.listdir(folder)):
        if file.endswith(".py") and file not in ("mbcs.py", "oem.py", "__init__.py"):
            with contextlib.suppress(Exception):  # one that this system lacks
                "a".encode(file[:-3])
    importlib.import_module("hashlib").sha256(b"").hexdigest()

    zoneinfo: Any = importlib.import_module("zoneinfo")
    common: Any = importlib.import_module("zoneinfo._common")
    names = frozenset(zoneinfo.available_timezones())
    kept += [zoneinfo.ZoneInfo(n) for n in sorted(names)]
    zoneinfo.available_timezones = lambda: set(names)

    def no_more(key: str) -> Any:
        raise zoneinfo.ZoneInfoNotFoundError(f"No time zone found with key {key}")

    common.load_tzdata = no_more
    zoneinfo.reset_tzpath(())
    return kept


def _filter(libc: Any, allowed: dict[str, int]) -> bool:
    """Let the kernel refuse every system call that is not `allowed`. False where it cannot."""
    if sys.platform != "linux" or platform.machine() != "x86_64" or sys.maxsize < 2**32:
        return False
    load, equal, answer = 0x20, 0x15, 0x06  # BPF_LD|W|ABS, BPF_JMP|JEQ|K, BPF_RET|K
    allow, kill, refuse = 0x7FFF0000, 0x80000000, 0x00050001  # the last: EPERM
    numbers = sorted(allowed.values())
    code = [(load, 0, 0, 4), (equal, 1, 0, 0xC000003E), (answer, 0, 0, kill), (load, 0, 0, 0)]
    code += [(equal, len(numbers) - i, 0, n) for i, n in enumerate(numbers)]
    code += [(answer, 0, 0, refuse), (answer, 0, 0, allow)]
    text = ctypes.create_string_buffer(b"".join(struct.pack("HBBI", *c) for c in code))

    class Program(ctypes.Structure):
        _fields_ = (("len", ctypes.c_ushort), ("filter", ctypes.c_void_p))

    program = Program(len(code), ctypes.addressof(text))
    return bool(libc.prctl(PR_SET_SECCOMP, 2, ctypes.byref(program), 0, 0) == 0)


def shut(memory_mb: int, seconds: int, calls: dict[str, int]) -> bool:
    """Give up everything but computing and the pipe. Returns whether the kernel filters calls."""
    scout = os.getppid()
    with contextlib.suppress(OSError), open("/proc/self/oom_score_adj", "w") as f:
        f.write("1000")  # if the container runs out of memory, this goes first, not the scout
    if os.getuid() == 0:
        os.setgroups([])
        os.setresgid(NOBODY, NOBODY, NOBODY)
        os.setresuid(NOBODY, NOBODY, NOBODY)
    libc: Any = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "linux":
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
        libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)
        if os.getppid() != scout:
            os._exit(0)
    for what, limit in (
        (resource.RLIMIT_AS, memory_mb * 1024 * 1024),
        (resource.RLIMIT_CPU, seconds + 1),
        (resource.RLIMIT_CORE, 0),
        (resource.RLIMIT_FSIZE, 0),
        (resource.RLIMIT_NPROC, 0),
        (resource.RLIMIT_NOFILE, 0),
    ):
        resource.setrlimit(what, (limit, limit))
    filtered = _filter(libc, calls)
    for door in (lambda: os.open("/", os.O_RDONLY), _socket.socket):
        try:
            door()
        except OSError:
            continue
        raise RuntimeError("the room did not shut")
    return filtered


# ---- the two rooms -------------------------------------------------------------------------------


def _package(base: str) -> types.ModuleType:
    """`research_scout.skills.base` from its text, so a skill's `from .base import` finds it."""
    for name in ("research_scout", "research_scout.skills", "research_scout.skills.base"):
        module: Any = types.ModuleType(name)
        module.__package__ = name.removesuffix(".base")
        if not name.endswith(".base"):
            module.__path__ = []
        sys.modules[name] = module
    exec(compile(base, "base.py", "exec"), module.__dict__)  # noqa: S102 - the avatar's own file
    return sys.modules["research_scout.skills.base"]


class Ctx:
    """What a skill is given: the time, `query` and `fetch`. The scout answers the last two."""

    __slots__ = ("fetch", "now", "query")

    def __init__(self, pipe: Pipe, now: datetime.datetime, error: type[Exception]) -> None:
        def ask(message: dict[str, Any]) -> Any:
            try:
                pipe.send(message)
            except TypeError as exc:
                raise error(str(exc)) from None
            got = pipe.receive()
            if "error" in got:
                raise error(got["error"])
            return got["value"]

        def query(sql: str, params: Any = ()) -> Any:
            return ask({"query": sql, "params": params})

        def fetch(url: str) -> Any:
            return ask({"fetch": url})

        self.now, self.query, self.fetch = now, query, fetch


def skill_room(pipe: Pipe, start: dict[str, Any]) -> None:
    _kept = preload(start["modules"])
    filtered = shut(start["memory_mb"], start["seconds"], COMPUTE)
    base: Any = _package(start["base"])
    pipe.send({"ready": filtered})
    task = pipe.receive()  # only now is there anything of the skill in this process
    name = task["name"]
    try:
        module = types.ModuleType(f"research_scout.skills.{name}")
        module.__package__ = "research_scout.skills"
        sys.modules[module.__name__] = module
        exec(compile(task["source"], f"{name}.py", "exec"), module.__dict__)  # noqa: S102
        if name not in base.SKILLS:
            raise base.SkillError("it did not register a skill")
        now = datetime.datetime.fromisoformat(task["now"])
        out = base.run_with(base.SKILLS[name], Ctx(pipe, now, base.SkillError))
        answer = {"text": out.text, "push": out.push, "public": out.public}
    except BaseException as exc:  # noqa: BLE001 - whatever it was, the scout is told
        answer = {"failed": f"{type(exc).__name__}: {exc}"[:300]}
    pipe.send(answer)


def reader_room(pipe: Pipe, start: dict[str, Any]) -> None:
    base: Any = _package(start["base"])
    conn = sqlite3.connect(f"file:{start['db']}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only = ON")
    conn.execute("PRAGMA temp_store = MEMORY")  # a big sort meets the memory limit, not the disk
    conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()
    if start["outward"]:
        base.outward_only(conn)
    filtered = shut(start["memory_mb"], start["seconds"], COMPUTE | SQLITE)
    pipe.send({"ready": filtered})
    while True:
        ask = pipe.receive()
        try:
            params = ask["params"]
            if not isinstance(params, list | dict):
                raise base.SkillError("the parameters are not a tuple")
            found = base.rows(conn, ask["query"], params)
            size = len(pack(found))
            if size > start["max_bytes"]:
                raise base.SkillError(
                    f"the answer is over {start['max_bytes']} bytes: ask for less"
                )
            answer = {"value": found}
        except Exception as exc:  # noqa: BLE001 - the skill's to handle
            kind = "" if isinstance(exc, base.SkillError) else f"{type(exc).__name__}: "
            answer = {"error": f"{kind}{exc}"[:300]}
        pipe.send(answer)


if __name__ == "__main__":
    _pipe = Pipe()
    _start = _pipe.receive()
    {"skill": skill_room, "reader": reader_room}[_start["room"]](_pipe, _start)
