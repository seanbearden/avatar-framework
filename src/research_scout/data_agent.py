#!/usr/bin/env python3
"""Counts what the owner's Mac pulls through the home internet, and says so while it happens
(docs/data-use.md). the owner, 2027-01-01, about a day of almost 300 GB: "We need to know when things
like this are happening real time."

Once a minute it reads the Mac's own byte counter, the one `netstat -ib` shows. That counts every
program together. Only when a lot is moving does it ask the Mac which program it is, by name. It
never looks at addresses, at content, or at any other device.

    data_agent.py run --dir DIR          what the LaunchAgent starts
    data_agent.py status --dir DIR       where the month stands
    data_agent.py set --dir DIR [--cap GB] [--day N] [--used GB --through YYYY-MM-DD] [--url URL]

With an address (--url) the avatar tells the owner on Telegram. Without one, or when it cannot be reached,
the Mac shows the same words on its screen.

Standard library only, and Python 3.9, which is what a Mac has.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

GB = 1e9
CHECK_SECONDS = 60
REPORT_SECONDS = 600
UPDATE_SECONDS = 6 * 3600
SCREEN_AFTER = 900  # seconds the avatar may be out of reach before the Mac's own screen says it
STALE_NEWS = 6 * 3600  # older news is not told any more
WINDOW = 60  # minutes looked back over

# A busy stretch begins at 5 GB within an hour, and is over when an hour brings less than 1. He hears
# at each of these sizes, once. docs/data-use.md shows what they would have said about real days.
LEVELS = (5, 20, 50, 100, 200, 400)
OVER_BELOW = 1
WORTH_AN_END = 20  # GB; a smaller stretch ends without a message
MARKS = (75, 90, 100)  # percent of the month's plan

# Programs under the names people know. Others keep the name the Mac gives.
KNOWN = {
    "cloudd": "iCloud", "bird": "iCloud Drive", "photolibraryd": "Photos", "backupd": "Time Machine",
    "softwareupdated": "a macOS update", "mobileassetd": "a macOS update", "ollama": "Ollama",
    "com.docker": "Docker", "appstoreagent": "the App Store",
}  # fmt: skip
BACKGROUND = "nsurlsessiond"  # downloads for other programs; the Mac's log says for which one


# ---- what the Mac says ------------------------------------------------------------------------


def _run(*cmd: str) -> str:
    try:
        return subprocess.run(  # noqa: S603 - fixed commands
            cmd, capture_output=True, text=True, timeout=40, check=False, errors="replace"
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def way_out() -> tuple[str, str]:
    """The network device and the router's address: the real one, also under a VPN."""
    for line in _run("/usr/sbin/netstat", "-rn", "-f", "inet").splitlines():
        f = line.split()
        if len(f) > 3 and f[0] == "default" and re.fullmatch(r"en\d+", f[3]):
            return f[3], f[1]
    return "", ""


def counter(device: str) -> int | None:
    """Bytes in and out together since the Mac started. A provider counts both."""
    for line in _run("/usr/sbin/netstat", "-ibn", "-I", device).splitlines()[1:]:
        f = line.split()
        if len(f) > 9 and f[2].startswith("<Link"):
            try:
                return int(f[-5]) + int(f[-2])
            except ValueError:
                return None
    return None


def router_id(ip: str) -> str:
    """Which router this is, hashed: enough to tell home from a hotspot."""
    found = re.search(r" at ([0-9a-f:]{11,17}) ", _run("/usr/sbin/arp", "-n", ip))
    return hashlib.sha256(found[1].encode()).hexdigest()[:16] if found else ""


def answers(host: str) -> bool:
    try:
        with socket.create_connection((host, 22), timeout=4):
            return True
    except OSError:
        return False


def started() -> str:
    found = re.search(r"sec = (\d+)", _run("/usr/sbin/sysctl", "-n", "kern.boottime"))
    return found[1] if found else ""


def busiest(text: str) -> tuple[str, int]:
    """The program that moved most in nettop's second sample, and its share in percent."""
    sums: dict[str, int] = {}
    for line in text.rpartition(",bytes_in,bytes_out")[2].splitlines():
        f = line.rstrip(",").rsplit(",", 2)
        if len(f) == 3 and f[1].isdigit() and f[2].isdigit():
            name = re.sub(r"\.\d+$", "", f[0])
            sums[name] = sums.get(name, 0) + int(f[1]) + int(f[2])
    total = sum(sums.values())
    if not total:
        return "", 0
    top = max(sums, key=lambda n: sums[n])
    return top, round(100 * sums[top] / total)


def who() -> tuple[str, int]:
    """Which program is moving the data now: ten seconds of the Mac's own per-program counts."""
    name, share = busiest(_run(
        "/usr/bin/nettop", "-P", "-d", "-x", "-L", "2", "-s", "10", "-t", "external",
        "-J", "bytes_in,bytes_out",
    ))  # fmt: skip
    if name == BACKGROUND:
        said = _run(
            "/usr/bin/log",
            "show",
            "--style",
            "compact",
            "--info",
            "--last",
            "1m",
            "--predicate",
            f'process == "{BACKGROUND}" AND eventMessage CONTAINS "for client "',
        )
        clients = re.findall(r"for client ([A-Za-z0-9._-]+)", said)
        name = max(set(clients), key=clients.count) if clients else "a background download"
    return friendly(name), share


def friendly(name: str) -> str:
    short = name[len("com.apple.") :] if name.startswith("com.apple.") else name
    for start, known in KNOWN.items():
        if short.lower().startswith(start):
            return known
    return re.sub(r"[^A-Za-z0-9 ._()-]", "", short)[:40].strip()


# ---- the month --------------------------------------------------------------------------------


def cycle(day: date, starts: int) -> tuple[date, date]:
    """The first and the last day of the billing month that `day` is in."""
    first = day.replace(day=starts)
    if day.day < starts:
        first = (day.replace(day=1) - timedelta(days=1)).replace(day=starts)
    following = (first.replace(day=1) + timedelta(days=32)).replace(day=starts)
    return first, following - timedelta(days=1)


def month(state: dict[str, Any], today: date) -> dict[str, Any]:
    """Where this billing month stands. The provider's own figure replaces the days it covers."""
    cfg = state["settings"]
    first, last = cycle(today, cfg["day"])
    used, since = 0.0, first
    if cfg.get("through") and first <= (known := date.fromisoformat(cfg["through"])) <= today:
        used, since = float(cfg["used"]), known + timedelta(days=1)
    counted = {
        d: b / GB for d, b in state["days"].items() if since <= date.fromisoformat(d) <= today
    }
    used += sum(counted.values())
    gone = (today - first).days  # whole days behind us
    left = (last - today).days
    quiet = used - counted.get(today.isoformat(), 0.0)
    pace = used + quiet / gone * left if gone >= 7 else None
    return {
        "first": first.isoformat(), "last": last.isoformat(), "used": round(used, 1),
        "cap": cfg["cap"], "left": left, "today": round(counted.get(today.isoformat(), 0.0), 1),
        "pace": None if pace is None else round(pace),
    }  # fmt: skip


# ---- what is news -----------------------------------------------------------------------------


def judge(state: dict[str, Any], now: float, today: date) -> list[dict[str, Any]]:
    """What he should hear now. `state` remembers it, so nothing is said twice."""
    news: list[dict[str, Any]] = []
    minutes = state["minutes"]
    hour = sum(b for _, b in minutes) / GB
    busy = state.get("busy")
    if busy is None and hour >= LEVELS[0]:
        began = next(t for t, b in minutes if b >= 0.02 * GB)
        busy = state["busy"] = {"began": began, "gb": hour, "told": 0}
    elif busy is not None:
        busy["gb"] += minutes[-1][1] / GB if minutes and minutes[-1][0] == now else 0.0
    if busy is not None:
        reached = [level for level in LEVELS if busy["gb"] >= level]
        size = {"gb": round(busy["gb"], 1), "minutes": max(1, round((now - busy["began"]) / 60))}
        if hour < OVER_BELOW:
            if busy["gb"] >= WORTH_AN_END:
                news.append({"kind": "over"} | size)
            state["busy"] = None
        elif reached and reached[-1] > busy["told"]:
            busy["told"] = reached[-1]
            news.append({"kind": "busy"} | size)

    m = month(state, today)
    said = state["said"] if state["said"].get("first") == m["first"] else {"first": m["first"]}
    state["said"] = said
    passed = [p for p in MARKS if m["used"] >= m["cap"] * p / 100]
    if passed and passed[-1] > said.get("mark", 0):
        said["mark"] = passed[-1]
        news.append({"kind": "mark", "percent": passed[-1]})
    elif m["pace"] and m["pace"] > m["cap"] and not said.get("pace") and not passed:
        said["pace"] = True
        news.append({"kind": "pace"})
    return [n | {"at": round(now)} for n in news]


def _long(minutes: int) -> str:
    return f"{minutes} minutes" if minutes < 90 else f"{minutes / 60:.1f} hours".replace(".0 ", " ")


def standing(m: dict[str, Any]) -> str:
    days = f"{m['left']} more day{'s' * (m['left'] != 1)}" if m["left"] else "today as its last day"
    return (
        f"This billing month stands at {m['used']:,.0f} GB or more, of {m['cap']:,} "
        f"({100 * m['used'] / m['cap']:.0f}%), with {days}."
    )


def words(n: dict[str, Any], m: dict[str, Any]) -> str:
    """One piece of news as the owner reads it, on Telegram and on the Mac's screen alike."""
    if n["kind"] == "busy":
        said = (
            f"Your Mac is using a lot of internet data: {n['gb']:.0f} GB in {_long(n['minutes'])}"
        )
        if n.get("who"):
            most = "nearly all of it" if n["share"] >= 90 else f"{n['share']}% of it"
            said += f", {most} now by {n['who']}"
        return f"{said}. {standing(m)}"
    if n["kind"] == "over":
        return (
            f"The heavy data use on your Mac is over: {n['gb']:.0f} GB in {_long(n['minutes'])}. "
            f"{standing(m)}"
        )
    if n["kind"] == "mark":
        return f"Your home internet has passed {n['percent']}% of the month's data. {standing(m)}"
    return (
        f"At this pace your home internet ends the billing month at {m['pace'] or 0:,} GB or more, "
        f"over the plan. {standing(m)}"
    )


# ---- running ----------------------------------------------------------------------------------


def blank() -> dict[str, Any]:
    return {
        "settings": {"cap": 1280, "day": 1, "pi": "", "url": ""}, "days": {}, "minutes": [],
        "busy": None, "said": {}, "last": None, "home": "", "news": [],
    }  # fmt: skip


class Store:
    """Two files: what he set, and what was counted. `set` may run beside the counting."""

    def __init__(self, home: Path) -> None:
        self.home = home
        home.mkdir(parents=True, exist_ok=True)

    def _read(self, name: str) -> dict[str, Any]:
        try:
            got = json.loads((self.home / name).read_text(encoding="utf-8"))
            return got if isinstance(got, dict) else {}
        except (OSError, ValueError):
            return {}

    def load(self) -> dict[str, Any]:
        state = blank() | self._read("state.json")
        state["settings"] = blank()["settings"] | self._read("settings.json")
        return state

    def write(self, name: str, what: dict[str, Any]) -> None:
        new = self.home / f"{name}.new"
        new.write_text(json.dumps(what), encoding="utf-8")
        new.chmod(0o600)  # the address in it is a key
        new.replace(self.home / name)

    def save(self, state: dict[str, Any]) -> None:
        self.write("state.json", {k: v for k, v in state.items() if k != "settings"})


def show(text: str) -> None:
    """On the Mac's own screen. It waits there for an hour and stops nothing."""
    subprocess.Popen(  # noqa: S603 - fixed command; the words are an argument, not code
        ["/usr/bin/osascript", "-e", "on run a", "-e",
         'display alert "Internet data" message (item 1 of a) giving up after 3600',
         "-e", "end run", text],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip


def post(url: str, body: dict[str, Any]) -> None:
    req = urllib.request.Request(  # noqa: S310 - https, checked in `set`
        url, json.dumps({"data": body}, separators=(",", ":")).encode(),
        {"Content-Type": "application/json", "User-Agent": "avatar-data-agent"},
    )  # fmt: skip
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310
        if json.loads(resp.read(200)).get("ok") is not True:
            raise ValueError("the answer is not the avatar's")


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=30) as resp:  # noqa: S310 - https, checked in `set`
        return bytes(resp.read(1_000_000))


def update(url: str, me: Path) -> bool:
    """Takes the avatar's newer copy of this file. True when there was one."""
    want = _get(f"{url}/data_agent.sha256").decode("ascii").strip()
    if want == hashlib.sha256(me.read_bytes()).hexdigest():
        return False
    code = _get(f"{url}/data_agent.py")
    if hashlib.sha256(code).hexdigest() != want:
        raise ValueError("data_agent.py: checksum does not match")
    compile(code, str(me), "exec")
    new = me.with_suffix(".new")
    new.write_bytes(code)
    new.replace(me)
    return True


class Agent:
    def __init__(
        self,
        store: Store,
        *,
        clock: Callable[[], float] = time.time,
        send: Callable[[str, dict[str, Any]], None] = post,
        screen: Callable[[str], None] = show,
        ask: Callable[[], tuple[str, int]] = who,
    ) -> None:
        self.store, self.clock, self.send, self.screen, self.ask = store, clock, send, screen, ask
        self.state = store.load()
        self.reported = float("-inf")

    def at_home(self, router: str) -> bool:
        """Home is the router behind which the wired Pi answers; a new router is learned that way."""
        me = router_id(router)
        if not me:
            return False
        if me != self.state["home"]:
            pi = self.state["settings"]["pi"]
            if pi and not answers(pi):
                return False
            if not pi and self.state["home"]:
                return False
            self.state["home"] = me
        return True

    def count(self, now: float) -> None:
        """Adds what moved since the last look, if the Mac was at home at both."""
        device, router = way_out()
        total = counter(device) if device else None
        if total is None or not self.at_home(router):
            self.state["last"] = None
            return
        last, boot = self.state["last"], started()
        self.state["last"] = [device, boot, total]
        if last is None or last[0] != device:
            return
        # After a restart the counter begins at zero again.
        moved = total - last[2] if last[1] == boot and total >= last[2] else total
        today = time.strftime("%Y-%m-%d", time.localtime(now))
        days = self.state["days"]
        days[today] = days.get(today, 0) + moved
        self.state["days"] = dict(sorted(days.items())[-100:])
        self.state["minutes"].append([now, moved])

    def round(self) -> None:
        now = self.clock()
        self.state["settings"] = self.store.load()["settings"]  # `set` may have changed it
        self.count(now)
        kept = [m for m in self.state["minutes"] if now - WINDOW * 60 < m[0] <= now]
        self.state["minutes"] = kept
        today = date.fromtimestamp(now)
        for n in judge(self.state, now, today):
            if n["kind"] == "busy":
                name, share = self.ask()
                n |= {"who": name, "share": share} if name else {}
            self.state["news"].append(n)
        self.tell(now, today)
        self.store.save(self.state)

    def tell(self, now: float, today: date) -> None:
        self.state["news"] = news = [
            n for n in self.state["news"] if now - n["at"] <= STALE_NEWS
        ][-8:]  # fmt: skip
        m, url = month(self.state, today), self.state["settings"]["url"]
        if url and (news or now - self.reported >= REPORT_SECONDS):
            days = sorted(self.state["days"].items())[-35:]
            body = {
                "month": m, "news": [n for n in news if not n.get("shown")],
                "days": [[d, round(b / GB, 1)] for d, b in days],
                "hour": round(sum(b for _, b in self.state["minutes"]) / GB, 1),
            }  # fmt: skip
            try:
                self.send(url, body)
                self.reported, self.state["news"] = now, []
                return
            except Exception as exc:  # noqa: BLE001 - tried again in a minute
                print(f"report: {type(exc).__name__}: {exc}", file=sys.stderr)
        for n in news:
            if not n.get("shown") and (not url or now - n["at"] >= SCREEN_AFTER):
                n["shown"] = True
                self.screen(words(n, m))


def run(home: Path) -> int:
    agent, me = Agent(Store(home)), Path(__file__).resolve()
    looked = float("-inf")
    while True:
        start = time.monotonic()
        try:
            agent.round()
        except OSError as exc:  # a full disk; it goes on counting
            print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        url = agent.state["settings"]["url"]
        if url and start - looked >= UPDATE_SECONDS:
            looked = start
            try:
                if update(url, me):
                    return 0  # launchd starts the new one
            except Exception as exc:  # noqa: BLE001 - keep counting on the old version
                print(f"update: {type(exc).__name__}: {exc}", file=sys.stderr)
        time.sleep(max(5.0, CHECK_SECONDS - (time.monotonic() - start)))


def change(store: Store, a: argparse.Namespace) -> str:
    cfg = store.load()["settings"]
    if a.cap is not None:
        cfg["cap"] = a.cap
    if a.day is not None:
        cfg["day"] = a.day
    if a.used is not None:
        date.fromisoformat(a.through)
        cfg |= {"used": a.used, "through": a.through}
    if a.pi is not None:
        cfg["pi"] = a.pi
    if a.url is not None:
        if a.url and not re.fullmatch(r"https://[A-Za-z0-9.-]+/net/[a-z0-9-]+/[0-9a-f]{32}", a.url):
            raise SystemExit("--url: not one of the avatar's addresses")
        cfg["url"] = a.url
    store.write("settings.json", cfg)
    return "Saved."


def main(argv: list[str] | None = None) -> int:
    ask = argparse.ArgumentParser(description="What this Mac pulls through the home internet.")
    ask.add_argument("what", choices=("run", "status", "set"))
    ask.add_argument("--dir", type=Path, required=True)
    ask.add_argument("--cap", type=int, help="GB in a billing month")
    ask.add_argument("--day", type=int, choices=range(1, 29), help="the day it starts")
    ask.add_argument("--used", type=float, help="GB by the provider's own page ...")
    ask.add_argument("--through", default="", help="... up to and with this day")
    ask.add_argument("--pi", help="a wired computer at home, to know home by")
    ask.add_argument("--url", help="the avatar's address for this Mac")
    a = ask.parse_args(argv)
    os.umask(0o077)
    if a.what == "run":
        return run(a.dir)
    store = Store(a.dir)
    if a.what == "set":
        print(change(store, a))
    state = store.load()
    print(standing(month(state, date.today())))
    return 0


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        sys.exit(main())
