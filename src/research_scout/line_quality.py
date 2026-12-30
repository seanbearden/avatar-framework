#!/usr/bin/env python3
"""Records how steady the home connection is, once a second (docs/line-quality.md). the owner, 2026-12-30:
"technically my Wi-Fi isn't dropping, but it's making my meetings very difficult [...] I want to have
evidence of what's happening."

The same file runs in two places: on the watcher wired to the router, where Wi-Fi plays no part, and
on the owner's Mac, on the Wi-Fi his meetings use. Each second it sends one small ping to every step on the
way out: the router, the provider's first device behind it, and two internet addresses. From the Mac it
also pings the wired Pi, which is reached through the Wi-Fi and the router but not the internet. The
first step that goes bad is where the trouble is.

It writes one line a minute, with every answer time in it. It looks at no traffic and no other device.

    line_quality.py                                        on the watcher, started by net_agent.py
    line_quality.py record --dir DIR [--pi HOST] [--days N]
    line_quality.py report --dir DIR [--since ISO] [--until ISO]

On the watcher it judges each hour once it is over and hands the avatar that verdict, never the raw
times. They stay in /opt/avatar-net/quality for 120 days.

Standard library only, and Python 3.9, which is what a Mac has.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import select
import signal
import socket
import statistics
import struct
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

HOME = Path(__file__).resolve().parent
INTERNET = {"net1": "1.1.1.1", "net2": "8.8.8.8"}
WAIT = 2.0  # seconds for an answer; a call has long broken up by then
LOST = -1.0
LOOK_AGAIN = 300  # seconds between looks at which router and which first device there are
GAP = 5.0  # a round this late: the computer slept, which is not a fault of the line
KEEP_DAYS = 120

# Zoom's own limits for a good meeting (docs/line-quality.md has the source).
MAX_LOSS, MAX_JITTER, MAX_DELAY = 0.02, 40.0, 150.0
FREEZE = 3  # seconds in a row without an internet answer
ENOUGH = 30  # answers and losses a minute needs before it is judged

MAC = sys.platform == "darwin"
SO_TIMESTAMP = 0x0400 if MAC else 29  # sys/socket.h, asm-generic/socket.h
SCM_TIMESTAMP = 2 if MAC else 29
IP_BOUND_IF = 25  # netinet/in.h, macOS
IP_RECVERR, MSG_ERRQUEUE = 11, 0x2000  # linux/in.h, linux/socket.h


# ---- the way out ------------------------------------------------------------------------------


def _run(*cmd: str) -> str:
    try:
        return subprocess.run(  # noqa: S603 - fixed commands
            cmd, capture_output=True, text=True, timeout=15, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def way_out() -> tuple[str, str]:
    """The network device and the router. On a Mac the real one, also under a VPN."""
    if MAC:
        for line in _run("/usr/sbin/netstat", "-rn", "-f", "inet").splitlines():
            f = line.split()
            if len(f) > 3 and f[0] == "default" and re.fullmatch(r"en\d+", f[3]):
                return f[3], f[1]
        return "", ""
    try:
        text = Path("/proc/net/route").read_text(encoding="ascii")
    except OSError:
        return "", ""
    for line in text.splitlines()[1:]:
        f = line.split()
        if len(f) > 6 and f[1] == "00000000" and int(f[3], 16) & 2 and not f[0].startswith("cell"):
            return f[0], socket.inet_ntoa(bytes.fromhex(f[2])[::-1])
    return "", ""


def first_hop(device: str) -> str:
    """The provider's first device behind the router: whoever returns a packet allowed two steps."""
    if MAC:
        said = _run("/usr/sbin/traceroute", "-n", "-i", device, "-f", "2", "-m", "2", "-q", "3",
                    "-w", "1", INTERNET["net1"])  # fmt: skip
        found = re.search(r"^\s*2\s+(?:\*\s+)*(\d+\.\d+\.\d+\.\d+)", said, re.M)
        return found[1] if found else ""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.setsockopt(socket.IPPROTO_IP, IP_RECVERR, 1)
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_TTL, 2)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, device.encode())
            sock.connect((INTERNET["net1"], 33434))
            own = sock.getsockname()[0]
            sock.send(b"line-quality")
            waiting = select.poll()
            waiting.register(sock, 0)
            if not waiting.poll(WAIT * 1000):
                return ""
            for level, kind, data in sock.recvmsg(64, 512, MSG_ERRQUEUE)[1]:
                if (level, kind) == (socket.IPPROTO_IP, IP_RECVERR) and data[4] == 2:
                    who = socket.inet_ntoa(data[20:24])
                    return "" if who == own else who
        except (OSError, IndexError):
            pass
    return ""


def traffic(device: str) -> list[int]:
    """Bytes in and out through this computer's own link since it started. Empty when unknown."""
    if not MAC:
        try:
            at = Path("/sys/class/net") / device / "statistics"
            return [int((at / f"{k}_bytes").read_text()) for k in ("rx", "tx")]
        except (OSError, ValueError):
            return []
    for line in _run("/usr/sbin/netstat", "-ibn", "-I", device).splitlines()[1:]:
        f = line.split()
        if len(f) > 9 and f[2].startswith("<Link"):
            try:
                return [int(f[-5]), int(f[-2])]
            except ValueError:
                return []
    return []


# ---- pinging ----------------------------------------------------------------------------------


def checksum(data: bytes) -> int:
    total: int = sum(struct.unpack(f"!{len(data) // 2}H", data))
    total = (total >> 16) + (total & 0xFFFF)
    return 0xFFFF & ~(total + (total >> 16))


class Pinger:
    """Pings over the kernel's unprivileged ICMP socket. An answer is timed by the kernel when it
    comes in, so a busy computer does not look like a slow line."""

    def __init__(self, device: str = "") -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_ICMP)
        self.sock.setblocking(False)
        self.sock.setsockopt(socket.SOL_SOCKET, SO_TIMESTAMP, 1)
        if device and MAC:
            self.sock.setsockopt(socket.IPPROTO_IP, IP_BOUND_IF, socket.if_nametoindex(device))
        elif device:
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, device.encode())
        self.token = os.urandom(8)
        self.sent: dict[tuple[int, int], tuple[float, float]] = {}

    def close(self) -> None:
        self.sock.close()

    def send(self, which: int, seq: int, ip: str) -> bool:
        body = self.token + struct.pack("!II", which, seq) + bytes(40)
        head = struct.pack("!BBHHH", 8, 0, 0, which, seq & 0xFFFF)
        packet = head[:2] + struct.pack("!H", checksum(head + body)) + head[4:] + body
        self.sent[which, seq] = (time.time(), time.monotonic())
        try:
            self.sock.sendto(packet, (ip, 0))
        except OSError:  # no route, or the Wi-Fi is just gone: that is a lost packet too
            del self.sent[which, seq]
            return False
        return True

    def read(self) -> Iterator[tuple[int, int, float]]:
        """Every answer that is waiting: which, seq, milliseconds."""
        while True:
            try:
                data, extra, _, _ = self.sock.recvmsg(2048, 256)
            except OSError:  # nothing more, or a passing error of the network
                return
            wall, mono = time.time(), time.monotonic()
            at = data.find(self.token)
            if at < 8 or len(data) < at + 16 or data[at - 8] != 0:  # 0: an echo reply
                continue
            which, seq = struct.unpack_from("!II", data, at + 8)
            start = self.sent.pop((which, seq), None)
            if start is None:
                continue
            took = (mono - start[1]) * 1000
            for level, kind, raw in extra:
                if (level, kind) == (socket.SOL_SOCKET, SCM_TIMESTAMP) and len(raw) >= 8:
                    sec, usec = struct.unpack_from("=ii" if len(raw) == 8 else "=qi", raw)
                    late = (wall - (sec + usec / 1e6)) * 1000  # how long it waited for us
                    if 0 <= late <= took:  # else the clock was just set
                        took -= late
            yield which, seq, took


# ---- recording --------------------------------------------------------------------------------


class Recorder:
    def __init__(self, home: Path, pi: str = "", teller: Teller | None = None) -> None:
        self.home, self.pi, self.teller = home, pi, teller
        self.targets: dict[str, str] = {}
        self.device = ""
        self.ping: Pinger | None = None
        self.names: list[str] = []  # a target's number never changes while this runs
        self.minute: dict[str, Any] | None = None
        self.looked = float("-inf")
        self.finder: threading.Thread | None = None
        self.found: tuple[str, str, str, str] | None = None
        self.where: dict[tuple[int, int], tuple[dict[str, Any], str, int]] = {}
        self.done: list[dict[str, Any]] = []
        home.mkdir(parents=True, exist_ok=True)

    def look(self) -> None:
        """Finds the steps, beside the pinging: it can take some seconds."""
        self.looked = time.monotonic()

        def find() -> None:
            device, router = way_out()
            pi = ""
            if device and self.pi:
                with contextlib.suppress(OSError):
                    pi = str(socket.getaddrinfo(self.pi, None, socket.AF_INET)[0][4][0])
            self.found = (device, router, first_hop(device) if device else "", pi)

        self.finder = threading.Thread(target=find, daemon=True)
        self.finder.start()

    def take(self) -> None:
        """What `look` found. A step that was not found keeps its last address: it cannot be found
        exactly when the line is bad."""
        if self.found is None:
            return
        (device, router, hop, pi), self.found = self.found, None
        if not device:
            return
        if device != self.device or router != self.targets.get("router") or self.ping is None:
            if self.ping:
                self.ping.close()
            self.device, self.ping, self.targets = device, Pinger(device), {"router": router}
            self.where.clear()
        if hop and hop != router:
            self.targets["provider"] = hop
        if pi:
            self.targets["pi"] = pi
        self.targets.update(INTERNET)
        self.names += [n for n in self.targets if n not in self.names]

    def second(self, seq: int, now: float) -> None:
        start = int(now // 60 * 60)
        if self.minute is None or self.minute["at"] != start:
            if self.minute is not None:
                self.done.append(self.minute)
            self.minute = {"at": start, "rtt": {}, "bytes": traffic(self.device)}
        line, slot = self.minute, int(now % 60)
        for name, ip in self.targets.items():
            row = line["rtt"].setdefault(name, [None] * 60)
            row[slot] = LOST  # until it answers
            which = self.names.index(name)
            if self.ping and self.ping.send(which, seq, ip):
                self.where[which, seq] = (line, name, slot)

    def collect(self, until: float) -> None:
        while (left := until - time.monotonic()) > 0:
            if self.ping is None:
                time.sleep(left)
                return
            if select.select([self.ping.sock], [], [], left)[0]:
                for which, seq, ms in self.ping.read():
                    if (at := self.where.pop((which, seq), None)) and ms <= WAIT * 1000:
                        at[0]["rtt"][at[1]][at[2]] = round(ms, 1)

    def forget(self, seq: int) -> None:
        old = seq - int(WAIT) - 1
        for key in [k for k in self.where if k[1] <= old]:
            del self.where[key]
        if self.ping:
            for key in [k for k in self.ping.sent if k[1] <= old]:
                del self.ping.sent[key]

    def write(self, everything: bool = False) -> None:
        """Whole minutes, once their last answers can no longer come."""
        ready = [m for m in self.done if everything or time.time() > m["at"] + 60 + WAIT]
        self.done = [m for m in self.done if m not in ready]
        if everything and self.minute:
            ready.append(self.minute)
        for m in ready:
            name = time.strftime("%Y-%m-%d", time.gmtime(m["at"])) + ".jsonl"
            try:
                with (self.home / name).open("a", encoding="utf-8") as f:
                    f.write(json.dumps(m, separators=(",", ":")) + "\n")
            except OSError as exc:
                print(f"line quality: {exc}", file=sys.stderr)  # a full disk; it goes on
        if ready:
            for old in sorted(self.home.glob("????-??-??.jsonl"))[:-KEEP_DAYS]:
                old.unlink(missing_ok=True)

    def run(self, seconds: float = float("inf")) -> None:
        end, seq, due = time.monotonic() + seconds, 0, time.monotonic()
        try:
            while time.monotonic() < end:
                again = LOOK_AGAIN if self.targets else 5
                if time.monotonic() - self.looked >= again and not (
                    self.finder and self.finder.is_alive()
                ):
                    self.look()
                    if self.teller:
                        self.teller.beside()
                self.take()
                if time.monotonic() - due > GAP:
                    due = time.monotonic()  # it slept; the seconds between stay empty
                seq += 1
                self.second(seq, time.time())
                due += 1
                self.collect(due)
                self.forget(seq)
                self.write()
        finally:
            self.collect(time.monotonic() + 0.5)
            self.write(everything=True)


# ---- judging ----------------------------------------------------------------------------------

WHERE = {
    "wifi": "The Wi-Fi: the router and the wired Pi, neither of them past the router, were bad too",
    "home": "At home: the router itself was bad too",
    "router": "The router: it was bad, but the wired Pi behind it was not",
    "provider": "Beyond the router: it answered well, the provider's first device did not",
    "beyond": "Beyond the router: it answered well, and so did the provider's first device",
    "outside": "Beyond the router: it answered well (the provider's first device never answers)",
}


def stats(row: Iterable[float | None]) -> dict[str, float] | None:
    """Loss, delay and jitter of one step in one minute. None when it was hardly measured."""
    got = [v for v in row if v is not None]
    if len(got) < ENOUGH:
        return None
    ok = [v for v in got if v != LOST]
    steps = [abs(b - a) for a, b in zip(ok, ok[1:])]  # noqa: B905 - one is shorter on purpose
    return {
        "loss": 1 - len(ok) / len(got),
        "delay": statistics.median(ok) if ok else WAIT * 1000,
        "jitter": statistics.fmean(steps) if steps else 0.0,
    }


def poor(s: dict[str, float] | None) -> bool:
    return bool(s) and (
        s["loss"] > MAX_LOSS or s["jitter"] > MAX_JITTER or s["delay"] > MAX_DELAY  # type: ignore[index]
    )


def _slow(v: float | None) -> bool:
    return v is not None and (v == LOST or v > MAX_DELAY)


def judge(line: dict[str, Any], answers: bool = False) -> dict[str, Any] | None:
    """One minute: whether a meeting would have suffered, and which step was the first bad one.
    Both internet addresses must be bad, so that one of them ignoring pings proves nothing.
    `answers`: the provider's first device answered earlier, so its silence now says something."""
    rtt = line["rtt"]
    empty: list[float | None] = [None] * 60
    rows = {k: rtt.get(k, empty) for k in ("router", "pi", "provider", *INTERNET)}
    seen = {k: stats(v) for k, v in rows.items()}
    far = [seen[k] for k in INTERNET]
    if any(s is None for s in far):
        return None
    pairs = list(zip(rows["net1"], rows["net2"]))  # noqa: B905 - both have 60
    out: dict[str, Any] = {
        "at": line["at"],
        "poor": all(poor(s) for s in far),
        "where": "",
        "freeze": longest(a == LOST and b == LOST for a, b in pairs),
    }
    for k in ("loss", "delay", "jitter"):  # the better of the two: the claim that is certain
        out[k] = min(s[k] for s in far if s)
    if out["poor"]:
        bad = [i for i, p in enumerate(pairs) if all(map(_slow, p))]
        out["where"] = _where(rows, seen, bad, answers)
    return out


def judged(lines: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Every minute that can be judged, oldest first."""
    answers = False
    for line in lines:
        answers = answers or any(v not in (None, LOST) for v in line["rtt"].get("provider", ()))
        if m := judge(line, answers):
            yield m


def at_home(line: dict[str, Any]) -> bool:
    """For a computer that also pings the wired Pi: whether it was on the home network. On another
    one, such as a phone's hotspot, there is no Pi to ping. A Pi that is off still counts as asked."""
    return sum(v is not None for v in line["rtt"].get("pi", ())) >= ENOUGH


def _where(rows: dict[str, Any], seen: dict[str, Any], bad: list[int], answers: bool) -> str:
    def shares(step: str) -> bool:
        """Whether this step was bad in the same seconds, or, when the trouble was too small to
        pin to a second, in the same minute."""
        if seen[step] is None:
            return False
        if len(bad) < 2:
            return poor(seen[step])
        return sum(_slow(rows[step][i]) for i in bad) * 2 > len(bad)

    if shares("router"):
        if seen["pi"] is None:
            return "home"
        return "wifi" if shares("pi") else "router"
    # A device that never answers pings says nothing.
    silent = all(v in (None, LOST) for v in rows["provider"])
    if seen["provider"] is None or (silent and not answers):
        return "outside"
    return "provider" if shares("provider") else "beyond"


def longest(flags: Iterable[bool]) -> int:
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def read(home: Path, since: float = 0, until: float = float("inf")) -> Iterator[dict[str, Any]]:
    for path in sorted(home.glob("????-??-??.jsonl")):
        for text in path.read_text(encoding="utf-8").splitlines():
            try:
                line = json.loads(text)
                if since <= line["at"] < until:
                    yield line
            except (ValueError, KeyError, TypeError):  # cut off by a power cut
                continue


def summary(minutes: list[dict[str, Any]]) -> dict[str, Any]:
    bad = [m for m in minutes if m["poor"]]
    return {
        "minutes": len(minutes),
        "poor": len(bad),
        "where": {k: n for k in WHERE if (n := sum(m["where"] == k for m in bad))},
        "freezes": sum(m["freeze"] >= FREEZE for m in minutes),
        "longest": max((m["freeze"] for m in minutes), default=0),
    }


class Teller:
    """Hands the avatar each hour that is over, oldest first, until it has it."""

    def __init__(self, home: Path, url: str) -> None:
        self.home, self.url, self._told = home, url, home / "told"
        self.busy: threading.Thread | None = None

    def told(self) -> int:
        try:
            return int(self._told.read_text(encoding="ascii"))
        except (OSError, ValueError):
            return 0

    def hours(self, now: float) -> Iterator[dict[str, Any]]:
        """The verdicts on the hours that are over and not told yet."""
        since, until = self.told() + 3600, int(now - 120) // 3600 * 3600
        got: dict[int, dict[int, dict[str, Any]]] = {}  # a restart can leave a minute in two parts
        start = max(since, now - 7 * 86400)
        for m in judged(read(self.home, start - 3600, until)):  # the hour before: who answers pings
            if m["at"] >= start:
                got.setdefault(m["at"] // 3600 * 3600, {})[m["at"]] = m
        for at in sorted(got):
            bad = [
                [(m["at"] - at) // 60, round(m["loss"] * 100), round(m["delay"]),
                 round(m["jitter"]), m["freeze"], m["where"]]
                for _, m in sorted(got[at].items()) if m["poor"]
            ]  # fmt: skip
            yield {"at": at, "minutes": len(got[at]), "bad": bad}

    def tell(self) -> None:
        try:
            for hour in self.hours(time.time()):
                req = urllib.request.Request(  # noqa: S310 - https from config
                    self.url, json.dumps({"quality": hour}, separators=(",", ":")).encode(),
                    {"Content-Type": "application/json", "User-Agent": "avatar-net-agent"},
                )  # fmt: skip
                with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310
                    if json.loads(resp.read(200)).get("ok") is not True:
                        raise ValueError("the answer is not the avatar's")
                self._told.write_text(str(hour["at"]), encoding="ascii")
        except Exception as exc:  # noqa: BLE001 - tried again in five minutes
            print(f"line quality: {type(exc).__name__}: {exc}", file=sys.stderr)

    def beside(self) -> None:
        """Without stopping the pings."""
        if self.busy is None or not self.busy.is_alive():
            self.busy = threading.Thread(target=self.tell, daemon=True)
            self.busy.start()


def watch() -> int:
    """On the watcher. A Pi's clock is wrong after a power cut until the network sets it, and a
    minute that is written down under a wrong time is no evidence."""
    cfg = json.loads((HOME / "config.json").read_text(encoding="utf-8"))
    while not Path("/run/systemd/timesync/synchronized").exists():
        time.sleep(10)
    teller = Teller(HOME / "quality", str(cfg["url"]))
    Recorder(teller.home, teller=teller).run()
    return 0


def report(home: Path, since: float, until: float) -> str:
    lines = list(read(home, since, until))
    away = 0
    if any("pi" in line["rtt"] for line in read(home)):  # it was told to ask one
        kept = [line for line in lines if at_home(line)]
        away, lines = len(lines) - len(kept), kept
    minutes = list(judged(lines))
    left_out = (
        f"Left out: {away} minutes in which the wired Pi could not be asked, as on another network."
    )
    if not minutes:
        return left_out if away else "Nothing is recorded for that time."

    def clock(t: float) -> str:
        return time.strftime("%b %d %I:%M %p", time.localtime(t))

    s = summary(minutes)
    out = [
        f"{clock(minutes[0]['at'])} to {clock(minutes[-1]['at'])}: {s['minutes']} minutes measured, "
        f"{s['poor']} too poor for a good meeting ({s['poor'] / s['minutes']:.1%}).",
        f"Minutes with {FREEZE} or more seconds of no answer at all: {s['freezes']}, the longest "
        f"{s['longest']} s.",
    ]
    out += [f"  {n:4} min  {WHERE[k]}" for k, n in s["where"].items()]
    out += [left_out] if away else []
    for m in minutes:
        if m["poor"]:
            out.append(
                f"{clock(m['at'])}  loss {m['loss']:.0%}  delay {m['delay']:.0f} ms  jitter "
                f"{m['jitter']:.0f} ms  frozen {m['freeze']} s  {m['where']}"
            )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ask = argparse.ArgumentParser(description="How steady the home connection is.")
    ask.add_argument("what", choices=("record", "report"))
    ask.add_argument("--dir", type=Path, required=True)
    ask.add_argument("--pi", default="", help="a wired computer at home, as a step to compare")
    ask.add_argument("--days", type=float, default=float("inf"), help="stop after so many")
    ask.add_argument("--since", default="")
    ask.add_argument("--until", default="")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # the minute going on is still written
    if not (argv if argv is not None else sys.argv[1:]):
        return watch()
    a = ask.parse_args(argv)
    if a.what == "record":
        Recorder(a.dir, a.pi).run(a.days * 86400)
        return 0

    def when(text: str, other: float) -> float:
        return time.mktime(time.strptime(text, "%Y-%m-%dT%H:%M")) if text else other

    print(report(a.dir, when(a.since, 0), when(a.until, float("inf"))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
