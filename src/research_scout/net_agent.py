#!/usr/bin/env python3
"""The avatar's agent on a network watcher: an older Raspberry Pi wired to the router
(docs/netwatch.md). The chat service serves this file under the watcher's own signed address;
install.sh puts it in /opt/avatar-net and runs it as the unprivileged user avatar-net.

Once a minute it tries to open a connection to the router, to two well-known internet addresses
and to the devices named in its config, and closes it at once. It sends nothing over them, and
it looks at nothing else in the house. It reports to the avatar every five minutes, and at once
when something changed. An internet outage is remembered and reported when it is over.

On the watcher whose relay switches the router's power (docs/router.md), it also turns the router
off and on when the internet stays out. It decides that alone, because the avatar cannot be
reached then. The relay is off at rest and the router runs through its normally closed contact, so
a dead Pi, a stopped agent or a pulled wire leaves the router on.

On the watcher with the USB modem (docs/backup-line.md), its reports go over the cellular network
while the internet is out. The modem has no power otherwise. A day's data is capped here, by the
firewall and at the SIM's provider. A battery board under that Pi tells it when the power is out.

Ages are sent in seconds, never clock times: these boards have no clock of their own, and after
a power cut theirs is wrong until the network is back.

On the watcher named under `books`, it also keeps the recorder of Kalshi's public order books
running (docs/kalshi-books.md), as a process of its own that can fail without touching the watch.

Every six hours it reads the manifest: when the version changed, it fetches the two files, checks
each SHA-256, replaces them and exits, and systemd starts the new version. Standard library only.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import http.client
import json
import os
import re
import select
import socket
import ssl
import struct
import subprocess
import sys
import time
import tty
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

HOME = Path(__file__).resolve().parent
FILES = ("net_agent.py", "config.json")
USER_AGENT = "avatar-net-agent"
CHECK_SECONDS = 60
REPORT_SECONDS = 300
UPDATE_SECONDS = 6 * 3600
BOOKS = "book_recorder.py"
BOOKS_AGAIN = 600  # seconds before a recorder that stopped is started again
INTERNET_MISSES = 3  # checks in a row before the internet counts as out
DEVICE_MISSES = 5  # a device on Wi-Fi may miss a few
INTERNET = (("1.1.1.1", 443), ("8.8.8.8", 443))  # addresses, so a DNS fault is not an outage
ROUTER_PORTS = (80, 443, 53)
KEEP_OUTAGES = 20

OFF_SECONDS = 30  # the router's power is off this long
TEST_SECONDS = 10
RESTART_AFTER = 300  # without internet this long: the first restart
FIRST_SIGHT_AFTER = 900  # never online since this agent began: the router may still be starting
RESTART_GAPS = (0, 900, 3600)  # since the restart before it; so three in one outage, then no more
RESTARTS_A_DAY = 6
DAY = 86400

CELL_METRIC = 5000  # the modem's route: install.sh gives it this number, nothing else has it
CELL_REPORTS = (300, 600)  # seconds between reports over the modem: the first hour, then
CELL_TEST = 7 * DAY  # the line is tried this often while the internet works
CELL_ROOM = 20_000  # bytes that must be left of the day's data to send one report
UPS_BUS, UPS_ADDRESS = "/dev/i2c-1", 0x2D  # Waveshare UPS HAT (E)
UPS_LOW_PERCENT = 8
UPS_LOW_CELL = 3200  # mV, for a gauge that has not learned its batteries yet


def connect(host: str, port: int, timeout: float, device: str = "") -> socket.socket:
    """A connection that leaves through this network device, whatever the routing table prefers."""
    if not device:
        return socket.create_connection((host, port), timeout=timeout)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.settimeout(timeout)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, device.encode())
        sock.connect((host, port))
    except BaseException:
        sock.close()
        raise
    return sock


def answers(host: str, port: int, timeout: float = 4.0, device: str = "") -> bool:
    """Whether something is there. A refused connection is an answer too."""
    try:
        with connect(host, port, timeout, device):
            return True
    except ConnectionRefusedError:
        return True
    except OSError:
        return False


def address(host: str) -> str:
    """The IPv4 address of a name, or nothing when nobody answers to it."""
    try:
        return str(socket.getaddrinfo(host, None, socket.AF_INET, socket.SOCK_STREAM)[0][4][0])
    except OSError:
        return ""


def way_out(route: str, cell: bool = False) -> tuple[str, str]:
    """The device and router address of the way to the internet, from the text of
    /proc/net/route: the house's own, or the modem's. Empty when there is none."""
    for line in route.splitlines()[1:]:
        f = line.split()
        if len(f) > 6 and f[1] == "00000000" and int(f[3], 16) & 2:
            if (int(f[6]) == CELL_METRIC) == cell:
                return f[0], socket.inet_ntoa(bytes.fromhex(f[2])[::-1])
    return "", ""


def routes() -> str:
    try:
        return Path("/proc/net/route").read_text(encoding="ascii")
    except OSError:
        return ""


def internet_answers() -> bool:
    """Through the house's own line only: the modem working does not end an outage."""
    device, _ = way_out(routes())
    return bool(device) and any(answers(ip, port, device=device) for ip, port in INTERNET)


def router_answers() -> bool:
    _, ip = way_out(routes())
    return bool(ip) and any(answers(ip, p) for p in ROUTER_PORTS)


def boot_seconds() -> int:
    try:
        return int(float(Path("/proc/uptime").read_text(encoding="ascii").split()[0]))
    except (OSError, ValueError):
        return 0


def wired_link(root: Path = Path("/sys/class/net")) -> bool:
    """Whether the cable to the router carries a signal. It stops when the router has no power."""
    for port in root.glob("e*"):
        try:
            if (port / "carrier").read_text(encoding="ascii").strip() == "1":
                return True
        except OSError:  # that port is switched off
            continue
    return False


class Relay:
    """One relay, driven by a GPIO pin through the kernel's own interface (linux/gpio.h, version 2).
    The board pulls in when its input is LOW. At rest the pin is not even claimed: it is then an
    input with the Pi's pull-up, which is how it also is while the Pi starts, and the relay is
    off. The kernel puts it back there when this program dies in the middle of a cut."""

    GET_LINE = 0xC250B407  # GPIO_V2_GET_LINE_IOCTL
    SET_VALUES = 0xC010B40F  # GPIO_V2_LINE_SET_VALUES_IOCTL
    ACTIVE_LOW, OUTPUT = 1 << 1, 1 << 3

    def __init__(self, gpio: int, chip: str = "/dev/gpiochip0") -> None:
        self.gpio, self.chip = gpio, chip

    def request(self) -> bytearray:
        """struct gpio_v2_line_request for this one pin, as an output that starts at rest."""
        return bytearray(
            struct.pack(
                "=64I32sQI20s240sII20si",
                self.gpio, *([0] * 63), b"avatar-net", self.ACTIVE_LOW | self.OUTPUT, 0, b"", b"",
                1, 0, b"", 0,
            )
        )  # fmt: skip

    def hold(self, seconds: float, sleep: Callable[[float], None] = time.sleep) -> None:
        """Pulls the relay in for so long, then lets it go, whatever happens meanwhile."""
        chip = os.open(self.chip, os.O_RDWR | os.O_CLOEXEC)
        try:
            asked = self.request()
            fcntl.ioctl(chip, self.GET_LINE, asked)
        finally:
            os.close(chip)
        line = struct.unpack_from("=i", asked, len(asked) - 4)[0]
        try:
            fcntl.ioctl(line, self.SET_VALUES, struct.pack("=QQ", 1, 1))
            sleep(seconds)
        finally:
            try:
                fcntl.ioctl(line, self.SET_VALUES, struct.pack("=QQ", 0, 1))
            finally:
                os.close(line)


def boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
    except OSError:
        return ""


class Router:
    """When the router's power is switched, and the switching. It does nothing until a test has
    seen the router really lose its power (`armed`), and stops again when a cut does not do that."""

    def __init__(
        self,
        relay: Any,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        link: Callable[[], bool] = wired_link,
        boot: Callable[[], str] = boot_id,
    ) -> None:
        self.relay, self.clock, self.sleep, self.link = relay, clock, sleep, link
        self._armed, self._failed, self._hold, self._file = (
            HOME / "router.armed", HOME / "router.failed", HOME / "router.hold", HOME / "cuts.json",
        )  # fmt: skip
        self._boot = boot()
        self.cuts: list[float] = self._read()

    def _read(self) -> list[float]:
        """The last day's restarts. This clock begins at each start of the Pi, so those from
        before it count as made at the start: too careful, never too often."""
        try:
            kept = json.loads(self._file.read_text(encoding="utf-8"))
            same = kept["boot"] == self._boot
            return [float(t) if same else 0.0 for t in kept["at"]][-RESTARTS_A_DAY:]
        except FileNotFoundError:
            return []
        except (OSError, ValueError, KeyError, TypeError):
            return [self.clock()] * RESTARTS_A_DAY  # unreadable: none for a day

    def state(self) -> str:
        return "failed" if self._failed.exists() else "armed" if self._armed.exists() else ""

    def hold(self, on: bool) -> None:
        """the owner's emergency stop, as the avatar passed it on. Kept over a power cut."""
        if on:
            self._hold.touch()
        else:
            self._hold.unlink(missing_ok=True)

    def refuses(self) -> str:
        """Why the router may not be switched now, whoever asks. Nothing when it may."""
        now = self.clock()
        if self.state() != "armed":
            return "not ready"
        if self._hold.exists():
            return "held"
        if sum(now - t < DAY for t in self.cuts) >= RESTARTS_A_DAY:
            return "too often"
        if self.cuts and now - self.cuts[-1] < RESTART_GAPS[1]:
            return "too soon"
        # No signal on the cable: it was pulled out, or the router has no power already.
        return "" if self.link() else "no cable"

    def due(self, began: float, seen_online: bool) -> bool:
        now = self.clock()
        if now - began < (RESTART_AFTER if seen_online else FIRST_SIGHT_AFTER):
            return False
        tries = sum(t >= began for t in self.cuts)
        if tries >= len(RESTART_GAPS):
            return False
        if self.cuts and now - self.cuts[-1] < RESTART_GAPS[tries]:
            return False
        return not self.refuses()

    def _cut(self, seconds: float) -> bool:
        """Off and on. True when the cable went dead meanwhile, so the router really was off."""
        dead: list[bool] = []

        def wait(total: float) -> None:
            until = self.clock() + total
            while (left := until - self.clock()) > 0:
                self.sleep(min(1.0, left))
                dead.append(not self.link())

        self.relay.hold(seconds, wait)
        return any(dead)

    def restart(self) -> bool:
        """One restart, written down first: when that fails, nothing is switched."""
        cuts = [*self.cuts, self.clock()][-RESTARTS_A_DAY:]
        tmp = self._file.with_suffix(".new")
        tmp.write_text(json.dumps({"boot": self._boot, "at": cuts}), encoding="utf-8")
        tmp.replace(self._file)
        self.cuts = cuts
        if self._cut(OFF_SECONDS):
            return True
        self._failed.touch()  # a loose wire: a person has to look, and run the test again
        return False

    def test(self) -> str:
        """For install.sh, with the relay freshly wired. Nothing when the router lost its power
        and is trusted from now on; else what is wrong."""
        self._armed.unlink(missing_ok=True)
        if not self.link():
            return "There is no signal on this Pi's network cable. Plug it into the router first."
        try:
            dead = self._cut(TEST_SECONDS)
        except OSError as exc:
            return (
                f"The relay's pin could not be used ({errno.errorcode.get(exc.errno or 0, exc)})."
            )
        if not dead:
            return (
                "The router kept its power, so it will not be restarted by itself. Check that its "
                "cord goes through COM and NC, and the four wires to the Pi."
            )
        self._failed.unlink(missing_ok=True)
        self._armed.touch()
        return ""


class Watch:
    """What has been seen so far. `look` runs one round of checks."""

    def __init__(
        self,
        devices: list[dict[str, str]],
        *,
        clock: Callable[[], float] = time.monotonic,
        internet: Callable[[], bool] = internet_answers,
        router: Callable[[], bool] = router_answers,
        find: Callable[[str], str] = address,
        device: Callable[[str], bool] = lambda ip: answers(ip, 22),
        power: Router | None = None,
    ) -> None:
        self.devices, self.clock = devices, clock
        self._internet, self._router, self._find, self._device = internet, router, find, device
        self.up: dict[str, bool | None] = {d["id"]: None for d in devices}
        self._missed = {d["id"]: 0 for d in devices}
        self._last_ip: dict[str, str] = {}
        self._out = 0  # rounds in a row without internet
        self._began = 0.0
        self._router_missed = 0
        self._judged = 0  # rounds that count for whose fault it is
        self._power, self._seen_online = power, False
        self._cuts: list[float] = []  # restarts in this outage
        # what, from, to, restarts, the last of them (this clock)
        self.outages: list[tuple[str, float, float, int, float]] = []

    def look(self) -> None:
        now = self.clock()
        online = self._internet()
        # Some routers answer on none of the ports: with the internet there, it works.
        router = online or self._router()
        if online:
            if self._out >= INTERNET_MISSES:
                what = str((self.out() or {})["what"])
                last = self._cuts[-1] if self._cuts else now
                over = (what, self._began, now, len(self._cuts), last)
                self.outages = [*self.outages, over][-KEEP_OUTAGES:]
            self._out = self._router_missed = self._judged = 0
            self._seen_online, self._cuts = True, []
        else:
            if not self._out:
                self._began = now
            self._out += 1
            if not self._cuts:  # a router that was just switched off proves nothing
                self._judged += 1
                self._router_missed += not router
            if self._power and self._power.due(self._began, self._seen_online):
                self._restart(now)
                return
        if not router:
            return  # with the router gone nothing can be seen: no device is to blame
        for d in self.devices:
            i = d["id"]
            ip = self._find(d["host"]) or self._last_ip.get(i, "")
            if ip and self._device(ip):
                self._last_ip[i], self._missed[i], self.up[i] = ip, 0, True
                continue
            self._missed[i] += 1
            if self.up[i] is not None and self._missed[i] >= DEVICE_MISSES:
                self.up[i] = False

    def _restart(self, now: float) -> str:
        assert self._power is not None
        try:
            if not self._power.restart():
                return "kept its power"
        except OSError as exc:  # no pin, or a full disk; the watch goes on
            print(f"router: {type(exc).__name__}: {exc}", file=sys.stderr)
            return "not ready"
        if self._out:
            self._cuts.append(now)
        return "done"

    def ask_restart(self) -> str:
        """the owner asked for a restart: what came of it."""
        if self._power is None:
            return "not ready"
        return self._power.refuses() or self._restart(self.clock())

    def out(self) -> dict[str, Any] | None:
        """The outage that is going on, once it counts as one."""
        if self._out < INTERNET_MISSES:
            return None
        what = "router" if self._router_missed * 2 > self._judged else "internet"
        return {"what": what, "for_s": round(self.clock() - self._began)}

    def online(self) -> bool:
        return not self._out

    def report(self) -> dict[str, Any]:
        now = self.clock()
        return {
            "up": {i: v for i, v in self.up.items() if v is not None},
            "boot_s": boot_seconds(),
            "outages": [
                {
                    "what": w, "began_s": round(now - a), "ended_s": round(now - b),
                    "restarts": n, "restart_s": round(now - last),
                }
                for w, a, b, n, last in self.outages
            ],
            "router": self._power.state() if self._power else "",
        }  # fmt: skip


class NoLine(Exception):
    """The cellular line cannot be used. Its text is one of a few the avatar knows (netwatch.py)."""


class Modem:
    """The USB modem (a Zoom 4630, Cinterion ELS61 inside). It has no power until it is needed, so
    it draws nothing on an ordinary day. install.sh lets this program write the switches of the
    Pi's four USB sockets, which go on and off together, and names the modem's parts."""

    def __init__(
        self,
        apn: str,
        *,
        root: Path = Path("/"),
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        route: Callable[[], str] = routes,
    ) -> None:
        self.apn, self.clock, self.sleep, self.route = apn, clock, sleep, route
        self._port, self._net = root / "dev/avatar-cell", root / "sys/class/net"
        self._usb = root / "sys/bus/usb/devices"
        self._switches = [self._usb / f"1-1:1.0/1-1-port{n}/disable" for n in range(2, 6)]

    def _alone(self) -> bool:
        """Whether nothing else is plugged in that would lose its power too."""
        return sum((self._usb / f"1-1.{n}").exists() for n in range(2, 6)) <= 1

    def switch(self, on: bool) -> None:
        if not on and not self._alone():
            return
        for port in self._switches if on else reversed(self._switches):
            try:
                port.write_text("0" if on else "1", encoding="ascii")
            except OSError as exc:
                print(f"modem: {port} stays as it is, {exc}", file=sys.stderr)

    def _until(self, ready: Callable[[], Any], seconds: float, wrong: str) -> Any:
        until = self.clock() + seconds
        while not (got := ready()):
            if self.clock() >= until:
                raise NoLine(wrong)
            self.sleep(1)
        return got

    def _say(self, fd: int, command: str, seconds: float = 5) -> str:
        """One AT command and everything the modem says to it."""
        os.write(fd, command.encode() + b"\r")
        got, until = b"", self.clock() + seconds
        while (left := until - self.clock()) > 0:
            if select.select([fd], [], [], left)[0]:
                got += os.read(fd, 1024)
                if re.search(rb"(^|\n)(OK|ERROR|\+CM[ES] ERROR:[^\r\n]*)\r?\n", got):
                    break
        return got.decode("ascii", "replace")

    def device(self) -> str:
        return way_out(self.route(), cell=True)[0]

    def open(self) -> str:
        """Power, network, connection. The name of its network device."""
        if device := self.device():
            return device
        self.switch(True)
        self._until(self._port.exists, 60, "no modem")
        try:
            fd = os.open(self._port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        except OSError as exc:
            raise NoLine("no modem") from exc
        try:
            tty.setraw(fd)
            self._until(lambda: "OK" in self._say(fd, "ATE0", 2), 30, "no modem")
            if "READY" not in self._say(fd, "AT+CPIN?"):
                self.sleep(5)  # a SIM takes a moment after the power came
                if "READY" not in self._say(fd, "AT+CPIN?"):
                    raise NoLine("no SIM")
            if f'"{self.apn}"' not in self._say(fd, "AT+CGDCONT?"):
                self._say(fd, f'AT+CGDCONT=1,"IP","{self.apn}"')
                self._say(fd, "AT+COPS=2", 30)  # sign in again, under that name
                self._say(fd, "AT+COPS=0", 60)
            self._until(
                lambda: re.search(r"\+CEREG: \d,[15]\b", self._say(fd, "AT+CEREG?")),
                120, "no network",
            )  # fmt: skip
            self._say(fd, "AT^SWWAN=1,1", 30)  # an error may mean it is on already: the route tells
        except OSError as exc:
            raise NoLine("no modem") from exc
        finally:
            os.close(fd)
        return str(self._until(self.device, 60, "no connection"))

    def bytes(self) -> int:
        """What went through since it was switched on, both ways, as the kernel counted it."""
        total = 0
        for f in self._net.glob("cell*/statistics/[rt]x_bytes"):
            try:
                total += int(f.read_text(encoding="ascii"))
            except (OSError, ValueError):
                continue
        return total


class Line:
    """The cellular line: one report at a time to the avatar, and a limit on each day's data."""

    def __init__(
        self,
        modem: Any,
        daily_bytes: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
        boot: Callable[[], str] = boot_id,
        guard: Path = Path("/run/avatar-cell-guard"),
    ) -> None:
        self.modem, self.cap, self.clock, self.wall = modem, daily_bytes, clock, wall
        self._guard, self._boot = guard, boot()
        self._on, self._ips = HOME / "backup.on", HOME / "service.ips"
        self._data, self._said = HOME / "cell.json", HOME / "cell.state"
        self._counted = 0  # of the modem's own count
        self._retry, self._fails, self._power = 0.0, 0, True  # it has power when the Pi starts
        self._began, self._used = self._read()

    def ready(self) -> bool:
        """Installed (docs/backup-line.md), with the firewall's limit in place."""
        return self._on.exists() and self._guard.exists()

    def state(self) -> str:
        """How the last try went: nothing before the first one."""
        try:
            return self._said.read_text(encoding="utf-8") if self._on.exists() else ""
        except OSError:
            return ""

    def _note(self, state: str) -> None:
        # Written each time: the file's age says when the line was last tried.
        try:
            self._said.write_text(state, encoding="utf-8")
        except OSError as exc:
            print(f"line: {exc}", file=sys.stderr)

    def _read(self) -> tuple[float, int]:
        """When this day of data began and what it has used. This clock starts at each start of
        the Pi, so a day from before counts as begun then: too careful, never too much."""
        try:
            kept = json.loads(self._data.read_text(encoding="utf-8"))
            return (float(kept["began"]) if kept["boot"] == self._boot else 0.0), int(kept["used"])
        except FileNotFoundError:
            return self.clock(), 0
        except (OSError, ValueError, KeyError, TypeError):
            return self.clock(), self.cap

    def _count(self) -> None:
        total = self.modem.bytes()
        self._used += total - self._counted if total >= self._counted else total
        self._counted = total
        tmp = self._data.with_suffix(".new")
        kept = {"boot": self._boot, "began": self._began, "used": self._used}
        tmp.write_text(json.dumps(kept), encoding="utf-8")
        tmp.replace(self._data)

    def remember(self, url: str) -> None:
        """The avatar's addresses, looked up while the internet works: in an outage nobody
        answers that question."""
        host = str(urllib.parse.urlsplit(url).hostname)
        found = socket.getaddrinfo(host, 443, socket.AF_INET, socket.SOCK_STREAM)
        ips = " ".join(sorted({str(f[4][0]) for f in found})[:4])
        if not self._ips.exists() or self._ips.read_text(encoding="ascii") != ips:
            self._ips.write_text(ips, encoding="ascii")

    def test_due(self) -> bool:
        if not self.ready():
            return False
        try:
            age = self.wall() - self._said.stat().st_mtime
        except OSError:
            return True
        return age >= (CELL_TEST if self.state() == "works" else DAY)

    def send(self, url: str, body: dict[str, Any]) -> dict[str, Any] | None:
        """The avatar's answer, or None when it did not get through. After a failure the modem is
        switched off and the next try waits longer, up to half an hour."""
        now = self.clock()
        if not self.ready() or now < self._retry:
            return None
        if now - self._began >= DAY:
            self._began, self._used = now, 0
        try:
            if self._used + CELL_ROOM > self.cap:
                raise NoLine("no data left")
            self._power = True
            device = self.modem.open()
            try:
                answer = self._post(url, body, device)
            finally:
                self._count()  # when it can't be written down, the line is not used
        except (NoLine, OSError, ValueError, http.client.HTTPException) as exc:
            wrong = str(exc) if isinstance(exc, NoLine) else "no answer"
            print(f"line: {wrong}, {type(exc).__name__}: {exc}", file=sys.stderr)
            self._note(wrong)
            self.close()
            self._fails += 1
            self._retry = self.clock() + min(1800, 60 * 2**self._fails)
            return None
        self._note("works")
        self._fails = 0
        return answer

    def close(self) -> None:
        if not self._power:
            return
        self.modem.switch(False)
        self._power = False
        self._counted = 0  # it counts from zero when it is switched on

    def _post(self, url: str, body: dict[str, Any], device: str) -> dict[str, Any]:
        to = urllib.parse.urlsplit(url)
        try:
            ips = self._ips.read_text(encoding="ascii").split()
        except OSError:
            ips = []
        wrong: Exception = NoLine("no answer")
        for ip in ips:
            http_ = http.client.HTTPSConnection(str(to.hostname), to.port or 443, timeout=45)
            try:
                raw = connect(ip, to.port or 443, 45, device)
                try:
                    http_.sock = self.tls().wrap_socket(raw, server_hostname=to.hostname)
                except BaseException:
                    raw.close()
                    raise
                headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
                http_.request("POST", to.path, json.dumps(body).encode(), headers)
                resp = http_.getresponse()
                if resp.status == 200:
                    answer = resp.read(200).decode("utf-8", "replace")
                    _taken(answer)
                    return parsed(answer)
                wrong = NoLine("no answer")
            except OSError as exc:
                wrong = exc
            finally:
                http_.close()
        raise wrong

    @staticmethod
    def tls() -> ssl.SSLContext:
        return ssl.create_default_context()


class Battery:
    """The battery board under the Pi (Waveshare UPS HAT (E)), read over I2C.
    https://docs.waveshare.com/UPS-HAT-E-Tutorials-Register"""

    I2C_SLAVE = 0x0703

    def __init__(self, read: Callable[[int, int], bytes] | None = None) -> None:
        self._registers = read or self._i2c
        self._on, self._met = HOME / "backup.on", HOME / "battery.seen"
        self._off = HOME / "power.off"
        self._missed = self._lows = 0
        self.now: dict[str, Any] | None = None  # power there?, percent, minutes left

    def _i2c(self, register: int, size: int) -> bytes:
        fd = os.open(UPS_BUS, os.O_RDWR | os.O_CLOEXEC)
        try:
            fcntl.ioctl(fd, self.I2C_SLAVE, UPS_ADDRESS)
            os.write(fd, bytes([register]))
            return os.read(fd, size)
        finally:
            os.close(fd)

    def look(self) -> None:
        if not self._on.exists():
            return
        try:
            mains = bool(self._registers(0x02, 1)[0] & 0x20)
            percent, _, minutes = struct.unpack("<HHH", self._registers(0x24, 6))
            cells = [c for c in struct.unpack("<4H", self._registers(0x30, 8)) if c]
            if percent > 100:
                raise ValueError(f"{percent} percent")
        except (OSError, ValueError, IndexError, struct.error) as exc:
            self._missed += 1
            if self._missed == 3 and self._met.exists():
                print(f"battery: {type(exc).__name__}: {exc}", file=sys.stderr)
                self.now = None
            return
        if not self._met.exists():
            self._met.touch()
        self._missed = 0
        low = not mains and (percent <= UPS_LOW_PERCENT or min(cells, default=9999) <= UPS_LOW_CELL)
        self._lows = self._lows + 1 if low else 0  # twice in a row: one odd reading is no reason
        self.now = {"mains": mains, "percent": percent, "minutes": minutes, "low": self._lows > 1}

    def state(self) -> dict[str, Any] | str:
        """The last reading; "silent" when a board that was there stopped answering."""
        if self.now is not None:
            return self.now
        return "silent" if self._missed >= 3 and self._met.exists() else ""

    def news(self) -> tuple[Any, ...]:
        return (self.now["mains"], self.now["low"]) if self.now else (self.state(),)

    def switch_off(self) -> None:
        """Asks systemd (install.sh) to shut the Pi down and the board to cut its power. The
        board starts the Pi again when the power at home is back."""
        self._off.touch()


def load_config() -> dict[str, Any]:
    out: dict[str, Any] = json.loads((HOME / "config.json").read_text(encoding="utf-8"))
    return out


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 - https from config
        data: bytes = resp.read()
    return data


def post(url: str, body: dict[str, Any]) -> str:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310
        said: bytes = resp.read(100)
    answer = said.decode("utf-8", "replace").strip()
    _taken(answer)
    return answer


def _taken(answer: str) -> None:
    """Raises unless the avatar said it has the report: a portal's sign-in page is a 200 too."""
    if parsed(answer).get("ok") is not True:
        raise NoLine("the answer is not the avatar's")


def parsed(answer: str) -> dict[str, Any]:
    try:
        got = json.loads(answer)
    except ValueError:
        return {}
    return got if isinstance(got, dict) else {}


class Wish:
    """A restart of the router that the owner asked for. Its name is written down before anything is
    switched, so the same request, repeated in every answer until the avatar hears of it, counts
    once."""

    def __init__(self) -> None:
        self._file = HOME / "asked.json"
        try:
            kept = json.loads(self._file.read_text(encoding="utf-8"))
            self.done = [str(kept[0]), str(kept[1])]
        except (OSError, ValueError, IndexError, KeyError, TypeError):
            self.done = []

    def _write(self, name: str, how: str) -> None:
        self._file.write_text(json.dumps([name, how]), encoding="utf-8")
        self.done = [name, how]

    def grant(self, name: str, watch: Watch) -> None:
        if self.done[:1] == [name]:
            return
        self._write(name, "broken off")  # what is said if the Pi dies in the middle
        self._write(name, watch.ask_restart())


def installed_version() -> str:
    try:
        return (HOME / "version").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _install(files: dict[str, bytes]) -> None:
    """All of these files in place, or none. A checksum only says the bytes arrived: code that
    this device's Python cannot compile would leave it dead, with no way to update itself. Every
    file is on the disk before the first one is replaced, so a disk that fills changes nothing."""
    for name, data in files.items():
        if name.endswith(".py"):
            compile(data, name, "exec")  # a SyntaxError or ValueError refuses the update
    new = {name: HOME / f".{name}.new" for name in files}
    try:
        for name, data in files.items():
            new[name].write_bytes(data)
        for name, tmp in new.items():
            tmp.replace(HOME / name)
    except OSError:
        for tmp in new.values():
            tmp.unlink(missing_ok=True)
        raise


def update(url: str) -> bool:
    """True when new files were written (the caller exits so systemd starts them)."""
    manifest = json.loads(_get(f"{url}/manifest.json"))
    version, files = str(manifest["version"]), manifest["files"]
    if version == installed_version():
        return False
    if set(files) != set(FILES):
        raise ValueError("the manifest lists other files than this agent has")
    fetched = {name: _get(f"{url}/{name}") for name in FILES}
    for name, data in fetched.items():
        if hashlib.sha256(data).hexdigest() != files[name]:
            raise ValueError(f"{name}: checksum does not match the manifest")
    _install({**fetched, "version": version.encode()})
    return True


def router_of(cfg: dict[str, Any]) -> Router | None:
    return Router(Relay(int(cfg["relay"]["gpio"]))) if cfg.get("relay") else None


def test_relay() -> int:
    power = router_of(load_config())
    print("Turning the router off for ten seconds...", flush=True)
    wrong = (
        power.test() if power else "This Pi is not the one with the relay (config/netwatch.yaml)."
    )
    print(wrong or "It lost its power and has it back. From now on this Pi restarts it by itself.")
    return 1 if wrong else 0


class Books:
    """The recorder of order books: its file, checked against the config's SHA-256, and its
    process. It has no part in the watch, so whatever goes wrong here is printed and left."""

    def __init__(self, cfg: dict[str, Any], url: str) -> None:
        self._sum, self._url = str(cfg["sha256"]), url
        self._process: subprocess.Popen[bytes] | None = None
        self._next = float("-inf")
        self.clock: Callable[[], float] = time.monotonic

    def _file(self) -> Path:
        path = HOME / BOOKS
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != self._sum:
            data = _get(f"{self._url}/{BOOKS}")
            if hashlib.sha256(data).hexdigest() != self._sum:
                raise ValueError(f"{BOOKS}: checksum does not match the config")
            _install({BOOKS: data})
        return path

    def keep(self) -> None:
        if self._process is not None and self._process.poll() is None:
            return
        if self.clock() < self._next:
            return
        self._next = self.clock() + BOOKS_AGAIN
        try:
            # systemd stops it together with this program: they share one unit
            self._process = subprocess.Popen(  # noqa: S603 - fixed arguments, no shell
                [sys.executable, "-I", str(self._file())], cwd=HOME, env={}
            )
        except Exception as exc:  # noqa: BLE001 - the watch goes on without it
            print(f"books: {type(exc).__name__}: {exc}", file=sys.stderr)


class Agent:
    """One round a minute: look, then tell the avatar, over whichever line there is."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.url = str(cfg["url"])
        self.power = router_of(cfg)
        self.watch = Watch(cfg["devices"], power=self.power)
        cell = cfg.get("cell")
        self.line = Line(Modem(str(cell["apn"])), int(cell["daily_kb"]) * 1000) if cell else None
        self.battery = Battery() if cell else None
        self.books = Books(cfg["books"], self.url) if cfg.get("books") else None
        self.wish = Wish()
        self.told: tuple[Any, ...] = ()
        self.last_report = float("-inf")
        self.clock: Callable[[], float] = time.monotonic
        if self.line and self.line.ready():
            self.line.close()  # the modem has power after a start of the Pi

    def body(self) -> dict[str, Any]:
        out = self.watch.report() | {"line": "wired", "asked": self.wish.done}
        if self.line and self.battery:
            out |= {"cell": self.line.state(), "battery": self.battery.state()}
        return out

    def _news(self) -> tuple[Any, ...]:
        return (
            dict(self.watch.up), self.power.state() if self.power else "", tuple(self.wish.done),
            self.battery.news() if self.battery else (), self.line.state() if self.line else "",
        )  # fmt: skip

    def _heed(self, answer: dict[str, Any]) -> None:
        """The two things the avatar may ask of the one with the relay."""
        if self.power is None:
            return
        self.power.hold(answer.get("hold") is True)
        if isinstance(name := answer.get("restart"), str) and name:
            self.wish.grant(name[:40], self.watch)

    def _wired(self, now: float, news: tuple[Any, ...]) -> None:
        if now - self.last_report < REPORT_SECONDS and news == self.told and not self.watch.outages:
            return
        sent = len(self.watch.outages)
        try:
            answer = parsed(post(self.url, self.body()))
        except Exception as exc:  # noqa: BLE001 - tried again in a minute
            print(f"report: {type(exc).__name__}: {exc}", file=sys.stderr)
            return
        self.last_report, self.told = now, news
        self.watch.outages = self.watch.outages[sent:]  # kept until the avatar has them
        self._heed(answer)

    def _cellular(self, now: float, news: tuple[Any, ...], out: dict[str, Any]) -> None:
        assert self.line is not None
        every = CELL_REPORTS[out["for_s"] >= 3600]
        if now - self.last_report < every and news == self.told:
            return
        # Outages that are over stay here until the internet is back: the avatar hears of them then.
        body = self.body() | {"line": "cell", "out": out, "outages": []}
        if (answer := self.line.send(self.url, body)) is not None:
            self.last_report, self.told = now, news
            self._heed(answer)

    def remember(self) -> None:
        if self.line and self.line.ready():
            try:
                self.line.remember(self.url)
            except OSError as exc:  # the addresses from before still stand
                print(f"line: {type(exc).__name__}: {exc}", file=sys.stderr)

    def round(self) -> None:
        now = self.clock()
        self.watch.look()
        if self.battery:
            self.battery.look()
        news, out = self._news(), self.watch.out()
        if out and self.line and self.line.ready():
            self._cellular(now, news, out)
        else:
            self._wired(now, news)
            if self.line and self.line.ready() and self.watch.online():
                if self.line.test_due():
                    self.remember()
                    self.line.send(self.url, self.body() | {"outages": []})
                self.line.close()
        if self.battery and self.battery.now and self.battery.now["low"]:
            self.battery.switch_off()  # it has just told the avatar, if there was any way to
        if self.books and self.watch.online():
            self.books.keep()


def main() -> int:
    agent = Agent(load_config())
    last_update = float("-inf")
    while True:
        start = time.monotonic()
        agent.round()
        if start - last_update >= UPDATE_SECONDS and agent.watch.online():
            last_update = start
            try:
                if update(agent.url):
                    return 0
            except Exception as exc:  # noqa: BLE001 - keep watching on the old version
                print(f"update: {type(exc).__name__}: {exc}", file=sys.stderr)
            agent.remember()
        time.sleep(max(5.0, CHECK_SECONDS - (time.monotonic() - start)))


if __name__ == "__main__":
    sys.exit(test_relay() if sys.argv[1:] == ["--test-relay"] else main())
