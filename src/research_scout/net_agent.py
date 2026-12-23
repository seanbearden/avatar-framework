#!/usr/bin/env python3
"""The avatar's agent on a network watcher: an older Raspberry Pi wired to the router
(docs/netwatch.md). The chat service serves this file under the watcher's own signed address;
install.sh puts it in /opt/avatar-net and runs it as the unprivileged user avatar-net.

Once a minute it tries to open a connection to the router, to two well-known internet addresses
and to the devices named in its config, and closes it at once. It sends nothing over them, and
it looks at nothing else in the house. It reports to the avatar every five minutes, and at once
when something changed. An internet outage is remembered and reported when it is over.

Ages are sent in seconds, never clock times: these boards have no clock of their own, and after
a power cut theirs is wrong until the network is back.

Every six hours it reads the manifest: when the version changed, it fetches the two files, checks
each SHA-256, replaces them and exits, and systemd starts the new version. Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import socket
import sys
import time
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
INTERNET_MISSES = 3  # checks in a row before the internet counts as out
DEVICE_MISSES = 5  # a device on Wi-Fi may miss a few
INTERNET = (("1.1.1.1", 443), ("8.8.8.8", 443))  # addresses, so a DNS fault is not an outage
ROUTER_PORTS = (80, 443, 53)
KEEP_OUTAGES = 20


def answers(host: str, port: int, timeout: float = 4.0) -> bool:
    """Whether something is there. A refused connection is an answer too."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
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


def gateway(route: str) -> str:
    """The router's address, from the text of /proc/net/route."""
    for line in route.splitlines()[1:]:
        f = line.split()
        if len(f) > 3 and f[1] == "00000000" and int(f[3], 16) & 2:
            return socket.inet_ntoa(bytes.fromhex(f[2])[::-1])
    return ""


def internet_answers() -> bool:
    return any(answers(ip, port) for ip, port in INTERNET)


def router_answers() -> bool:
    try:
        ip = gateway(Path("/proc/net/route").read_text(encoding="ascii"))
    except OSError:
        return False
    return bool(ip) and any(answers(ip, p) for p in ROUTER_PORTS)


def boot_seconds() -> int:
    try:
        return int(float(Path("/proc/uptime").read_text(encoding="ascii").split()[0]))
    except (OSError, ValueError):
        return 0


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
    ) -> None:
        self.devices, self.clock = devices, clock
        self._internet, self._router, self._find, self._device = internet, router, find, device
        self.up: dict[str, bool | None] = {d["id"]: None for d in devices}
        self._missed = {d["id"]: 0 for d in devices}
        self._last_ip: dict[str, str] = {}
        self._out = 0  # rounds in a row without internet
        self._began = 0.0
        self._router_missed = 0
        self.outages: list[tuple[str, float, float]] = []  # what, from, to (this clock)

    def look(self) -> None:
        now = self.clock()
        online = self._internet()
        # Some routers answer on none of the ports: with the internet there, it works.
        router = online or self._router()
        if online:
            if self._out >= INTERNET_MISSES:
                what = "router" if self._router_missed * 2 > self._out else "internet"
                self.outages = [*self.outages, (what, self._began, now)][-KEEP_OUTAGES:]
            self._out = self._router_missed = 0
        else:
            if not self._out:
                self._began = now
            self._out += 1
            self._router_missed += not router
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

    def report(self) -> dict[str, Any]:
        now = self.clock()
        return {
            "up": {i: v for i, v in self.up.items() if v is not None},
            "boot_s": boot_seconds(),
            "outages": [
                {"what": w, "began_s": round(now - a), "ended_s": round(now - b)}
                for w, a, b in self.outages
            ],
        }


def load_config() -> dict[str, Any]:
    out: dict[str, Any] = json.loads((HOME / "config.json").read_text(encoding="utf-8"))
    return out


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 - https from config
        data: bytes = resp.read()
    return data


def post(url: str, body: dict[str, Any]) -> None:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30):  # noqa: S310
        pass


def installed_version() -> str:
    try:
        return (HOME / "version").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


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
    for name, data in [*fetched.items(), ("version", version.encode())]:
        tmp = HOME / f".{name}.new"
        tmp.write_bytes(data)
        tmp.replace(HOME / name)
    return True


def main() -> int:
    cfg = load_config()
    url = str(cfg["url"])
    watch = Watch(cfg["devices"])
    last_update = last_report = float("-inf")
    told: dict[str, bool | None] = {}
    while True:
        start = time.monotonic()
        watch.look()
        due = start - last_report >= REPORT_SECONDS
        if due or watch.up != told or watch.outages:
            sent, up = len(watch.outages), dict(watch.up)
            try:
                post(url, watch.report())
                last_report, told = start, up
                watch.outages = watch.outages[sent:]  # kept until the avatar has them
            except Exception as exc:  # noqa: BLE001 - tried again in a minute
                print(f"report: {type(exc).__name__}: {exc}", file=sys.stderr)
        if start - last_update >= UPDATE_SECONDS:
            last_update = start
            try:
                if update(url):
                    return 0
            except Exception as exc:  # noqa: BLE001 - keep watching on the old version
                print(f"update: {type(exc).__name__}: {exc}", file=sys.stderr)
        time.sleep(max(5.0, CHECK_SECONDS - (time.monotonic() - start)))


if __name__ == "__main__":
    sys.exit(main())
