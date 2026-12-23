"""The display laptop's own light switch (docs/display.md). the owner, 2026-12-23: "If the screen is
illuminated when no one is nearby, we are wasting energy".

Runs on the laptop, as root, with Python's standard library alone. Every ten seconds it asks the
avatar whether the owner is at his desk. Away: the panel's backlight goes off, not just the picture.
Back, or anyone touches the screen, the trackpad or a key: it comes on. Whenever nobody can tell
(no chair sensor, no connection), it stays on.

While the light is off the input devices are held here, so the touch that wakes the screen never
reaches the page: it cannot rate a find nobody could see.
"""

from __future__ import annotations

import fcntl
import os
import select
import signal
import sys
import threading
import time
import urllib.request
from pathlib import Path

EVIOCGRAB = 0x40044590  # linux/input.h: hold a device, so nothing else gets its events
POLL_S = 10
MISSES = 3  # answers missed in a row before it counts as not knowing
AWAKE_S = 300  # a touch keeps it lit this long
QUIET_S = 0.5  # the waking touch is over once nothing came for this long
# A device can wake the screen if it has one of these: space bar, left button, touch.
KEYS = (57, 272, 330)


class Backlight:
    """Every panel light under /sys/class/backlight. None at all on a plain monitor."""

    def __init__(self, root: Path = Path("/sys/class/backlight")) -> None:
        self._panels = sorted(root.iterdir()) if root.is_dir() else []
        self._was: dict[Path, int] = {}
        for p in self._panels:
            level, most = (int((p / n).read_text()) for n in ("brightness", "max_brightness"))
            # Dark already: an earlier run was cut off before it could turn the light back on.
            self._was[p] = level or max(1, most * 6 // 10)
        self.lit = False
        self.set(True)

    def __bool__(self) -> bool:
        return bool(self._panels)

    def set(self, on: bool) -> None:
        if on == self.lit:
            return
        for p in self._panels:
            if not on:
                self._was[p] = int((p / "brightness").read_text()) or self._was[p]
            # Drivers differ in which of the two they obey: 4 is "powered off", 0 is "on".
            for name, value in (("bl_power", 0 if on else 4), ("brightness", self._was[p] if on else 0)):  # fmt: skip
                try:
                    (p / name).write_text(str(value))
                except OSError as exc:
                    print(f"{p.name}/{name}: {exc}", flush=True)
        self.lit = on


def can_wake(event: str, root: Path = Path("/sys/class/input")) -> bool:
    """Whether this is a touch screen, trackpad, mouse or keyboard. A power button, a lid switch or
    a motion sensor is not, and stays out of our hands."""
    try:
        words = (root / event / "device/capabilities/key").read_text().split()
    except OSError:
        return False
    bits = 0
    for word in words:  # 64 bits each, the highest first
        bits = bits << 64 | int(word, 16)
    return any(bits >> k & 1 for k in KEYS)


class Inputs:
    """The devices that can wake the screen, plugged in or out at any time."""

    def __init__(self) -> None:
        self._open: dict[str, int] = {}
        self._held = False

    def look(self) -> None:
        there = {n for n in os.listdir("/dev/input") if n.startswith("event") and can_wake(n)}
        for name in there - set(self._open):
            try:
                self._open[name] = os.open(f"/dev/input/{name}", os.O_RDONLY | os.O_NONBLOCK)
            except OSError:
                continue
            if self._held:
                self._grab(self._open[name], True)
        for name in set(self._open) - there:
            os.close(self._open.pop(name))

    def _grab(self, fd: int, held: bool) -> None:
        try:
            fcntl.ioctl(fd, EVIOCGRAB, int(held))
        except OSError:
            pass  # someone else holds it, or it is gone

    def hold(self, held: bool) -> None:
        if held != self._held:
            self._held = held
            for fd in self._open.values():
                self._grab(fd, held)

    def wait(self, seconds: float) -> bool:
        """True as soon as something is touched; its events are read away."""
        ready, _, _ = select.select(list(self._open.values()), [], [], seconds)
        for fd in ready:
            try:
                while os.read(fd, 4096):
                    pass
            except BlockingIOError:
                pass
            except OSError:  # unplugged
                for name in [n for n, f in self._open.items() if f == fd]:
                    os.close(self._open.pop(name))
        return bool(ready)


class Desk:
    """What the avatar last said, asked in the background so a touch never waits for it."""

    def __init__(self, url: str) -> None:
        self._url, self._missed = url, 0
        self.away = False

    def ask(self) -> None:
        try:
            with urllib.request.urlopen(self._url, timeout=20) as r:
                self.away = r.read(100).strip() == b"away"
            self._missed = 0
        except Exception as exc:  # noqa: BLE001 - any failure means the same: it does not know
            self._missed += 1
            if self._missed == MISSES:
                print(f"no answer: {type(exc).__name__}", flush=True)
            if self._missed >= MISSES:
                self.away = False

    def run(self) -> None:
        while True:
            self.ask()
            time.sleep(POLL_S)


class Switch:
    def __init__(self, light: Backlight, inputs: Inputs, desk: Desk) -> None:
        self._light, self._inputs, self._desk = light, inputs, desk
        self._touched = -float(AWAKE_S)

    def step(self, now: float, wait: float = 1.0) -> None:
        """One look, about a second long: a touch, or what the avatar said meanwhile."""
        if self._inputs.wait(wait):
            self._touched = now
            if not self._light.lit:
                self._light.set(True)
                while self._inputs.wait(QUIET_S):  # until the finger is off the glass
                    pass
        lit = not self._desk.away or now - self._touched < AWAKE_S
        self._light.set(lit)
        self._inputs.hold(not lit)


def main() -> None:
    light = Backlight()
    if not light:
        print("no panel light to switch here", flush=True)
        return
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    inputs, desk = Inputs(), Desk(Path("/opt/avatar-display/url").read_text().strip() + "/desk")
    threading.Thread(target=desk.run, daemon=True).start()
    switch, looked = Switch(light, inputs, desk), -float(POLL_S)
    try:
        while True:
            now = time.monotonic()
            if now - looked >= POLL_S:
                inputs.look()
                looked = now
            switch.step(now)
    finally:
        light.set(True)


if __name__ == "__main__":
    main()
