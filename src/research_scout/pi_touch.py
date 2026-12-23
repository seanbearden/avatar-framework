"""The touch screen's half on the Raspberry Pi (docs/touch.md). pi_agent.py runs it beside the
sensors when the device's config has a `touch`. The job publishes it, with touch.hex, next to
the agent.

The screen is a Seeed 2.8 inch touch shield on an Arduino Uno, plugged into the Pi by USB. The
Uno only draws what it is sent and reports presses (arduino/touch.c). This file:

- puts touch.hex on the Uno when it does not answer as the avatar's screen (avrdude);
- asks for four taps on crosses, once, to learn how the glass lines up with the picture;
- shows the finds the avatar sends, one at a time. A tap on a button rates the find; a tap
  anywhere else turns to the next one;
- while nobody sits in the chair, when the device also has a chair sensor, cuts the power of the
  Pi's USB ports, so the Uno, the screen and its light are off (UsbPower). Where it can't do that,
  the screen goes black instead, and a tap on it wakes it, in case the sensor missed him.

Needs python3-serial, python3-pil, avrdude and a font, which install.sh adds.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

HOME = Path(__file__).resolve().parent
FIRMWARE = "2"  # the VERSION in touch.c that this file speaks to
# The Uno R3 as Linux names it, from either Arduino company. Nothing else is ever flashed.
UNO = re.compile(r"^usb-Arduino(__www\.arduino\.cc__0043_|.*_Uno[_-])")
FLASH_TRIES = 3  # per start of the agent
FETCH_SECONDS = 60
NOTICE_SECONDS = 1.2
WAKE_SECONDS = 300  # a tap on the black screen lights it this long
BOOT_SECONDS = 15  # after its power is back, the Uno shows up on USB well within this

WIDTH, HEIGHT = 320, 240
BAR, BUTTONS_TOP = 26, 192
GROUND, INK, SOFT = (10, 14, 24), (240, 242, 248), (150, 160, 180)
BAR_COLOUR = (24, 32, 52)
BUTTONS = [
    ("Useful", "useful", (22, 110, 62)),
    ("Not useful", "not_useful", (92, 52, 56)),
    ("Knew it", "knew_it", (34, 74, 132)),
]
NOTED = {"useful": "Noted: useful", "not_useful": "Noted: not useful", "knew_it": "Noted: you knew it"}  # fmt: skip
CROSSES = [(30, 30), (290, 60), (150, 210), (240, 180)]  # three to learn from, one to check
FONTS = "/usr/share/fonts/truetype/dejavu/DejaVuSans{}.ttf"

Colour = tuple[int, int, int]


class Gone(Exception):
    """The Uno did not answer: unplugged, or busy with another sketch."""


# ---- the Uno -------------------------------------------------------------------------------------


def find_uno(by_id: Path = Path("/dev/serial/by-id")) -> str:
    """The one Arduino Uno on this Pi. Two are not told apart, so then neither is used."""
    ports = [p for p in sorted(by_id.glob("*")) if UNO.match(p.name)] if by_id.is_dir() else []
    if len(ports) != 1:
        raise Gone(f"{len(ports)} Arduino Unos on USB, need one")
    return str(ports[0])


def rgb565(c: Colour) -> int:
    return (c[0] >> 3) << 11 | (c[1] >> 2) << 5 | c[2] >> 3


def _words(*numbers: int) -> bytes:
    return b"".join(n.to_bytes(2, "big") for n in numbers)


class Panel:
    """The Uno, over an open serial port (pyserial, or anything with read, write and timeout)."""

    def __init__(self, port: Any) -> None:
        self._port = port
        self._buffer = b""
        self.presses: list[tuple[int, int]] = []

    def close(self) -> None:
        self._port.close()

    def _line(self, seconds: float) -> str | None:
        """The next line that is not a press. Presses are kept on the side."""
        until = time.monotonic() + seconds
        while True:
            while b"\n" in self._buffer:
                raw, self._buffer = self._buffer.split(b"\n", 1)
                line = raw.decode("ascii", "replace").strip()
                m = re.fullmatch(r"T (\d{1,4}) (\d{1,4})", line)
                if m is None:
                    return line
                self.presses.append((int(m[1]), int(m[2])))
            left = until - time.monotonic()
            if left <= 0:
                return None
            self._port.timeout = min(left, 0.1)
            self._buffer += self._port.read(64)

    def hello(self, tries: int = 8) -> str:
        """The version of the avatar's program on it, or nothing. Opening the port restarts the
        Uno, and it takes about two seconds to come up."""
        for _ in range(tries):
            self._port.write(b"H")
            line = self._line(0.7)
            while line is not None:
                m = re.fullmatch(r"avatar-touch (\S+) (\S+)", line)
                if m is not None:
                    if m[2] != "9341":
                        print(f"touch: unexpected display controller {m[2]}", file=sys.stderr)
                    return m[1]
                line = self._line(0.2)
        return ""

    def _send(self, message: bytes) -> None:
        for _ in range(3):
            self._port.write(message)
            answer = self._line(6)
            if answer == "K":
                return
            if answer is None:
                break
        raise Gone("the screen stopped answering")

    def fill(self, x: int, y: int, w: int, h: int, colour: Colour) -> None:
        self._send(b"F" + _words(x, y, w, h, rgb565(colour)))

    def light(self, on: bool) -> None:
        """The backlight, on a shield whose BACKLIGHT pad is moved to D7. On others: nothing."""
        self._send(b"L" + bytes([on]))

    def picture(self, x: int, y: int, mask: Any, ink: Colour, ground: Colour) -> None:
        """A greyscale PIL image drawn in `ink` on `ground`, in four shades."""
        w, h = mask.size
        shades = [
            (*(g + (i - g) * step // 3 for i, g in zip(ink, ground, strict=True)),)
            for step in range(4)
        ]
        levels = [(v + 42) // 85 for v in mask.tobytes()]
        levels += [0] * (-len(levels) % 4)
        packed = bytes(
            a << 6 | b << 4 | c << 2 | d
            for a, b, c, d in zip(*(levels[i::4] for i in range(4)), strict=True)
        )
        colours = [rgb565((s[0], s[1], s[2])) for s in shades]
        self._send(b"B" + _words(x, y, w, h, *colours) + packed)

    def press(self, seconds: float) -> tuple[int, int] | None:
        """The next press, raw, or None when there is none in time."""
        until = time.monotonic() + seconds
        while not self.presses:
            left = until - time.monotonic()
            if left <= 0:
                return None
            self._line(min(left, 0.05))  # it reads on past a press, so in short turns
        return self.presses.pop(0)


def flash(port: str) -> None:
    subprocess.run(
        ["avrdude", "-q", "-p", "atmega328p", "-c", "arduino", "-P", port, "-b", "115200", "-D",
         "-U", f"flash:w:{HOME / 'touch.hex'}:i"],
        check=True, timeout=120, capture_output=True,
    )  # fmt: skip


def open_panel() -> Panel:
    """The Uno, running the avatar's program: flashed first if it has another one."""
    import serial  # type: ignore[import-untyped]

    port = find_uno()
    panel = Panel(serial.Serial(port, 115200, timeout=0.1, write_timeout=10))
    for tried in range(FLASH_TRIES + 1):
        if panel.hello() == FIRMWARE:
            return panel
        if tried == FLASH_TRIES:
            break
        panel.close()
        print("touch: putting the avatar's program on the Uno", file=sys.stderr)
        flash(port)
        panel = Panel(serial.Serial(port, 115200, timeout=0.1, write_timeout=10))
    raise RuntimeError("the Uno does not run the avatar's program after flashing it")


# ---- its power -----------------------------------------------------------------------------------

# The Pis whose four USB sockets share one power switch that Linux can reach: ports 2 to 5 of the
# hub on the board. Port 1 is the Ethernet chip and is left alone.
# https://github.com/mvp/uhubctl#raspberry-pi-b2b3b
SWITCHED = re.compile(r"Raspberry Pi (3 Model B|2 Model B|Model B Plus) Rev")
ARDUINO = ("2341", "2a03")


class UsbPower:
    """The power of the Pi's USB sockets. They go on and off together, so it is only cut while
    the Uno is all that is plugged in. install.sh lets this program write the switches."""

    def __init__(self, root: Path = Path("/")) -> None:
        self._usb = root / "sys/bus/usb/devices"
        self._ports = [self._usb / f"1-1:1.0/1-1-port{n}/disable" for n in range(2, 6)]
        try:
            model = (root / "proc/device-tree/model").read_text()
        except OSError:
            model = ""
        self.usable = SWITCHED.match(model) is not None and all(
            os.access(p, os.W_OK) for p in self._ports
        )

    def _only_the_uno(self) -> bool:
        makers = [
            (self._usb / f"1-1.{n}/idVendor").read_text().strip()
            for n in range(2, 6)
            if (self._usb / f"1-1.{n}").exists()
        ]
        return len(makers) == 1 and makers[0] in ARDUINO

    def can_cut(self) -> bool:
        try:
            return self.usable and self._only_the_uno()
        except OSError:  # something was unplugged just now
            return False

    def off(self) -> None:
        try:
            for port in reversed(self._ports):  # the Uno signs off before port 2 cuts the power
                port.write_text("1")
        except OSError:
            self.on()
            self.usable = False  # from now on the screen goes black instead
            raise

    def on(self) -> None:
        for port in self._ports if self.usable else []:
            try:
                port.write_text("0")
            except OSError as exc:  # the others still get theirs
                print(f"touch: {port} stays as it is, {exc}", file=sys.stderr)


def off_while_away(power: UsbPower, chair: Any) -> None:
    """The Uno and its screen without power until someone sits down, or the sensor stops
    knowing. The power comes back whatever happens here."""
    try:
        power.off()
        while not chair.lit():
            time.sleep(0.5)
    finally:
        power.on()
    until = time.monotonic() + BOOT_SECONDS
    while time.monotonic() < until:
        try:
            find_uno()
            return
        except Gone:
            time.sleep(0.2)


# ---- where a press is ----------------------------------------------------------------------------

Fit = list[list[float]]  # x = a*rx + b*ry + c, and the same for y


def fit(raw: list[tuple[int, int]], spots: list[tuple[int, int]]) -> Fit | None:
    """The straight-line map that takes three raw readings to three spots of the picture. It
    covers any turn, mirror or scale of the glass. None when the readings are too close."""
    (x1, y1), (x2, y2), (x3, y3) = raw
    d = x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2)
    if abs(d) < 20000:
        return None
    out = []
    for axis in (0, 1):
        s1, s2, s3 = (s[axis] for s in spots)
        out.append(
            [
                (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d,
                (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d,
                (
                    s1 * (x2 * y3 - x3 * y2)
                    + s2 * (x3 * y1 - x1 * y3)
                    + s3 * (x1 * y2 - x2 * y1)
                )
                / d,
            ]
        )  # fmt: skip
    return out


def spot(f: Fit, raw: tuple[int, int]) -> tuple[int, int]:
    x, y = (round(a * raw[0] + b * raw[1] + c) for a, b, c in f)
    return min(max(x, 0), WIDTH - 1), min(max(y, 0), HEIGHT - 1)


# ---- drawing -------------------------------------------------------------------------------------


def font(size: int, bold: bool = False) -> Any:
    from PIL import ImageFont

    try:
        return ImageFont.truetype(FONTS.format("-Bold" if bold else ""), size)
    except OSError:
        return ImageFont.load_default(size)


def wrap(text: str, width: int, rows: int, measure: Callable[[str], float]) -> list[str]:
    """At most `rows` lines; a text that does not fit ends in an ellipsis."""
    lines, line = [], ""
    for word in text.split():
        joined = f"{line} {word}".strip()
        if measure(joined) <= width:
            line = joined
            continue
        if line:
            lines.append(line)
        while measure(word) > width:  # wider than the screen by itself: cut it
            n = next((n for n in range(len(word) - 1, 1, -1) if measure(word[:n]) <= width), 1)
            lines.append(word[:n])
            word = word[n:]
        line = word
    if line:
        lines.append(line)
    if len(lines) > rows:
        last = lines[rows - 1]
        while last and measure(last + "…") > width:
            last = last[:-1]
        lines = [*lines[: rows - 1], last.rstrip() + "…"]
    return lines


def write(
    panel: Panel, x: int, y: int, text: str, face: Any, ink: Colour, ground: Colour, *,
    centre: int = 0,
) -> None:  # fmt: skip
    """One line of text with its top left at (x, y), or centred in `centre` pixels from x."""
    from PIL import Image, ImageDraw

    left, top, right, bottom = (int(v) for v in face.getbbox(text))
    w, h = min(right - left, WIDTH - x), min(bottom - top, HEIGHT - y - top)
    if w <= 0 or h <= 0:
        return
    if centre:
        x += max(0, (centre - w) // 2)
    mask = Image.new("L", (w, h))
    ImageDraw.Draw(mask).text((-left, -top), text, fill=255, font=face)
    panel.picture(x, y + top, mask, ink, ground)


def show_buttons(panel: Panel, chosen: str = "") -> None:
    face = font(15, bold=True)
    w = WIDTH // len(BUTTONS)
    for i, (label, kind, colour) in enumerate(BUTTONS):
        ground = INK if kind == chosen else colour
        panel.fill(i * w + 3, BUTTONS_TOP, w - 6, HEIGHT - BUTTONS_TOP - 4, ground)
        write(
            panel, i * w + 3, BUTTONS_TOP + 13, label, face, colour if ground == INK else INK,
            ground, centre=w - 6,
        )  # fmt: skip


def show_bar(panel: Panel, left: str, right: str = "") -> None:
    face = font(13)
    panel.fill(0, 0, WIDTH, BAR, BAR_COLOUR)
    write(panel, 8, 5, left, face, SOFT, BAR_COLOUR)
    if right:
        write(panel, WIDTH - 8 - int(face.getlength(right)), 5, right, face, SOFT, BAR_COLOUR)


def show_card(panel: Panel, card: dict[str, str], place: str) -> None:
    show_bar(panel, card.get("label", ""), place)
    panel.fill(0, BAR, WIDTH, HEIGHT - BAR, GROUND)
    y = BAR + 8
    title, hook = font(17, bold=True), font(14)
    for line in wrap(card.get("title", ""), WIDTH - 16, 4, title.getlength):
        write(panel, 8, y, line, title, INK, GROUND)
        y += 21
    y += 5
    room = (BUTTONS_TOP - 4 - y) // 18
    if room > 0:
        for line in wrap(card.get("hook", ""), WIDTH - 16, room, hook.getlength):
            write(panel, 8, y, line, hook, SOFT, GROUND)
            y += 18
    show_buttons(panel)


def show_message(panel: Panel, bar: str, *lines: str) -> None:
    show_bar(panel, bar)
    panel.fill(0, BAR, WIDTH, HEIGHT - BAR, GROUND)
    y = 96 - 11 * (len(lines) - 1)
    for line in lines:
        write(panel, 0, y, line, font(16), INK, GROUND, centre=WIDTH)
        y += 26


def button_at(x: int, y: int) -> str:
    if y < BUTTONS_TOP - 6:  # a finger is wider than a pixel
        return ""
    return BUTTONS[min(x * len(BUTTONS) // WIDTH, len(BUTTONS) - 1)][1]


def calibrate(panel: Panel) -> Fit:
    """Three taps to learn the glass and a fourth to check. Asks again until they agree."""
    first = True
    while True:
        panel.fill(0, 0, WIDTH, HEIGHT, GROUND)
        for i, line in enumerate(
            ("Tap the middle of each cross.", "Four taps, only this once.")
            if first
            else ("That did not line up.", "Once more, please.")
        ):
            write(panel, 0, 96 + 24 * i, line, font(15), INK, GROUND, centre=WIDTH)
        panel.presses.clear()
        raw = []
        for x, y in CROSSES:
            panel.fill(x - 12, y - 1, 25, 3, INK)
            panel.fill(x - 1, y - 12, 3, 25, INK)
            while (press := panel.press(3600)) is None:
                pass
            raw.append(press)
            panel.fill(x - 12, y - 12, 25, 25, GROUND)
        got = fit(raw[:3], CROSSES[:3])
        if got is not None:
            x, y = spot(got, raw[3])
            if abs(x - CROSSES[3][0]) <= 25 and abs(y - CROSSES[3][1]) <= 25:
                return got
        first = False


# ---- the avatar's service ------------------------------------------------------------------------


def _request(url: str, body: dict[str, str] | None = None) -> bytes:
    req = urllib.request.Request(
        url,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "avatar-pi-agent"},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:  # noqa: S310 - https from config
        data: bytes = resp.read()
    return data


def fetch(url: str) -> list[dict[str, str]]:
    got = json.loads(_request(url))["cards"]
    return [{str(k): str(v) for k, v in c.items()} for c in got if c.get("ticket")]


def rate(url: str, ticket: str, kind: str) -> bool:
    """True when the find is dealt with: rated, or no longer there to rate."""
    try:
        _request(url, {"ticket": ticket, "kind": kind})
    except urllib.error.HTTPError as exc:
        if exc.code != 409:
            print(f"touch: rating refused, {exc.code}", file=sys.stderr)
        return exc.code == 409
    except OSError as exc:
        print(f"touch: rating not sent, {type(exc).__name__}", file=sys.stderr)
        return False
    return True


class Finds:
    """The finds to show, refreshed in the background so that a slow network never delays a
    tap. A find rated here stays away, even when a list fetched just before still has it."""

    def __init__(self, url: str) -> None:
        self._url = url
        self._lock = threading.Lock()
        self._cards: list[dict[str, str]] = []
        self._rated: set[str] = set()
        self._online: bool | None = None

    def refresh(self) -> None:
        try:
            cards = fetch(self._url)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            print(f"touch: finds not fetched, {type(exc).__name__}", file=sys.stderr)
            with self._lock:
                self._online = False
            return
        with self._lock:
            self._cards, self._online = cards, True

    def keep_fresh(self, stop: threading.Event) -> None:
        while not stop.is_set():
            self.refresh()
            stop.wait(FETCH_SECONDS)

    def rated(self, ticket: str) -> None:
        with self._lock:
            self._rated.add(ticket)

    def now(self) -> tuple[list[dict[str, str]], bool | None]:
        with self._lock:
            return [c for c in self._cards if c["ticket"] not in self._rated], self._online


# ---- the loop ------------------------------------------------------------------------------------


def session(
    panel: Panel,
    url: str,
    stop: threading.Event | None = None,
    chair: Any = None,
    power: UsbPower | None = None,
) -> bool:
    """Shows finds and takes taps until the Uno goes away (Gone) or `stop` is set. `chair` is
    pi_agent's Chair: while it is not lit(), nobody sits there. Then this ends with True when
    `power` can switch the screen off, and otherwise keeps it black."""
    stop = stop or threading.Event()
    saved = HOME / "touch.json"
    try:
        glass: Fit = json.loads(saved.read_text())
        spot(glass, (0, 0))
    except (OSError, ValueError, TypeError):
        glass = calibrate(panel)
        saved.write_text(json.dumps(glass))
    finds, ended = Finds(url), threading.Event()
    threading.Thread(target=finds.keep_fresh, args=(ended,), daemon=True).start()
    ticket = ""
    drawn: tuple[str, ...] = ()
    awake = 0.0  # until when a tap keeps it lit with nobody in the chair
    try:
        while not stop.is_set():
            away = chair is not None and not chair.lit()
            if away and time.monotonic() >= awake:
                if power is not None and power.can_cut():
                    return True
                if drawn != ("dark",):
                    panel.light(False)
                    panel.fill(0, 0, WIDTH, HEIGHT, (0, 0, 0))
                    drawn = ("dark",)
                    panel.presses.clear()
                if panel.press(0.5) is not None:  # only wakes: he could not see any button
                    awake = time.monotonic() + WAKE_SECONDS
                continue
            cards, online = finds.now()
            tickets = [c["ticket"] for c in cards]
            at = tickets.index(ticket) if ticket in tickets else 0
            if cards:
                card, ticket = cards[at], tickets[at]
                want = ("card", *card.values(), f"{at + 1} of {len(cards)}")
            else:
                want = ("empty", str(online))
            if want != drawn:
                if cards:
                    show_card(panel, card, want[-1])
                elif online:
                    show_message(panel, "Avatar", "You're all caught up.")
                elif online is False:
                    show_message(panel, "Avatar", "I can't reach the network.", "Trying again.")
                else:
                    show_message(panel, "Avatar", "Fetching my finds...")
                if drawn == ("dark",):  # drawn first, so the old picture never flashes up
                    panel.light(True)
                drawn = want
                panel.presses.clear()  # a tap made while drawing was aimed at the old picture
            press = panel.press(0.5)
            if press is None:
                continue
            if away:
                awake = time.monotonic() + WAKE_SECONDS
            kind = button_at(*spot(glass, press))
            if not cards:
                continue
            if not kind:
                ticket = tickets[(at + 1) % len(tickets)]
                continue
            show_buttons(panel, chosen=kind)
            if rate(url, ticket, kind):
                finds.rated(ticket)
                show_bar(panel, NOTED[kind])
                ticket = tickets[(at + 1) % len(tickets)]
            else:
                show_bar(panel, "Not saved. Tap again in a moment.")
                time.sleep(NOTICE_SECONDS)
            time.sleep(NOTICE_SECONDS)
            drawn = ()
        return False
    finally:
        ended.set()


def run(cfg: dict[str, Any], chair: Any = None) -> None:
    """Never returns: a loose cable or a crash here must not stop the sensors."""
    failures = 0
    power = UsbPower()
    while True:
        try:
            power.on()  # it may have been left off by a run that was cut short
            panel = open_panel()
            failures = 0
            try:
                away = session(panel, str(cfg["url"]), chair=chair, power=power)
            finally:
                panel.close()
            if away:
                off_while_away(power, chair)
                continue
        except Exception as exc:  # noqa: BLE001
            print(f"touch: {type(exc).__name__}: {exc}", file=sys.stderr)
            # An Uno that will not take the program is tried hourly: flash memory wears.
            failures += not isinstance(exc, Gone)
        time.sleep(3600 if failures >= 2 else 20)
