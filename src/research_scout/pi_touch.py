"""The touch screen's half on the Raspberry Pi (docs/touch.md). pi_agent.py runs it beside the
sensors when the device's config has a `touch`. The job publishes it, with touch.hex, next to
the agent.

The screen is a Seeed 2.8 inch touch shield on an Arduino Uno, plugged into the Pi by USB. The
Uno only draws what it is sent and reports presses (arduino/touch.c). This file:

- puts touch.hex on the Uno when it does not answer as the avatar's screen (avrdude);
- asks for four taps on crosses, once, to learn how the glass lines up with the picture;
- shows what the avatar sends: a home page of colored tiles, each with a list behind it, and the
  finds one at a time. A tap on a button there rates the find; a tap on its text turns to the next
  one. The most any other tap does is have a link from the list sent to the owner;
- while nobody sits in the chair, when the device also has a chair sensor, cuts the power of the
  Pi's USB ports, so the Uno, the screen and its light are off (UsbPower). Where it can't do that,
  the screen goes black instead, and a tap on it wakes it, in case the sensor missed him.

Needs python3-serial, python3-pil, avrdude and a font, which install.sh adds.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import socket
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
CHECK_SECONDS = 60  # an Uno not heard from for this long is asked whether it is there
POWER_OFF_SECONDS = 5  # long enough for the Uno to start from nothing
RETRY_SECONDS = 20
POWER_AGAIN_SECONDS = 600  # an Uno that stays silent gets its power switched this rarely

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
HOME_BAR = "< Home  "
HOME_SECONDS = 180  # nobody touched it for this long: back to the home page
COLOURS = {
    "green": (22, 110, 62), "violet": (92, 62, 150), "teal": (14, 104, 116),
    "amber": (146, 90, 14), "blue": (34, 78, 146), "slate": (62, 72, 94), "grey": (40, 46, 60),
    "red": (164, 38, 44), "sky": (12, 108, 172), "plum": (128, 48, 112),
}  # fmt: skip
MARKS = {"good": (48, 178, 100), "warn": (222, 158, 40), "bad": (214, 82, 82), "quiet": (84, 96, 122)}  # fmt: skip
TILE_W = 101
TILES = 9  # three by three; up to six are drawn larger, two rows of three
CHART_TOP, CHART_BASE = 140, 184  # of the bars on a page
ROWS, ROW_H, FOOT_TOP = 3, 58, 204
CROSSES = [(30, 30), (290, 60), (150, 210), (240, 180)]  # three to learn from, one to check
FONTS = "/usr/share/fonts/truetype/dejavu/DejaVuSans{}.ttf"

Colour = tuple[int, int, int]


class Gone(Exception):
    """The Uno did not answer: unplugged, or busy with another sketch."""


class Silent(Gone):
    """It is on USB, but nothing comes back from it."""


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
        self._heard = time.monotonic()

    def close(self) -> None:
        self._port.close()

    def _line(self, seconds: float) -> str | None:
        """The next line that is not a press. Presses are kept on the side."""
        until = time.monotonic() + seconds
        while True:
            while b"\n" in self._buffer:
                raw, self._buffer = self._buffer.split(b"\n", 1)
                self._heard = time.monotonic()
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

    def check(self) -> None:
        """No press and a dead link look the same from here, so an Uno that has been quiet for a
        while is asked to say something. Silent when it does not."""
        if time.monotonic() - self._heard < CHECK_SECONDS:
            return
        for _ in range(3):
            self._port.write(b"H")
            line = self._line(0.7)
            while line is not None:
                if line.startswith("avatar-touch "):
                    return
                line = self._line(0.2)
        raise Silent("the screen went silent")

    def _send(self, message: bytes) -> None:
        for _ in range(3):
            self._port.write(message)
            answer = self._line(6)
            if answer == "K":
                return
            if answer is None:
                break
        raise Silent("the screen stopped answering")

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


def open_panel(met: bool = False) -> Panel:
    """The Uno, running the avatar's program: flashed first if it has another one. One that was
    `met` has the program, so when it says nothing the link is at fault: Silent, no flashing."""
    import serial  # type: ignore[import-untyped]

    port = find_uno()
    panel = Panel(serial.Serial(port, 115200, timeout=0.1, write_timeout=10))
    for tried in range(FLASH_TRIES + 1):
        version = panel.hello()
        if version == FIRMWARE:
            return panel
        if met and not version:
            panel.close()
            raise Silent("the screen does not answer")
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


def switch_off_and_on(power: UsbPower) -> bool:
    """What pulling the Uno's cable does, for a USB link that is stuck. False when it can't."""
    if not power.can_cut():
        return False
    try:
        power.off()
        time.sleep(POWER_OFF_SECONDS)
    except OSError as exc:
        print(f"touch: its power can't be switched, {exc}", file=sys.stderr)
        return False
    finally:
        power.on()
    return True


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
    show_bar(panel, HOME_BAR + card.get("label", ""), place)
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


def tile_spot(n: int, many: int) -> tuple[int, int, int]:
    """Left, top and height of tile `n` when there are `many`."""
    line, col = divmod(n, 3)
    top, step, height = (32, 105, 101) if many <= 6 else (30, 70, 67)
    return 4 + 105 * col, top + step * line, height


def show_tile(panel: Panel, n: int, tile: dict[str, Any], many: int) -> None:
    x, y, height = tile_spot(n, many)
    low = height < 100
    ground = COLOURS.get(str(tile.get("colour")), COLOURS["grey"])
    panel.fill(x, y, TILE_W, height, ground)
    room = TILE_W - 12
    small, label = font(11), str(tile["name"])
    name = next((f for f in (font(12, True), font(11, True)) if f.getlength(label) <= room), small)
    write(panel, x + 6, y + (3 if low else 6), wrap(label, room, 1, name.getlength)[0], name,
          INK, ground)  # fmt: skip
    big = str(tile.get("big", ""))
    sizes = (22, 18, 15) if low else (30, 26, 22, 18, 15)
    size = next((s for s in sizes if font(s, bold=True).getlength(big) <= room), 12)
    top = y + (16 if low else 26) + (sizes[0] - size) // 2
    write(panel, x + 6, top, big, font(size, bold=True), INK, ground)
    small, top, step = (font(10), y + 41, 12) if low else (small, y + 68, 14)
    for i, line in enumerate(wrap(str(tile.get("line", "")), room, 2, small.getlength)):
        write(panel, x + 6, top + step * i, line, small, INK, ground)


def tile_at(x: int, y: int, many: int) -> int:
    lines = 2 if many <= 6 else 3
    below = sum(y >= tile_spot(3 * line, many)[1] - 2 for line in range(1, lines))
    return min(x * 3 // WIDTH, 2) + 3 * below


def show_row(panel: Panel, n: int, row: dict[str, Any]) -> None:
    y = BAR + 2 + n * ROW_H
    panel.fill(0, y, WIDTH, ROW_H, GROUND)
    panel.fill(6, y + 4, 4, ROW_H - 8, MARKS.get(str(row.get("mark")), MARKS["quiet"]))
    title, sub = font(14, bold=True), font(12)
    room = WIDTH - 24
    lines = wrap(str(row.get("title", "")), room, 2, title.getlength)
    for line in lines:
        write(panel, 18, y + 3, line, title, INK, GROUND)
        y += 17
    for line in wrap(str(row.get("sub", "")), room, 1, sub.getlength):
        write(panel, 18, y + 4, line, sub, SOFT, GROUND)


def show_page(panel: Panel, page: dict[str, Any], colour: Colour) -> None:
    """One row's own page: its title, up to three counts, and a bar for each day."""
    panel.fill(0, BAR, WIDTH, FOOT_TOP - BAR, GROUND)
    face, small = font(14, bold=True), font(11)
    for i, line in enumerate(wrap(str(page.get("title", "")), WIDTH - 16, 2, face.getlength)):
        write(panel, 8, BAR + 5 + 17 * i, line, face, INK, GROUND)
    for i, n in enumerate(list(page.get("numbers") or [])[:3]):
        x = 8 + 104 * i
        write(panel, x, 66, str(n.get("n", "")), font(22, bold=True), INK, GROUND)
        write(panel, x, 92, str(n.get("what", "")), small, SOFT, GROUND)
        ink = MARKS["good"] if n.get("up") else SOFT
        write(panel, x, 106, str(n.get("was", "")), small, ink, GROUND)
    chart = page.get("chart") or {}
    bars = list(chart.get("bars") or [])[-14:]
    if len(bars) < 2:
        if bars:
            write(panel, 8, 150, "The chart starts tomorrow, a bar a day.", font(12), SOFT, GROUND)
        return
    write(panel, 8, 124, str(chart.get("name", "")), small, SOFT, GROUND)
    top = max(max(b or 0 for b in bars), 1)
    step = (WIDTH - 16) // 14
    for i, b in enumerate(bars):
        if b is None:  # not counted that day: a gap, which is not a zero
            continue
        h = max(1, round((CHART_BASE - CHART_TOP) * b / top))
        ink = INK if i == len(bars) - 1 else colour
        panel.fill(8 + step * i, CHART_BASE - h, step - 3, h, ink)
    write(panel, 8, CHART_BASE + 3, str(chart.get("from", "")), small, SOFT, GROUND)
    end = 8 + step * len(bars)
    if end > 100:  # clear of the first day
        write(
            panel, end - 3 - int(small.getlength("now")), CHART_BASE + 3, "now", small, INK, GROUND
        )


def show_foot(panel: Panel, left: str, right: str = "") -> None:
    face, half = font(15, bold=True), WIDTH // 2
    panel.fill(0, FOOT_TOP, WIDTH, HEIGHT - FOOT_TOP, GROUND)
    for x, label in ((0, left), (half, right)) if right else ((0, left),):
        w = half if right else WIDTH
        panel.fill(x + 3, FOOT_TOP, w - 6, HEIGHT - FOOT_TOP - 4, BAR_COLOUR)
        write(panel, x + 3, FOOT_TOP + 7, label, face, INK, BAR_COLOUR, centre=w - 6)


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
        try:
            data: bytes = resp.read()
        except http.client.HTTPException as exc:  # not an OSError, as every caller expects
            raise OSError(f"the reply was cut off ({type(exc).__name__})") from exc
    if body is not None:  # a redirected POST ends at a page that answers 200
        try:
            ok = json.loads(data)["ok"] is True
        except (ValueError, KeyError, TypeError):
            ok = False
        if not ok:
            raise OSError("not taken: the answer is not the avatar's")
    return data


def fetch(url: str) -> dict[str, Any]:
    """The finds to rate and the other pages (board.py)."""
    got = json.loads(_request(url + "?v=2"))
    cards = [{str(k): str(v) for k, v in c.items()} for c in got["cards"] if c.get("ticket")]
    return {"cards": cards, "board": list(got.get("board") or [])}


def send_link(url: str, ref: str) -> bool:
    """Asks the avatar to text the owner the link to something on the list."""
    try:
        _request(url, {"open": ref})
    except OSError as exc:  # urllib's HTTPError is one too
        print(f"touch: link not sent, {type(exc).__name__}", file=sys.stderr)
        return False
    return True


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


def internet_answers() -> bool:
    """Whether anything outside the house does, by address, as the network watcher asks it."""
    for ip in ("1.1.1.1", "8.8.8.8"):
        try:
            with socket.create_connection((ip, 443), timeout=4):
                return True
        except OSError:
            continue
    return False


class Feed:
    """What there is to show, refreshed in the background so that a slow network never delays a
    tap. A find rated here stays away, even when a list fetched just before still has it."""

    def __init__(self, url: str) -> None:
        self._url = url
        self._lock = threading.Lock()
        self._cards: list[dict[str, str]] = []
        self._board: list[dict[str, Any]] = []
        self._rated: set[str] = set()
        self._online: bool | None = None
        self._since: float | None = None  # when the internet, and not just the avatar, went away

    def refresh(self) -> None:
        try:
            got = fetch(self._url)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            print(f"touch: nothing fetched, {type(exc).__name__}", file=sys.stderr)
            out = not internet_answers()
            with self._lock:
                self._online = False
                if not out:
                    self._since = None
                elif self._since is None:
                    self._since = time.monotonic()
            return
        with self._lock:
            self._since = None
            self._cards, self._board, self._online = got["cards"], got["board"], True

    def keep_fresh(self, stop: threading.Event) -> None:
        while not stop.is_set():
            self.refresh()
            stop.wait(FETCH_SECONDS)

    def rated(self, ticket: str) -> None:
        with self._lock:
            self._rated.add(ticket)

    def away(self) -> str:
        """What the top bar says while nothing is fetched."""
        with self._lock:
            since = self._since
        if since is None:
            return "Avatar: no answer, trying again"
        minutes = int((time.monotonic() - since) / 60)
        return f"Internet is out, {minutes} min" if minutes else "Internet is out"

    def now(self) -> tuple[list[dict[str, str]], list[dict[str, Any]], bool | None]:
        with self._lock:
            cards = [c for c in self._cards if c["ticket"] not in self._rated]
            return cards, self._board, self._online


# ---- the pages -----------------------------------------------------------------------------------

Part = tuple[str, Any, Callable[[], None]]  # its name, what it says, how to draw it


class Pages:
    """Which page is open and what a tap on it does. Home has a tile per subject; behind each is
    a list, and behind the first the finds with their rating buttons. A row of a list may have a
    page of its own, with its counts and a chart."""

    def __init__(self, panel: Panel, url: str, feed: Feed) -> None:
        self._panel, self._url, self._feed = panel, url, feed
        self._open = ""  # the open tile's id; nothing is home
        self._ticket = ""  # the find on show
        self._first = 0  # the first row on show
        self._row = ""  # the row whose own page is open, by its `open`
        self._shown: dict[str, Any] = {}  # what each part of the picture says now
        self._page: Any = None
        self._touched = time.monotonic()

    def home(self) -> None:
        self._open, self._first, self._row = "", 0, ""

    def forget(self) -> None:
        """The picture is gone or spoiled: draw all of it next time."""
        self._page, self._shown = None, {}

    # -- what is on it --

    def _tiles(self) -> list[dict[str, Any]]:
        cards, board, _ = self._feed.now()
        finds = {
            "id": "finds", "name": "Finds", "colour": "green" if cards else "grey",
            "big": str(len(cards)), "line": "to rate" if cards else "none to rate",
        }  # fmt: skip
        return [finds, *board][:TILES]

    def _tile(self) -> dict[str, Any]:
        return next((t for t in self._tiles() if t["id"] == self._open), {})

    def _rows(self) -> tuple[list[dict[str, Any]], int]:
        """The open tile's rows on show, and how many it has in all."""
        rows = list(self._tile().get("rows") or [])
        if self._first >= len(rows):  # the list got shorter
            self._first = 0
        return rows[self._first : self._first + ROWS], len(rows)

    def _row_open(self) -> dict[str, Any] | None:
        """The row whose page is open. None when there is none, or it left the list."""
        rows = self._tile().get("rows") or []
        r = next((r for r in rows if r.get("page") and r.get("open") == self._row), None)
        if r is None:
            self._row = ""
        return r

    def _find(self) -> tuple[dict[str, str], int, int]:
        """The find on show, its place, and how many there are. Only when there are some."""
        cards, _, _ = self._feed.now()
        at = next((i for i, c in enumerate(cards) if c["ticket"] == self._ticket), 0)
        self._ticket = cards[at]["ticket"]
        return cards[at], at, len(cards)

    # -- drawing --

    def _parts(self) -> tuple[Any, list[Part]]:
        """The page's name, and its parts from top to bottom."""
        p = self._panel
        cards, _, online = self._feed.now()
        if online is None:
            return "wait", [("all", "", lambda: show_message(p, "Avatar", "One moment..."))]
        if not self._open:
            left = "Avatar" if online else self._feed.away()
            right = time.strftime("%a, %b ") + str(time.localtime().tm_mday)
            parts: list[Part] = [("bar", (left, right), lambda: show_bar(p, left, right))]
            tiles = self._tiles()
            many = len(tiles)
            for n, t in enumerate(tiles):
                want = tuple(str(t.get(k, "")) for k in ("name", "colour", "big", "line"))
                parts.append((f"tile {n}", want, lambda n=n, t=t: show_tile(p, n, t, many)))  # type: ignore[misc]
            return ("home", len(parts)), parts
        if self._open == "finds":
            if not cards:
                return "no finds", [
                    ("all", "", lambda: show_message(p, HOME_BAR, "You're all caught up."))
                ]
            card, at, many = self._find()
            place = f"{at + 1} of {many}"
            return "find", [("all", (*card.values(), place), lambda: show_card(p, card, place))]
        tile = self._tile()
        row = self._row_open()
        if row is not None:
            back = f"< {tile['name']}"
            page, colour = row["page"], COLOURS.get(str(tile.get("colour")), MARKS["quiet"])
            return ("page", self._open, self._row), [
                ("bar", back, lambda: show_bar(p, back)),
                ("page", json.dumps(page), lambda: show_page(p, page, colour)),
                ("foot", "", lambda: show_foot(p, "Back", "Send me the link")),
            ]
        rows, many = self._rows()
        if not rows:
            text = str(tile.get("empty") or "Nothing here right now.")
            wrapped = wrap(text, WIDTH - 20, 4, font(16).getlength)
            return ("empty", self._open), [
                (
                    "all",
                    text,
                    lambda: show_message(p, f"{HOME_BAR}{tile.get('name', '')}", *wrapped),
                )
            ]
        place = f"{self._first + 1}-{self._first + len(rows)} of {many}" if many > ROWS else ""
        name = f"{HOME_BAR}{tile['name']}"
        parts = [("bar", (name, place), lambda: show_bar(p, name, place))]
        for n, r in enumerate(rows):
            want = tuple(str(r.get(k, "")) for k in ("title", "sub", "mark"))
            parts.append((f"row {n}", want, lambda n=n, r=r: show_row(p, n, r)))  # type: ignore[misc]
        more = "More" if many > ROWS else ""
        parts.append(("foot", more, lambda: show_foot(p, "Home", more)))
        return ("list", self._open, self._first, len(rows)), parts

    def draw(self) -> None:
        """Draws what changed. The Uno takes over a second for a full picture, so a new number
        costs its own tile only."""
        if self._open and time.monotonic() - self._touched > HOME_SECONDS:
            self.home()
        page, parts = self._parts()
        if page != self._page:
            if any(name != "all" for name, _, _ in parts):  # the others clear it themselves
                self._panel.fill(0, BAR, WIDTH, HEIGHT - BAR, GROUND)
            self._page, self._shown = page, {}
        changed = False
        for name, want, show in parts:
            if self._shown.get(name) != want:
                show()
                self._shown[name] = want
                changed = True
        if changed and page[0] != "home":
            self._panel.presses.clear()  # a tap made while drawing was aimed at the old picture

    # -- taps --

    def tap(self, x: int, y: int) -> None:
        self._touched = time.monotonic()
        if self._page in (None, "wait"):
            return
        if not self._open:
            tiles = self._tiles()
            n = tile_at(x, y, len(tiles))
            if n < len(tiles):
                left, top, _ = tile_spot(n, len(tiles))
                self._panel.fill(left, top, TILE_W, 4, INK)  # felt at once
                self._open, self._first = str(tiles[n]["id"]), 0
            return
        if self._row:
            self._tap_page(x, y)
        elif y < BAR + 12:  # a finger is wider than the bar
            self.home()
        elif self._open == "finds":
            self._tap_find(x, y)
        else:
            self._tap_list(x, y)

    def _tap_find(self, x: int, y: int) -> None:
        cards, _, _ = self._feed.now()
        if not cards:
            self.home()
            return
        card, at, many = self._find()
        after = cards[(at + 1) % many]["ticket"]
        kind = button_at(x, y)
        if not kind:
            self._ticket = after
            return
        show_buttons(self._panel, chosen=kind)
        if rate(self._url, card["ticket"], kind):
            self._feed.rated(card["ticket"])
            show_bar(self._panel, NOTED[kind])
            self._ticket = after
        else:
            show_bar(self._panel, "Not saved. Tap again in a moment.")
            time.sleep(NOTICE_SECONDS)
        time.sleep(NOTICE_SECONDS)
        self.forget()

    def _tap_page(self, x: int, y: int) -> None:
        if y >= FOOT_TOP - 4 and x >= WIDTH // 2:
            self._link(self._row)
        elif y >= FOOT_TOP - 4 or y < BAR + 12:
            self._row = ""

    def _link(self, ref: str) -> None:
        show_bar(self._panel, "Sending you its link...")
        sent = send_link(self._url, ref)
        show_bar(
            self._panel,
            "Its link is in your Telegram." if sent else "Not sent. Try again in a moment.",
        )
        time.sleep(2 * NOTICE_SECONDS)
        self._shown.pop("bar", None)

    def _tap_list(self, x: int, y: int) -> None:
        rows, many = self._rows()
        n = (y - BAR - 2) // ROW_H
        if y >= FOOT_TOP - 4 or not rows:
            if rows and many > ROWS and x >= WIDTH // 2:
                self._first = self._first + ROWS if self._first + ROWS < many else 0
            else:
                self.home()
        elif n < len(rows) and rows[n].get("open"):
            if rows[n].get("page"):
                self._row = str(rows[n]["open"])
            else:
                self._link(str(rows[n]["open"]))


# ---- the loop ------------------------------------------------------------------------------------


def session(
    panel: Panel,
    url: str,
    stop: threading.Event | None = None,
    chair: Any = None,
    power: UsbPower | None = None,
) -> bool:
    """Shows the pages and takes taps until the Uno goes away (Gone) or `stop` is set. `chair` is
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
    feed, ended = Feed(url), threading.Event()
    threading.Thread(target=feed.keep_fresh, args=(ended,), daemon=True).start()
    pages = Pages(panel, url, feed)
    dark = False
    awake = 0.0  # until when a tap keeps it lit with nobody in the chair
    try:
        while not stop.is_set():
            panel.check()
            away = chair is not None and not chair.lit()
            if away and time.monotonic() >= awake:
                if power is not None and power.can_cut():
                    return True
                if not dark:
                    panel.light(False)
                    panel.fill(0, 0, WIDTH, HEIGHT, (0, 0, 0))
                    dark = True
                    pages.home()
                    pages.forget()
                    panel.presses.clear()
                if panel.press(0.5) is not None:  # only wakes: he could not see any button
                    awake = time.monotonic() + WAKE_SECONDS
                continue
            pages.draw()
            if dark:  # drawn first, so the old picture never flashes up
                panel.light(True)
                dark = False
            press = panel.press(0.5)
            if press is None:
                continue
            if away:
                awake = time.monotonic() + WAKE_SECONDS
            pages.tap(*spot(glass, press))
        return False
    finally:
        ended.set()


def run(cfg: dict[str, Any], chair: Any = None) -> None:
    """Never returns: a loose cable or a crash here must not stop the sensors."""
    failures = 0
    met = False  # the Uno on USB now has answered as the avatar's screen
    switched = -float(POWER_AGAIN_SECONDS)
    power = UsbPower()
    while True:
        try:
            power.on()  # it may have been left off by a run that was cut short
            panel = open_panel(met)
            failures, met = 0, True
            try:
                away = session(panel, str(cfg["url"]), chair=chair, power=power)
            finally:
                panel.close()
            if away:
                off_while_away(power, chair)
                continue
        except Exception as exc:  # noqa: BLE001
            print(f"touch: {type(exc).__name__}: {exc}", file=sys.stderr)
            stuck = met and isinstance(exc, (Silent, OSError))  # pyserial's errors are OSErrors
            if stuck and time.monotonic() - switched >= POWER_AGAIN_SECONDS:
                switched = time.monotonic()
                if switch_off_and_on(power):
                    print("touch: switched the screen's power off and on", file=sys.stderr)
            if isinstance(exc, Gone) and not isinstance(exc, Silent):
                met = False  # unplugged: what comes back may be another Uno
            # An Uno that will not take the program is tried hourly: flash memory wears.
            failures += not (stuck or isinstance(exc, Gone))
        time.sleep(3600 if failures >= 2 else RETRY_SECONDS)
