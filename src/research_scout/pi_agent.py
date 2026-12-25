#!/usr/bin/env python3
"""The avatar's agent on a Raspberry Pi (docs/hardware.md). The job publishes this file, with
the device's config.json, to the avatar's service; install.sh puts both in /opt/avatar-hw and
runs this as the unprivileged user avatar-hw under systemd.

Every `post_minutes` it reads its senses and posts one JSON object of numbers to the device's
signed report URL. Every six hours it reads the manifest: when the version changed, it fetches
the files the manifest lists, checks each SHA-256, replaces them and exits, and systemd starts
the new version. Standard library only, plus gpiozero for wired parts and bleak for Bluetooth,
both optional: a sense whose library is missing reports nothing.

Senses, by driver:
- distance: an HC-SR04 on two GPIO pins (gpiozero.DistanceSensor), in metres.
- motion: a PIR module's on/off pin (gpiozero.DigitalInputDevice): the share of the time since
  the last report, in percent, in which it saw something warm move.
- noise: a sound sensor's on/off pin: how many separate noises were louder than the sensor's
  knob is set to since the last report. No sound is recorded; the pin carries none.
- ble_count: how many distinct Bluetooth LE advertisers were heard in 10 s. Addresses are
  counted in memory and never sent or stored.
- ping: a Parallax PING))) (28015), an ultrasonic sensor with one pin for both the start pulse and
  the echo (lgpio), in metres. Under a desk that goes up and down it reads the desk's height.
- wifi_count: how many distinct Wi-Fi networks NetworkManager lists. Names are not sent.

And outputs. When its config has a `screen`: a 128x64 OLED showing the avatar's text
(luma.oled), fetched every 30 s and turned a page at a time. With a distance sensor beside it, the
sensor is read every few seconds, and once the avatar has learned from which distance the chair is
taken, the screens light when someone sits down and go dark when they leave. With a `touch` it also runs the touch
screen's program, pi_touch.py, which the same bundle carries as touch.py.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

HOME = Path(__file__).resolve().parent
UPDATE_SECONDS = 6 * 3600
USER_AGENT = "avatar-pi-agent"
SCREEN_SECONDS = 30  # between two fetches of the text to show
PAGE_SECONDS = 6
CHAIR_SECONDS = 2.0  # between two looks at the chair; each look takes about one second
LEFT_SECONDS = 60  # this long without anyone near: they left, and the screen goes dark
SAME_SIT_SECONDS = 300  # back within this: the same sitting goes on
BLIND_SECONDS = 300  # no distance for this long: the sensor is off, so the screen stays lit
PIR_WARMUP_SECONDS = 60  # a PIR switches at random for about a minute after power-up
SOUND_M_PER_S = 344.0  # at about 21 °C
PING_MAX_M = 3.3  # the PING)))'s range is about 3 m
PING_TRIES = 5
PING_SECONDS = 0.04  # its longest echo is 18.5 ms, then 200 µs of rest
NOISE_GAP_SECONDS = 2.0  # pulses closer together than this are one noise


def load_config() -> dict[str, Any]:
    out: dict[str, Any] = json.loads((HOME / "config.json").read_text(encoding="utf-8"))
    return out


def model() -> str:
    try:
        return Path("/proc/device-tree/model").read_text(encoding="utf-8").strip("\x00\n")[:80]
    except OSError:
        return ""


class Ping:
    """A Parallax PING))) (28015) on one pin. The Pi starts it with a short high pulse and lets go
    of the pin; 750 µs later the sensor raises the same pin for as long as the sound was under way.

    lgpio and not gpiozero, because the pin has to become an input within those 750 µs. The kernel
    stamps the edges, so Python being late does not change the distance; being so late that the
    rising edge is missed gives no pair of edges, and that try is dropped."""

    def __init__(self, pin: int, gpio: Any = None) -> None:
        if gpio is None:
            import lgpio as gpio  # type: ignore[import-not-found, no-redef]
        self.gpio, self.pin = gpio, pin
        self._edges: list[tuple[int, int]] = []  # level, nanoseconds
        # On a Pi 5 with an older kernel the header is chip 4, as gpiozero has it.
        chip = 4 if model().startswith("Raspberry Pi 5") and Path("/dev/gpiochip4").exists() else 0
        self._chip = gpio.gpiochip_open(chip)
        self._watch = gpio.callback(self._chip, pin, gpio.BOTH_EDGES, self._edge)

    def _edge(self, _chip: int, _pin: int, level: int, ns: int) -> None:
        self._edges.append((level, ns))

    def once(self) -> float | None:
        """One measurement in metres, or None when nothing usable came back."""
        g = self.gpio
        g.gpio_claim_output(self._chip, self.pin, 0)
        try:
            self._edges.clear()
            g.gpio_write(self._chip, self.pin, 1)
        finally:
            g.gpio_write(self._chip, self.pin, 0)
            g.gpio_claim_alert(self._chip, self.pin, g.BOTH_EDGES, g.SET_PULL_DOWN)
        time.sleep(PING_SECONDS)
        edges = list(self._edges)
        if [level for level, _ns in edges] != [1, 0]:
            return None
        metres = (edges[1][1] - edges[0][1]) / 1e9 * SOUND_M_PER_S / 2
        return metres if 0.02 <= metres <= PING_MAX_M else None

    def metres(self) -> float | None:
        """The middle one of a few tries; None unless at least three worked."""
        got = sorted(m for m in (self.once() for _ in range(PING_TRIES)) if m is not None)
        return round(got[len(got) // 2], 3) if len(got) >= 3 else None


PINGS: dict[int, Ping] = {}  # pin -> its sensor, for as long as the agent runs


def read_ping(pin: int) -> float | None:
    if pin not in PINGS:
        try:
            PINGS[pin] = Ping(pin)
        except ImportError:
            return None
    return PINGS[pin].metres()


def read_distance(pins: dict[str, int]) -> float | None:
    try:
        from gpiozero import (  # type: ignore[import-not-found]
            DistanceSensor,
            SmoothedInputDevice,
        )
    except ImportError:
        return None
    # partial: without it, a sensor that never echoes (not wired yet, or a loose wire) is waited
    # for without end, and the agent stops reporting and updating.
    sensor = DistanceSensor(
        echo=pins["echo"], trigger=pins["trigger"], max_distance=4, partial=True
    )
    try:
        time.sleep(1.0)
        # Exactly 0 means no echo at all: the HC-SR04 reads 2 cm at the least.
        return round(float(sensor.distance), 3) or None
    finally:
        # The base class stops the measuring thread. sensor.close() alone takes the trigger pin
        # away first, and a measurement under way then ends in an error in the log.
        SmoothedInputDevice.close(sensor)
        sensor.close()


class Chair:
    """Whether someone is in front of the distance sensor, looked at every few seconds.

    The avatar supplies the distance (`cut`) under which the chair is taken (seat.py). Until it
    has one, or when the sensor gives nothing, the screen is simply lit: never dark by mistake."""

    def __init__(
        self,
        pins: dict[str, int],
        clock: Callable[[], float] = time.monotonic,
        floor: tuple[int, float] | None = None,
    ):
        self.pins, self.clock = pins, clock
        self.floor = floor  # the PING)))'s pin, and the metres to the floor over which he stands
        self._height: tuple[float, float] | None = None  # when, metres
        self._up = False  # the desk is up, so whoever is near is standing
        self._down_again = float("-inf")  # after an error, not before this
        self._other = 0  # looks in a row that say otherwise
        self.cut: float | None = None
        self.changed = threading.Event()
        self._lock = threading.Lock()
        self._last: tuple[float, float] | None = None  # when, metres
        self._near = 0  # looks in a row with someone near
        self._seen = 0.0  # when someone was last there
        self._sitting = False
        self._sit = ""
        self._since = 0.0  # when this sitting began

    def feed(self, metres: float | None) -> None:
        now = self.clock()
        with self._lock:
            if metres is None:
                return
            self._last = (now, metres)
            self._near = self._near + 1 if self.cut is not None and metres < self.cut else 0
            if self._sitting and self._near:  # many echoes miss him, so one look will do now
                self._seen = now
                return
            if self._near < 2:  # one look alone may be somebody walking past
                if self._sitting and now - self._seen > LEFT_SECONDS:
                    self._sitting = False
                    self.changed.set()
                return
            if not self._sitting:
                if not self._sit or now - self._seen > SAME_SIT_SECONDS:
                    self._sit = uuid.uuid4().hex[:12]
                    self._since = now
                self._sitting = True
                self.changed.set()
            self._seen = now

    def feed_height(self, metres: float | None) -> None:
        """The distance to the floor. The desk moved once three looks in a row say so."""
        if metres is None or self.floor is None:
            return
        now = self.clock()
        with self._lock:
            self._height = (now, metres)
            self._other = self._other + 1 if (metres > self.floor[1]) != self._up else 0
            if self._other >= 3:
                self._up, self._other = not self._up, 0
                self._since = now  # sitting and standing are timed apart
                self.changed.set()

    def standing(self) -> bool:
        with self._lock:
            return self._up

    def height(self) -> float | None:
        with self._lock:
            fresh = self._height is not None and self.clock() - self._height[0] <= 30
            return self._height[1] if self._height is not None and fresh else None

    def learn(self, cut: float | None) -> None:
        with self._lock:
            if self.cut is None and cut is not None:
                self._seen = self.clock()  # lit until it has had time to look
            self.cut = cut

    def _known(self) -> bool:
        return (
            self.cut is not None
            and self._last is not None
            and self.clock() - self._last[0] <= BLIND_SECONDS
        )

    def lit(self) -> bool:
        with self._lock:
            recent = self.clock() - self._seen <= LEFT_SECONDS
            return self._sitting or recent or not self._known()

    def sit(self) -> str:
        """What the avatar is told: this sitting's own name, "away", or nothing when not known."""
        with self._lock:
            return "" if not self._known() else self._sit if self._sitting else "away"

    def minutes(self) -> int | None:
        """How long he has been sitting, or standing, or None when nobody is known to be there."""
        with self._lock:
            if not self._known() or not self._sitting:
                return None
            return int((self.clock() - self._since) // 60)

    def metres(self) -> float | None:
        with self._lock:
            fresh = self._last is not None and self.clock() - self._last[0] <= 30
            return self._last[1] if self._last is not None and fresh else None

    def look_down(self, pin: int) -> None:
        """Its own trouble never slows the chair sensor, which the screens depend on."""
        if self.clock() < self._down_again:
            return
        try:
            self.feed_height(read_ping(pin))
        except Exception as exc:  # noqa: BLE001 - tried again in five minutes
            print(f"ping: {type(exc).__name__}: {exc}", file=sys.stderr)
            self._down_again = self.clock() + 300

    def run(self) -> None:
        while True:
            try:
                self.feed(read_distance(self.pins))
                # After the other sensor, never at once: each would hear the other's sound.
                if self.floor is not None and self.lit():
                    self.look_down(self.floor[0])
            except Exception as exc:  # noqa: BLE001 - tried again, less often
                print(f"chair: {type(exc).__name__}: {exc}", file=sys.stderr)
                time.sleep(30)
            time.sleep(CHAIR_SECONDS)


CHAIR: Chair | None = None  # set when the device has both a screen and a distance sensor


class Watch:
    """An on/off pin, watched between two reports from gpiozero's callbacks: how long it was
    high, and how many separate noises (falling edges, close ones counted once) it gave. Falling
    edges come once per pulse whether a module's output idles high or low."""

    def __init__(
        self,
        high: bool = False,
        ignore: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._lock, self._clock = threading.Lock(), clock
        self._start = clock() + ignore  # nothing before this counts
        self._since: float | None = self._start if high else None
        self._high_s, self._noises, self._last = 0.0, 0, float("-inf")
        self.device: Any = None  # keeps the pin open

    def rise(self) -> None:
        with self._lock:
            if self._since is None:
                self._since = self._clock()

    def fall(self) -> None:
        with self._lock:
            now = self._clock()
            self._add_high(now)
            self._since = None
            if now >= self._start:
                if now - self._last > NOISE_GAP_SECONDS:
                    self._noises += 1
                self._last = now

    def _add_high(self, now: float) -> None:
        if self._since is not None:
            self._high_s += max(0.0, now - max(self._since, self._start))

    def take(self) -> tuple[float, int] | None:
        """(percent of the time high, noises) since the last call; None before there is any."""
        with self._lock:
            now = self._clock()
            if now <= self._start:
                return None
            self._add_high(now)
            if self._since is not None:
                self._since = now
            out = round(100.0 * self._high_s / (now - self._start), 1), self._noises
            self._start, self._high_s, self._noises = now, 0.0, 0
            return out


WATCHES: dict[int, Watch] = {}  # pin -> its watch, for as long as the agent runs


def watch_pin(pin: int, driver: str) -> Watch | None:
    """The pin's watch, opened the first time. None without gpiozero."""
    if pin not in WATCHES:
        try:
            from gpiozero import DigitalInputDevice
        except ImportError:
            return None
        # With its wire off, a pin rests where nothing is reported: low for motion, high for
        # noise. (gpiozero's "active" is the low level when it pulls a pin up.)
        pull_up = driver == "noise"
        device = DigitalInputDevice(pin, pull_up=pull_up)
        high = bool(device.is_active) != pull_up
        watch = Watch(high, PIR_WARMUP_SECONDS if driver == "motion" else 0.0)
        watch.device = device
        device.when_activated = watch.fall if pull_up else watch.rise
        device.when_deactivated = watch.rise if pull_up else watch.fall
        WATCHES[pin] = watch
    return WATCHES[pin]


def open_watches(cfg: dict[str, Any]) -> None:
    """Start watching at once, so the first report already covers something."""
    for part in cfg.get("parts", []):
        if part["driver"] in ("motion", "noise"):
            try:
                watch_pin(int(part["pins"]["out"]), part["driver"])
            except Exception as exc:  # noqa: BLE001 - tried again at each report
                print(f"{part.get('id')}: {type(exc).__name__}: {exc}", file=sys.stderr)


def ble_count(seconds: float = 10.0) -> int | None:
    try:
        import asyncio

        from bleak import BleakScanner  # type: ignore[import-not-found]
    except ImportError:
        return None
    devices = asyncio.run(BleakScanner.discover(timeout=seconds))
    return len({d.address for d in devices})


def wifi_count() -> int | None:
    try:
        out = subprocess.run(
            ["nmcli", "-t", "-f", "BSSID", "device", "wifi", "list"],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return None
    return len({line for line in out.splitlines() if line.strip()})


def readings(cfg: dict[str, Any]) -> dict[str, Any]:
    body: dict[str, Any] = {}
    for part in cfg.get("parts", []):
        try:
            if part["driver"] == "distance":
                # Two readers of the same pins would disturb each other.
                value = (
                    CHAIR.metres()
                    if CHAIR is not None
                    else read_distance({k: int(v) for k, v in part["pins"].items()})
                )
                if value is not None:
                    body[part["keys"]["distance"]] = value
            elif part["driver"] == "ping":
                value = CHAIR.height() if CHAIR is not None else read_ping(int(part["pins"]["sig"]))
                if value is not None:
                    body[part["keys"]["distance"]] = value
            elif part["driver"] in ("motion", "noise"):
                watch = watch_pin(int(part["pins"]["out"]), part["driver"])
                seen = watch.take() if watch is not None else None
                if seen is not None:
                    motion = part["driver"] == "motion"
                    body[part["keys"]["motion" if motion else "noises"]] = seen[0 if motion else 1]
        except Exception as exc:  # noqa: BLE001 - one sense failing never stops the others
            print(f"{part.get('id')}: {type(exc).__name__}: {exc}", file=sys.stderr)
    for sense, fn, key in (
        ("ble_count", ble_count, "ble_devices"),
        ("wifi_count", wifi_count, "wifi_networks"),
    ):
        if sense in cfg.get("builtin", []):
            try:
                value = fn()
            except Exception as exc:  # noqa: BLE001
                print(f"{sense}: {type(exc).__name__}: {exc}", file=sys.stderr)
                value = None
            if value is not None:
                body[key] = value
    body["_model"] = model()
    return body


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
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310
        said: bytes = resp.read(100)
    try:  # a redirected POST ends at a page that answers 200: only the avatar's "ok" counts
        ok = json.loads(said)["ok"] is True
    except (ValueError, KeyError, TypeError):
        ok = False
    if not ok:
        raise OSError("the report was not taken: the answer is not the avatar's")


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


def update(cfg: dict[str, Any]) -> bool:
    """True when new files were written (the caller exits so systemd restarts it)."""
    # Everything comes from the device's own signed path: its config holds its keys.
    base = cfg["report_url"]
    manifest = json.loads(_get(f"{base}/manifest.json"))
    if str(manifest.get("version")) == str(cfg.get("version")):
        return False
    fetched = {}
    for name, digest in manifest.get("files", {}).items():
        if "/" in name or name.startswith("."):
            raise ValueError(f"refusing file name {name!r}")
        data = _get(f"{base}/{name}")
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"{name}: checksum does not match the manifest")
        fetched[name] = data
    # config.json holds the version this agent goes by. Without the new one it would start again
    # as the old version, fetch the same files and restart, over and over.
    if str(json.loads(fetched.get("config.json", b"{}")).get("version")) != str(
        manifest.get("version")
    ):
        raise ValueError("the update does not bring its own version number")
    _install(fetched)
    return True


def pages(text: str, width: int, rows: int, measure: Callable[[str], float]) -> list[str]:
    """The text wrapped to the screen, a page at a time. A word too long for a line is cut."""
    lines: list[str] = []
    line = ""
    for word in text.split():
        while measure(word) > width:
            if line:
                lines.append(line)
                line = ""
            n = max(1, next((i for i in range(len(word), 0, -1) if measure(word[:i]) <= width), 1))
            lines.append(word[:n])
            word = word[n:]
        joined = f"{line} {word}".strip()
        if measure(joined) <= width:
            line = joined
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return ["\n".join(lines[i : i + rows]) for i in range(0, len(lines), rows)] or [""]


def line_top(n: int) -> int:
    """Where line n starts. the owner's screen is yellow in its top 16 rows and blue below, with a gap
    between them, so only the first line goes in the top part. Five lines still fit in 64 rows."""
    return 2 if n == 0 else 16 + (n - 1) * 12


def draw(device: Any, page: str, shift: int = 0) -> None:
    from luma.core.render import canvas  # type: ignore[import-not-found]

    with canvas(device) as d:
        for n, line in enumerate(page.split("\n")):
            d.text((shift, line_top(n)), line, fill="white", font=screen_font())


def screen_font() -> Any:
    from PIL import ImageFont

    return ImageFont.load_default()


def face(offset: int, minutes: int | None, now: float, standing: bool = False) -> tuple[str, str]:
    """The clock's two parts: how long he has been sitting or standing (the date until that is
    known), and the time. `offset` is his from UTC, so the Pi's own time zone does not matter."""
    t = time.gmtime(now + offset)
    clock = f"{t.tm_hour % 12 or 12}:{t.tm_min:02d}"
    if minutes is None:
        return time.strftime("%a, %b ", t) + str(t.tm_mday), clock
    hours, rest = divmod(minutes, 60)
    how = "Standing" if standing else "Sitting"
    return f"{how} {hours} h {rest:02d} min" if hours else f"{how} {rest} min", clock


def draw_clock(device: Any, top: str, clock: str, shift: int = 0) -> None:
    from luma.core.render import canvas

    big = clock_font()
    left, up, right, down = big.getbbox(clock)
    x = max(0, (device.width - 4 - (right - left)) // 2) - left + shift
    with canvas(device) as d:
        d.text((shift, line_top(0)), top, fill="white", font=screen_font())
        d.text(
            (x, 16 + (device.height - 16 - (down - up)) // 2 - up), clock, fill="white", font=big
        )


def clock_font() -> Any:
    from PIL import ImageFont

    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 40)
    except OSError:
        return ImageFont.load_default(40)


def told(data: bytes, chair: Chair | None) -> tuple[str, int | None]:
    """The text in the avatar's answer, and his offset from UTC when the screen is a clock. The
    answer also carries the distance under which the chair is taken, once that is known."""
    raw = data.decode("ascii", "replace")
    try:
        got = json.loads(raw)
    except ValueError:
        if raw.lstrip().startswith("<"):  # a sign-in page, not the avatar's words
            raise
        return raw, None  # an older service sends the text alone
    if not isinstance(got, dict):
        return raw, None
    if chair is not None:
        cut = got.get("cut")
        chair.learn(float(cut) if isinstance(cut, int | float) and 0.05 < cut < 4 else None)
    clock = got.get("clock")
    return str(got.get("text") or ""), clock if isinstance(clock, int) else None


def screen_loop(
    cfg: dict[str, Any], device: Any = None, rounds: int | None = None, chair: Chair | None = None
) -> None:
    """Shows the avatar's text, or the clock, until the process ends. The last text stays up while the network
    is down. The picture moves by a pixel now and then, so a still text does not burn in. With a
    chair to look at, the screen is dark while nobody sits there."""
    if device is None:
        from luma.core.interface.serial import i2c  # type: ignore[import-not-found]
        from luma.oled.device import ssd1306  # type: ignore[import-not-found]

        device = ssd1306(i2c(port=1, address=int(cfg["i2c"])))
        device.contrast(80)
    margin, height = 4, 12  # room for the shift; one line of the built-in font
    font = screen_font()
    text, n, dark = "Hello. Connecting...", 0, False
    offset: int | None = None

    def measure(words: str) -> float:
        # In one-bit mode, as it is drawn: letters are wider there than in smooth text.
        return float(font.getlength(words, "1"))

    def rest(seconds: float) -> bool:
        """Waits. True when somebody sat down or left meanwhile."""
        if chair is None:
            time.sleep(seconds)
            return False
        return chair.changed.wait(seconds)

    while rounds is None or n < rounds:
        if chair is not None:
            chair.changed.clear()
        sit = chair.sit() if chair is not None else ""
        try:
            text, offset = told(_get(f"{cfg['url']}?v=3&sit={sit}"), chair)
        except Exception as exc:  # noqa: BLE001 - keep the last text and try again
            print(f"screen text: {type(exc).__name__}: {exc}", file=sys.stderr)
        n += 1
        if chair is not None and not chair.lit():
            if not dark:
                device.hide()
                dark = True
            rest(SCREEN_SECONDS)
            continue
        ticking = offset is not None and not text
        shown = [""] if ticking else pages(
            text, device.width - margin, device.height // height, measure
        )  # fmt: skip
        until = time.monotonic() + SCREEN_SECONDS
        moved = False
        while not moved:
            for page in shown:  # every page once, even when that takes longer than a fetch
                if ticking and offset is not None:
                    minutes = chair.minutes() if chair is not None else None
                    up = chair is not None and chair.standing()
                    draw_clock(device, *face(offset, minutes, time.time(), up), n % margin)
                else:
                    draw(device, page, n % margin)
                if dark:  # drawn first, so the old text never flashes up
                    device.show()
                    dark = False
                moved = rest(PAGE_SECONDS)
                if moved:
                    break
            if time.monotonic() >= until:
                break


def run_screen(cfg: dict[str, Any], chair: Chair | None = None) -> None:
    while True:
        try:
            screen_loop(cfg, chair=chair)
        except Exception as exc:  # noqa: BLE001 - a loose wire must not stop the sensors
            print(f"screen: {type(exc).__name__}: {exc}", file=sys.stderr)
        time.sleep(60)


def start_chair(cfg: dict[str, Any]) -> Chair | None:
    """Looks at the chair all the time when the device can also show something."""
    global CHAIR
    part = next((p for p in cfg.get("parts", []) if p["driver"] == "distance"), None)
    if part is None or not cfg.get("screen"):
        return None
    ping = next((p for p in cfg.get("parts", []) if p["driver"] == "ping"), None)
    floor = (int(ping["pins"]["sig"]), float(ping["standing_over_m"])) if ping else None
    CHAIR = Chair({k: int(v) for k, v in part["pins"].items()}, floor=floor)
    threading.Thread(target=CHAIR.run, daemon=True).start()
    return CHAIR


def main() -> int:
    cfg = load_config()
    open_watches(cfg)
    chair = start_chair(cfg)
    if cfg.get("screen"):
        threading.Thread(target=run_screen, args=(cfg["screen"], chair), daemon=True).start()
    if cfg.get("touch"):
        import touch  # type: ignore[import-not-found]

        threading.Thread(target=touch.run, args=(cfg["touch"], chair), daemon=True).start()
    last_update = 0.0
    while True:
        if time.time() - last_update >= UPDATE_SECONDS:
            last_update = time.time()
            try:
                if update(cfg):
                    return 0  # systemd starts the new version
            except Exception as exc:  # noqa: BLE001 - keep reporting on the old version
                print(f"update: {type(exc).__name__}: {exc}", file=sys.stderr)
        try:
            post(cfg["report_url"], readings(cfg))
        except Exception as exc:  # noqa: BLE001 - try again next round
            print(f"report: {type(exc).__name__}: {exc}", file=sys.stderr)
        time.sleep(max(60, int(cfg.get("post_minutes", 5)) * 60))


if __name__ == "__main__":
    sys.exit(main())
