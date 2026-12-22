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
- ble_count: how many distinct Bluetooth LE advertisers were heard in 10 s. Addresses are
  counted in memory and never sent or stored.
- wifi_count: how many distinct Wi-Fi networks NetworkManager lists. Names are not sent.

And outputs. When its config has a `screen`: a 128x64 OLED showing the avatar's text
(luma.oled), fetched every 30 s and turned a page at a time. With a `touch` it also runs the touch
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
from collections.abc import Callable
from pathlib import Path
from typing import Any

HOME = Path(__file__).resolve().parent
UPDATE_SECONDS = 6 * 3600
USER_AGENT = "avatar-pi-agent"
SCREEN_SECONDS = 30  # between two fetches of the text to show
PAGE_SECONDS = 6


def load_config() -> dict[str, Any]:
    out: dict[str, Any] = json.loads((HOME / "config.json").read_text(encoding="utf-8"))
    return out


def model() -> str:
    try:
        return Path("/proc/device-tree/model").read_text(encoding="utf-8").strip("\x00\n")[:80]
    except OSError:
        return ""


def read_distance(pins: dict[str, int]) -> float | None:
    try:
        from gpiozero import DistanceSensor  # type: ignore[import-not-found]
    except ImportError:
        return None
    sensor = DistanceSensor(echo=pins["echo"], trigger=pins["trigger"], max_distance=4)
    try:
        time.sleep(0.5)
        return round(float(sensor.distance), 3)
    finally:
        sensor.close()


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
                value = read_distance({k: int(v) for k, v in part["pins"].items()})
                if value is not None:
                    body[part["keys"]["distance"]] = value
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
    with urllib.request.urlopen(req, timeout=30):  # noqa: S310
        pass


def update(cfg: dict[str, Any]) -> bool:
    """True when new files were written (the caller exits so systemd restarts it)."""
    manifest = json.loads(_get(cfg["manifest_url"]))
    if str(manifest.get("version")) == str(cfg.get("version")):
        return False
    base = cfg["manifest_url"].rsplit("/", 1)[0]
    fetched = {}
    for name, digest in manifest.get("files", {}).items():
        if "/" in name or name.startswith("."):
            raise ValueError(f"refusing file name {name!r}")
        data = _get(f"{base}/{name}")
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"{name}: checksum does not match the manifest")
        fetched[name] = data
    for name, data in fetched.items():
        tmp = HOME / f".{name}.new"
        tmp.write_bytes(data)
        tmp.replace(HOME / name)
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


def draw(device: Any, page: str, shift: int = 0) -> None:
    from luma.core.render import canvas  # type: ignore[import-not-found]

    with canvas(device) as d:
        d.multiline_text((shift, 0), page, fill="white", font=screen_font(), spacing=2)


def screen_font() -> Any:
    from PIL import ImageFont

    return ImageFont.load_default()


def screen_loop(cfg: dict[str, Any], device: Any = None, rounds: int | None = None) -> None:
    """Shows the avatar's text until the process ends. The last text stays up while the network
    is down. The picture moves by a pixel now and then, so a still text does not burn in."""
    if device is None:
        from luma.core.interface.serial import i2c  # type: ignore[import-not-found]
        from luma.oled.device import ssd1306  # type: ignore[import-not-found]

        device = ssd1306(i2c(port=1, address=int(cfg["i2c"])))
        device.contrast(80)
    margin, height = 4, 12  # room for the shift; one line of the built-in font
    font = screen_font()
    text, n = "Hello. Connecting...", 0

    def measure(words: str) -> float:
        # In one-bit mode, as it is drawn: letters are wider there than in smooth text.
        return float(font.getlength(words, "1"))

    while rounds is None or n < rounds:
        try:
            text = _get(cfg["url"]).decode("ascii", "replace")
        except Exception as exc:  # noqa: BLE001 - keep the last text and try again
            print(f"screen text: {type(exc).__name__}: {exc}", file=sys.stderr)
        shown = pages(text, device.width - margin, device.height // height, measure)
        until = time.monotonic() + SCREEN_SECONDS
        while True:
            for page in shown:  # every page once, even when that takes longer than a fetch
                draw(device, page, n % margin)
                time.sleep(PAGE_SECONDS)
            if time.monotonic() >= until:
                break
        n += 1


def run_screen(cfg: dict[str, Any]) -> None:
    while True:
        try:
            screen_loop(cfg)
        except Exception as exc:  # noqa: BLE001 - a loose wire must not stop the sensors
            print(f"screen: {type(exc).__name__}: {exc}", file=sys.stderr)
        time.sleep(60)


def main() -> int:
    cfg = load_config()
    if cfg.get("screen"):
        threading.Thread(target=run_screen, args=(cfg["screen"],), daemon=True).start()
    if cfg.get("touch"):
        import touch  # type: ignore[import-not-found]

        threading.Thread(target=touch.run, args=(cfg["touch"],), daemon=True).start()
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
