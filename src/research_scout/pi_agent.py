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
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

HOME = Path(__file__).resolve().parent
UPDATE_SECONDS = 6 * 3600
USER_AGENT = "avatar-pi-agent"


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


def main() -> int:
    cfg = load_config()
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
