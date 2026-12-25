"""Checks a copy of the camera's SD card (docs/eye-card.md): is every photo the one the camera
saved, and is none missing? The board writes the card in hardware/devices/eye-freenove/eye_card.h.

Each log line carries an HMAC over itself and the line before it. The key is the board's own signed
path, which is on the board and in this repository but not on the card. So this shows what somebody
did who had only the card. It shows nothing about somebody who also read the key out of the board."""

from __future__ import annotations

import hashlib
import hmac
import re
from pathlib import Path

LINE = re.compile(
    r"((\d{7}) up=(\d+) utc=(-|\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ) sha=([0-9a-f]{64})) "
    r"mac=([0-9a-f]{64})"
)
PREV = re.compile(r"prev=([0-9a-f]{64})")
FOLDER = re.compile(r"D\d{7}")
START = "0" * 64
SHOWN = 20  # problems listed by name


def board_key(device_yaml: Path) -> str:
    """The camera's signature, from its firmware's configuration."""
    m = re.search(r"/eye/eye-[a-z0-9-]+/([0-9a-f]{32})/", device_yaml.read_text(encoding="utf-8"))
    if m is None:
        raise ValueError(f"{device_yaml} is not a camera's")
    return m[1]


def check(card: Path, key: str) -> tuple[list[str], list[str]]:
    """What the card holds, and what is wrong with it (empty: nothing)."""
    root = card / "AVATAR" if (card / "AVATAR").is_dir() else card
    folders = sorted(f for f in root.iterdir() if f.is_dir() and FOLDER.fullmatch(f.name))
    secret = f"card\n{key}".encode()
    told: list[str] = []
    wrong: list[str] = []
    photos, starts, torn, cleared = 0, 0, 0, 0
    first = last = mac = ""
    times: list[str] = []
    up = -1
    for folder in folders:
        log = folder / "LOG.TXT"
        text = log.read_text(encoding="ascii", errors="replace") if log.exists() else ""
        named = set()
        for i, line in enumerate(text.splitlines()):
            if m := PREV.fullmatch(line):
                # The oldest folder's own beginning cannot be checked: what came before was erased.
                if i or (mac and m[1] != mac):
                    wrong.append(f"{folder.name}: it does not follow the photos before it")
                mac = m[1]
                continue
            m = LINE.fullmatch(line)
            if m is None:
                torn += 1
                continue
            signed = hmac.new(secret, f"{mac} {m[1]}".encode(), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(signed, m[6]):
                wrong.append(f"photo {m[2]}: its line was changed, or lines before it are missing")
            if last and int(m[2]) != int(last) + 1:
                wrong.append(f"photo {m[2]} comes right after {last}")
            mac, last, first = m[6], m[2], first or m[2]
            starts += int(m[3]) < up
            up = int(m[3])
            if m[4] != "-":
                times.append(m[4])
            name = f"P{m[2]}.JPG"
            named.add(name)
            photo = folder / name
            if not photo.exists() and folder == folders[0] != folders[-1]:
                cleared += 1  # the camera empties the oldest folder when it needs room
            elif not photo.exists():
                wrong.append(f"photo {m[2]} is missing")
            elif hashlib.sha256(photo.read_bytes()).hexdigest() != m[5]:
                wrong.append(f"photo {m[2]} is not the one the camera saved")
            else:
                photos += 1
        extra = sorted(p.name for p in folder.glob("P*.JPG") if p.name not in named)
        # A power cut between a photo and its line leaves one, at the very end.
        allowed = 1 if folder == folders[-1] else 0
        wrong += [f"{folder.name}/{name} is in no log" for name in extra[: len(extra) - allowed]]
    if not last:
        return ["No photos from the camera on this card."], wrong
    told.append(f"{photos} photos as the camera saved them, numbers {first} to {last}.")
    if times:
        told.append(f"Taken between {times[0]} and {times[-1]} (UTC), as far as the board knew.")
    if starts:
        told.append(f"The board restarted {starts} time(s) in between.")
    if torn:
        told.append(f"{torn} log line(s) cut off, as a power cut leaves them.")
    if first != "0000001" or (folders and folders[0].name != "D0000000"):
        told.append("Older photos are gone: the camera removes the oldest when the card is full.")
    told.append(f"Compare {int(last)} with the last number the avatar has: later ones would show.")
    if cleared:
        told.append(
            f"{cleared} photos of the oldest folder are gone. The camera does that when the card is "
            "full; if the card has room, somebody else did."
        )
    if len(wrong) > SHOWN:
        wrong = [*wrong[:SHOWN], f"and {len(wrong) - SHOWN} more"]
    return told, wrong
