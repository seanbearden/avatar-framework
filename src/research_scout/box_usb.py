#!/usr/bin/python3 -I
"""Backs up a lab box's recordings to a USB drive (docs/kalshi-books.md). Runs on the box as root,
started by systemd when the agent writes usb-ask; the box's usb.sh installs it as
/usr/local/sbin/avatar-box-usb.

It only mounts. It never formats, repairs or erases, and it mounts nothing that could be a Mac's
backup disk. The copying is done by book_lab.py as the unprivileged user, who sees one folder of the
drive and nothing else on it. The drive is mounted only while files are copied, so between
backups it can be pulled out.
"""

from __future__ import annotations

import json
import os
import pwd
import subprocess
import sys
from pathlib import Path
from typing import Any

HOME = Path("/opt/avatar-box")
USER = "avatar-box"
RUN = Path("/run/avatar-box-usb")  # only root can enter, so only root can reach the whole drive
SHOWN = Path("/run/avatar-box-usb-books")  # the one folder, for the unprivileged user
LAST = Path("/var/lib/avatar-box-usb")  # the drive used last time
FOLDER = "avatar-kalshi-books"
COPY_SECONDS = 1800

FORMATS = {"exfat": "exfat", "vfat": "vfat", "ext4": "ext4"}
MAC_FORMATS = {"apfs", "hfsplus", "hfs"}
MAC_PARTS = {  # Apple's partition types: APFS, HFS+, Core Storage, Apple boot, Apple RAID
    "7c3457ef-0000-11aa-aa11-00306543ecac", "48465300-0000-11aa-aa11-00306543ecac",
    "53746f72-6167-11aa-aa11-00306543ecac", "426f6f74-0000-11aa-aa11-00306543ecac",
    "52414944-0000-11aa-aa11-00306543ecac", "0xaf", "0xab", "0xa8",
}  # fmt: skip
SYSTEM_PARTS = {  # small ones that hold no files of the owner's: EFI, Microsoft reserved
    "c12a7328-f81f-11d2-ba4b-00a0c93ec93b", "e3c9e316-0b5c-4db8-817d-f92df00215ae", "0xef",
}  # fmt: skip


def name_of(disk: dict[str, Any]) -> str:
    words = " ".join(str(disk.get(k) or "").strip() for k in ("vendor", "model"))
    return " ".join(words.split()) or "the drive"


def choose(disks: list[dict[str, Any]], last: str = "") -> tuple[dict[str, Any] | None, str]:
    """(the partition to use, with its disk's name) or (None, why not). "" when none is there."""
    good, why = [], ""
    for disk in disks:
        if disk.get("tran") != "usb" or disk.get("type") != "disk" or not disk.get("size"):
            continue  # nothing else on this computer is ever considered
        name = name_of(disk)
        parts = [p for p in disk.get("children") or [] if p.get("type") == "part"] or [disk]
        kinds = {str(p.get("fstype") or "").lower() for p in parts}
        types = {str(p.get("parttype") or "").lower() for p in parts}
        if kinds & MAC_FORMATS or types & MAC_PARTS:
            why = f"{name} is in a Mac format, which could be a Time Machine backup. Left alone."
            continue
        if "D3" in name.upper().split() and "SAMSUNG" in name.upper():
            why = f"{name} looks like the Time Machine disk. Left alone."
            continue
        data = [p for p in parts if str(p.get("parttype") or "").lower() not in SYSTEM_PARTS]
        if len(data) != 1:
            why = f"{name} has {len(data)} partitions, and I can't tell which to use. Left alone."
            continue
        part = data[0]
        kind = str(part.get("fstype") or "").lower()
        if kind not in FORMATS:
            why = f"{name} is in a format I don't write to ({kind or 'unknown'}). Left alone."
        elif part.get("ro") or disk.get("ro"):
            why = f"{name} is write-protected."
        elif any(part.get("mountpoints") or []):
            why = f"{name} is in use by something else on the Pi."
        else:
            good.append(part | {"name": name})
    if not good:
        return None, why
    return next((p for p in good if last and p.get("uuid") == last), good[0]), ""


def run(*args: str, timeout: float = 60) -> str:
    done = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
    if done.returncode:
        said = (done.stderr.strip() or f"exit {done.returncode}").splitlines()
        # a Python traceback says it in its last line, everything else in its first
        raise OSError(f"{args[0]}: {said[-1 if args[0] == 'runuser' else 0]}"[:200])
    return done.stdout


def disks() -> list[dict[str, Any]]:
    out = run(
        "lsblk", "--json", "--bytes", "--output",
        "PATH,TYPE,TRAN,SIZE,FSTYPE,PARTTYPE,VENDOR,MODEL,RO,MOUNTPOINTS,UUID",
    )  # fmt: skip
    found: list[dict[str, Any]] = json.loads(out)["blockdevices"]
    return found


def copy_to(part: dict[str, Any]) -> dict[str, Any]:
    """Mounts, lets the unprivileged user copy, and unmounts whatever happens."""
    owner = pwd.getpwnam(USER)
    RUN.mkdir(mode=0o700, exist_ok=True)
    whole = RUN / "drive"  # below RUN: a mounted drive hides its mount point's own permissions
    whole.mkdir(exist_ok=True)
    SHOWN.mkdir(mode=0o755, exist_ok=True)
    kind = FORMATS[str(part["fstype"]).lower()]
    options = "nosuid,nodev,noexec,noatime"
    if kind != "ext4":  # these keep no owners, so the whole drive is his; he sees one folder
        options += f",uid={owner.pw_uid},gid={owner.pw_gid},umask=077"
    run("mount", "-t", kind, "-o", options, "--", str(part["path"]), str(whole))
    try:
        folder = whole / FOLDER
        if folder.is_symlink():
            raise OSError(f"{FOLDER} on the drive is a link")
        if not folder.exists():
            folder.mkdir(mode=0o700)
            if kind == "ext4":
                os.chown(folder, owner.pw_uid, owner.pw_gid)
        run("mount", "--bind", "--", str(folder), str(SHOWN))
        try:
            out = run(
                "runuser", "-u", USER, "--", sys.executable, "-I", str(HOME / "book_lab.py"),
                "--backup", str(SHOWN), timeout=COPY_SECONDS,
            )  # fmt: skip
        finally:
            leave(SHOWN)
    finally:
        leave(whole)
    got = json.loads(out)
    return got if isinstance(got, dict) else {}


def leave(where: Path) -> None:
    try:
        run("umount", "--", str(where), timeout=300)
    except (OSError, subprocess.TimeoutExpired):  # it was pulled out
        subprocess.run(["umount", "--lazy", "--", str(where)], capture_output=True, check=False)


def backup() -> dict[str, Any]:
    try:
        last = LAST.read_text(encoding="utf-8").strip()
    except OSError:
        last = ""
    part, why = choose(disks(), last)
    if part is None:
        return {"state": "refused", "why": why} if why else {"state": "none"}
    try:
        got = {"drive": part["name"]} | copy_to(part)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return {"state": "error", "drive": part["name"], "why": str(exc)[:200]}
    LAST.write_text(str(part.get("uuid") or ""), encoding="utf-8")
    return got


def main() -> int:
    ask = HOME / "usb-ask"
    if ask.is_symlink() or ask.exists():
        ask.unlink()
    try:
        said = json.dumps(backup())
    except Exception as exc:  # noqa: BLE001 - the agent waits for an answer
        said = json.dumps({"state": "error", "why": f"{type(exc).__name__}: {exc}"[:200]})
    # Written as the box's own user: root follows no link that user could have put there.
    write = "import os,sys; open('usb-said.new','w').write(sys.argv[1]); " + (
        "os.replace('usb-said.new','usb-said')"
    )
    subprocess.run(
        ["runuser", "-u", USER, "--", sys.executable, "-I", "-c", write, said],
        cwd=HOME, check=False,
    )  # fmt: skip
    print(said)
    return 0


if __name__ == "__main__":
    sys.exit(main())
