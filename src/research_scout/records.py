"""Encrypted copies outside Google of the records that are not in the library.

`replicas.py` copies the library. Two kinds of record live beside it, as plain objects in Google's
buckets, and would go with the Google account:

* the Kalshi scout's ledger and results (`kalshi/` in the library bucket) and the owner's tickets and
  fills (`kalshi/` in the chat bucket);
* the evidence of screened calls (`phone/evidence/` in the phone bucket), kept four years.

The scout job copies them after the library, to the same stores and the same keys. Each object is
encrypted by itself and copied when it is new or has changed, so a day costs what changed that day.
A manifest names every object of that moment; it is written last, so it never points at a copy that
is not there. Copies expire after 90 days (infra/aws), so an unchanged one is made again once it is
REFRESH old. What is deleted at Google leaves the next manifest, and its copy expires.

Never in the way: a failure is reported and counted, and the run goes on.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from .replicas import BlobStore, ReplicaConfig, ReplicaTarget, _stamp, decrypt, encrypt

ROOT = "records/"  # under a target's prefix, beside library/ and manifests/
AWS_PREFIX = "replicas/"  # what the deploy gives the Amazon target (deploy/bootstrap.py)
REFRESH = timedelta(days=30)
BUDGET_S = 120.0  # a first copy of everything may take a few runs


class Source(Protocol):
    def fingerprints(self, prefix: str) -> dict[str, str]:
        """Every object under `prefix`, with a value that changes when its content does."""

    def get(self, name: str) -> bytes | None: ...


class GcsSource:
    def __init__(self, bucket: str) -> None:
        from google.cloud import storage  # optional dependency: pip install avatar[gcp]

        self._bucket = storage.Client().bucket(bucket)

    def fingerprints(self, prefix: str) -> dict[str, str]:
        return {
            b.name: str(b.md5_hash or b.generation)
            for b in self._bucket.list_blobs(prefix=prefix)
            if not b.name.endswith("/")
        }

    def get(self, name: str) -> bytes | None:
        from google.api_core.exceptions import NotFound

        try:
            return bytes(self._bucket.blob(name).download_as_bytes())
        except NotFound:
            return None


@dataclass(frozen=True)
class Kind:
    """One set of records: where they are, and what a copy of them is called."""

    name: str  # the folder they are restored to
    source: Source
    prefix: str
    skip: tuple[str, ...] = ()  # objects made from the others


def newest_manifest(store: BlobStore, prefix: str) -> dict[str, Any] | None:
    keys = [k for k in store.list(f"{prefix}{ROOT}manifests/") if k.endswith(".json")]
    if not keys:
        return None
    out: dict[str, Any] = json.loads(store.get(keys[-1]))
    return out


def _look(kinds: list[Kind]) -> dict[str, tuple[Kind, str, str]]:
    """Copy name -> its kind, its object and its fingerprint."""
    return {
        f"{kind.name}/{name}": (kind, name, mark)
        for kind in kinds
        for name, mark in sorted(kind.source.fingerprints(kind.prefix).items())
        if name not in kind.skip
    }


def _copy_to(
    target: ReplicaTarget,
    store: BlobStore,
    there: dict[str, tuple[Kind, str, str]],
    recipients: list[str],
    now: datetime,
    out_of_time: Callable[[], bool],
) -> str:
    root = target.prefix + ROOT
    last = newest_manifest(store, target.prefix)
    had: dict[str, dict[str, Any]] = last["files"] if last else {}
    # An emptied bucket must not become the newest copy.
    for group in sorted({name.split("/", 1)[0] for name in had}):
        if not any(name.startswith(group + "/") for name in there):
            raise RuntimeError(f"no {group} records at Google, though the last copy has some")
    held = set(store.list(root + "files/"))
    files: dict[str, dict[str, Any]] = {}
    copied = left = 0
    for name, (kind, source_name, mark) in there.items():
        old = had.get(name)
        if old and old["object"] not in held:
            old = None
        if old and old["mark"] == mark and now - datetime.fromisoformat(old["copied"]) < REFRESH:
            files[name] = old
            continue
        if out_of_time():
            left += 1
            if old:
                files[name] = old  # the copy before the change, until the next run
            continue
        plain = kind.source.get(source_name)
        if plain is None:  # deleted since the listing
            continue
        sha = hashlib.sha256(plain).hexdigest()
        tag = hashlib.sha256(f"{name}\n{sha}".encode()).hexdigest()[:24]
        key = f"{root}files/{_stamp(now)}-{tag}.age"
        store.put(key, encrypt(plain, recipients))
        files[name] = {
            "object": key,
            "sha256": sha,
            "size": len(plain),
            "mark": mark,
            "copied": now.astimezone(UTC).isoformat(),
        }
        copied += 1
    if copied or files.keys() != had.keys():
        body = {"created": now.astimezone(UTC).isoformat(), "files": files}
        store.put(f"{root}manifests/{_stamp(now)}.json", json.dumps(body, sort_keys=True).encode())
    if left:
        return f"ok, {copied} copied, {left} left for the next run"
    return f"ok, {copied} copied" if copied else "unchanged"


def copy_records(
    cfg: ReplicaConfig,
    kinds: list[Kind],
    stores: list[tuple[ReplicaTarget, BlobStore]],
    *,
    now: datetime | None = None,
    budget_s: float = BUDGET_S,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[dict[str, str], dict[str, str]]:
    """Per store: what was copied; and per store what went wrong. Never raises."""
    if not cfg.enabled or not kinds or not stores:
        return {}, {}
    now = now or datetime.now(UTC)
    until = clock() + budget_s
    done: dict[str, str] = {}
    errors: dict[str, str] = {}
    try:
        there = _look(kinds)
    except Exception as exc:  # noqa: BLE001 - copies never fail the run
        return {}, {"list": f"{type(exc).__name__}: {exc}"[:300]}
    for target, store in stores:
        try:
            done[target.name] = _copy_to(
                target, store, there, cfg.recipients(), now, lambda: clock() >= until
            )
        except Exception as exc:  # noqa: BLE001
            errors[target.name] = f"{type(exc).__name__}: {exc}"[:300]
    return done, errors


class FolderStore:
    """A bucket's objects as files, fetched with `aws s3 sync`: a restore needs no sign-in here."""

    def __init__(self, folder: Path) -> None:
        self.name, self._folder = "folder", folder

    def put(self, key: str, data: bytes) -> None:
        raise RuntimeError("a fetched folder is only read")

    def get(self, key: str) -> bytes:
        return (self._folder / key).read_bytes()

    def size(self, key: str) -> int:
        return (self._folder / key).stat().st_size

    def list(self, prefix: str) -> list[str]:
        names = (p.relative_to(self._folder).as_posix() for p in self._folder.rglob("*"))
        return sorted(n for n in names if n.startswith(prefix) and (self._folder / n).is_file())


def restore_records(store: BlobStore, prefix: str, identity: str, dest: Path) -> dict[str, Any]:
    """The newest copy of every record, decrypted and checked, into the new folder `dest`."""
    last = newest_manifest(store, prefix)
    if last is None:
        raise RuntimeError("no copies of the records")
    dest.mkdir(mode=0o700, parents=True)
    for name, entry in last["files"].items():
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts:
            raise RuntimeError(f"{name}: not a name inside the folder")
        plain = decrypt(store.get(entry["object"]), identity)
        if hashlib.sha256(plain).hexdigest() != entry["sha256"]:
            raise RuntimeError(f"{name}: SHA-256 differs from the manifest")
        out = dest / path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(plain)
    return {"created": last["created"], "files": len(last["files"])}
