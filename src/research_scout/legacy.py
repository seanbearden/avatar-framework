"""The legacy plan's code (docs/legacy.md): stewards, the split recovery key, and the memory
bundle in open formats.

Three pieces, all inert until the owner fills in `config/legacy.yaml` and turns it on:

1. **Stewards.** The people who answer for the avatar after the owner: who they are (GitHub handles
   only; real names stay out of the repo), and the thresholds for pausing, correcting and
   switching it off. The handover trigger is fixed in the schema: a death certificate through
   the trustee. Nothing here lets the avatar decide on its own that the owner has died, and nothing
   treats a pause or a switch-off as something to recover from.
2. **A recovery key split k of n** (Shamir's secret sharing over GF(2^8), byte by byte). The
   recovery key's public half is added to every encrypted replica's recipients, so any k
   stewards together can read the avatar's memory, and fewer than k learn nothing about the key.
3. **The memory bundle.** Once a quarter, a tar.gz of the library as SQLite *and* as one JSON
   Lines file per table, plus the persona, interests and this plan, with a manifest of SHA-256
   hashes. Encrypted to the same recipients and put beside the replicas. Plain formats, so
   that a reader decades from now needs no particular model, vendor or cloud.

Stdlib only, apart from the age encryption that `replicas` already uses.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import secrets
import sqlite3
import tarfile
import tempfile
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .settings import load_yaml, validated

Role = Literal["steward", "trustee", "enforcer"]
Vehicle = Literal["undecided", "delaware-purpose-trust", "nonprofit-fund", "steward-trust"]

BUNDLE_FORMAT = "avatar-memory-bundle/1"
SHARE_PREFIX = "avatar-share-v1"


# ---- stewards -------------------------------------------------------------------------------


class Person(BaseModel):
    model_config = ConfigDict(extra="forbid")

    github: str = Field(pattern=r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
    role: Role = "steward"
    # The date this person agreed in writing (ISO). Empty means asked, not yet agreed.
    agreed: str = ""

    @field_validator("agreed")
    @classmethod
    def _iso(cls, v: str) -> str:
        if v:
            datetime.fromisoformat(v)
        return v


class Recovery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # The recovery key's age PUBLIC key. Its private half exists only as shares.
    recipient: str = ""
    threshold: int = Field(default=3, ge=2, le=255)
    shares: int = Field(default=5, ge=2, le=255)

    @model_validator(mode="after")
    def _k_le_n(self) -> Recovery:
        if self.threshold > self.shares:
            raise ValueError("recovery.threshold cannot exceed recovery.shares")
        if self.recipient and not self.recipient.startswith("age1"):
            raise ValueError("recovery.recipient must be an age public key (age1...)")
        return self


class Bundle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    every_months: int = Field(default=3, ge=1, le=12)


class LegacyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    vehicle: Vehicle = "undecided"
    people: list[Person] = Field(default_factory=list)
    recovery: Recovery = Field(default_factory=Recovery)
    bundle: Bundle = Field(default_factory=Bundle)
    # Fixed by the schema, not a setting: being unreachable is not being dead.
    handover_trigger: Literal["death-certificate-via-trustee"] = "death-certificate-via-trustee"
    # After the owner's death nothing new is filed as his; the persona can only be corrected.
    persona_frozen_after_death: Literal[True] = True

    @model_validator(mode="after")
    def _shape(self) -> LegacyConfig:
        handles = [p.github.lower() for p in self.people]
        if len(handles) != len(set(handles)):
            raise ValueError("each person appears once")
        if self.enabled:
            for problem in self.problems():
                raise ValueError(problem)
        return self

    @property
    def stewards(self) -> list[Person]:
        return [p for p in self.people if p.role == "steward"]

    def problems(self) -> list[str]:
        """What stands between this file and a working handover. Empty when it is ready."""
        out: list[str] = []
        n = len(self.stewards)
        if not 3 <= n <= 5 or n % 2 == 0:
            out.append(
                f"3 or 5 stewards are needed (an odd number, so a vote can't tie); {n} named"
            )
        if not any(p.role == "trustee" for p in self.people):
            out.append("no trustee named")
        if not self.recovery.recipient:
            out.append("no recovery key yet: run `research-scout legacy split`")
        if self.recovery.shares > len(self.people):
            out.append(
                f"{self.recovery.shares} shares but only {len(self.people)} people to hold them"
            )
        if self.recovery.threshold <= self.recovery.shares // 2:
            out.append("recovery.threshold must be a majority of the shares")
        pending = [p.github for p in self.people if not p.agreed]
        if pending:
            out.append("not yet agreed in writing: " + ", ".join(pending))
        return out

    def votes_needed(self, action: str) -> int:
        """Stewards needed for an action. Pausing takes one; everything else a majority."""
        if action == "pause":
            return 1
        if action in ("resume", "correct", "approve", "switch-off", "appoint"):
            return majority(len(self.stewards))
        raise ValueError(f"unknown action {action!r}")


def majority(n: int) -> int:
    return n // 2 + 1


def load_legacy_config(path: Path) -> LegacyConfig:
    return validated(LegacyConfig, load_yaml(path), path)


# ---- Shamir's secret sharing over GF(2^8) ----------------------------------------------------
# Each byte of the secret is the constant term of its own random polynomial of degree k-1;
# share x holds every polynomial's value at x. Any k shares give the constant terms back by
# Lagrange interpolation at 0, and k-1 shares are consistent with every possible secret
# (Shamir 1979, "How to share a secret", CACM 22(11)). Field: GF(2^8) with the AES polynomial
# x^8 + x^4 + x^3 + x + 1, so addition is XOR.

_EXP = [0] * 512
_LOG = [0] * 256
_v = 1
for _i in range(255):
    _EXP[_i] = _v
    _LOG[_v] = _i
    _v ^= (_v << 1) ^ (0x11B if _v & 0x80 else 0)  # multiply by the generator 3
    _v &= 0xFF
for _i in range(255, 512):
    _EXP[_i] = _EXP[_i - 255]


def _mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _EXP[_LOG[a] + _LOG[b]]


def _div(a: int, b: int) -> int:
    if b == 0:
        raise ZeroDivisionError("division by zero in GF(256)")
    if a == 0:
        return 0
    return _EXP[(_LOG[a] - _LOG[b]) % 255]


def _eval(coeffs: list[int], x: int) -> int:
    y = 0
    for c in reversed(coeffs):  # Horner
        y = _mul(y, x) ^ c
    return y


def _checksum(body: str) -> str:
    return hashlib.sha256(body.encode()).hexdigest()[:8]


def split(secret: bytes, threshold: int, shares: int) -> list[str]:
    """Split `secret` into `shares` text shares, any `threshold` of which rebuild it."""
    if not 2 <= threshold <= shares <= 255:
        raise ValueError("need 2 <= threshold <= shares <= 255")
    if not secret:
        raise ValueError("nothing to split")
    polys = [[b] + [secrets.randbelow(256) for _ in range(threshold - 1)] for b in secret]
    out = []
    for x in range(1, shares + 1):
        ys = bytes(_eval(p, x) for p in polys)
        body = f"{SHARE_PREFIX}-{threshold}-{x}-{ys.hex()}"
        out.append(f"{body}-{_checksum(body)}")
    return out


def parse_share(text: str) -> tuple[int, int, bytes]:
    """(threshold, x, y-bytes) from one share; refuses a mistyped or foreign one."""
    text = text.strip()
    if not text.startswith(SHARE_PREFIX + "-"):
        raise ValueError("not an avatar recovery share")
    body, _, check = text.rpartition("-")
    if _checksum(body) != check:
        raise ValueError("share checksum does not match: mistyped or damaged")
    k, x, ys = body[len(SHARE_PREFIX) + 1 :].split("-")
    return int(k), int(x), bytes.fromhex(ys)


def combine(shares: Iterable[str]) -> bytes:
    """Rebuild the secret from at least `threshold` distinct shares."""
    parsed = [parse_share(s) for s in shares if s.strip()]
    if not parsed:
        raise ValueError("no shares given")
    k = parsed[0][0]
    if any(p[0] != k for p in parsed):
        raise ValueError("shares come from different splits")
    by_x = {x: ys for _, x, ys in parsed}
    if len(by_x) < k:
        raise ValueError(f"{len(by_x)} distinct share(s); this split needs {k}")
    points = list(by_x.items())[:k]
    length = len(points[0][1])
    if any(len(ys) != length for _, ys in points):
        raise ValueError("shares have different lengths")
    # Lagrange basis at 0: l_j(0) = prod_{m != j} x_m / (x_m - x_j); minus is XOR here.
    basis = []
    for j, (xj, _) in enumerate(points):
        num, den = 1, 1
        for m, (xm, _) in enumerate(points):
            if m != j:
                num = _mul(num, xm)
                den = _mul(den, xm ^ xj)
        basis.append(_div(num, den))
    out = bytearray(length)
    for i in range(length):
        acc = 0
        for (_, ys), lj in zip(points, basis, strict=True):
            acc ^= _mul(ys[i], lj)
        out[i] = acc
    return bytes(out)


def split_identity(identity: str, cfg: LegacyConfig) -> tuple[str, list[str]]:
    """Split an age identity per the config. Returns (its public key, the shares)."""
    from .replicas import public_of

    if not identity.startswith("AGE-SECRET-KEY-"):
        raise ValueError("expected an age identity (AGE-SECRET-KEY-...)")
    public = public_of(identity)
    if cfg.recovery.recipient and cfg.recovery.recipient != public:
        raise ValueError("this key is not the recovery key in config/legacy.yaml")
    return public, split(identity.encode(), cfg.recovery.threshold, cfg.recovery.shares)


def combine_identity(shares: Iterable[str], cfg: LegacyConfig) -> str:
    """Rebuild the recovery identity, and check it against the configured public key."""
    from .replicas import public_of

    identity = combine(shares).decode("ascii", errors="replace")
    if not identity.startswith("AGE-SECRET-KEY-"):
        raise ValueError("these shares do not rebuild an age key")
    if cfg.recovery.recipient and public_of(identity) != cfg.recovery.recipient:
        raise ValueError("the rebuilt key does not match recovery.recipient")
    return identity


# ---- the memory bundle ----------------------------------------------------------------------


def _jsonable(v: Any) -> Any:
    if isinstance(v, bytes):
        return {"base64": base64.b64encode(v).decode()}
    return v


def _tables(db: sqlite3.Connection) -> list[str]:
    rows = db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' "
        "ORDER BY name"
    ).fetchall()
    return [r[0] for r in rows]


def build_bundle(
    library_path: Path,
    texts: Mapping[str, Path],
    *,
    now: datetime | None = None,
    jsonl: bool = True,
) -> tuple[bytes, dict[str, Any]]:
    """The bundle (tar.gz bytes) and its manifest. `texts` maps names inside the bundle to
    files to include as they are (persona, interests, this plan); missing ones are listed.
    `jsonl=False` leaves out the JSON Lines twin of each table (its rows are still counted)."""
    now = now or datetime.now(UTC)
    files: dict[str, bytes] = {}
    tables: dict[str, int] = {}
    with tempfile.TemporaryDirectory() as tmp:
        # A consistent copy through SQLite's own backup, never a raw file read mid-write.
        copy = Path(tmp) / "library.sqlite"
        src = sqlite3.connect(f"file:{library_path}?mode=ro", uri=True)
        dst = sqlite3.connect(copy)
        try:
            src.backup(dst)
        finally:
            src.close()
        try:
            integrity = str(dst.execute("PRAGMA integrity_check").fetchone()[0])
            for t in _tables(dst):
                if not jsonl:
                    tables[t] = int(dst.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0])
                    continue
                cur = dst.execute(f'SELECT * FROM "{t}"')
                cols = [d[0] for d in cur.description]
                lines = [
                    json.dumps(
                        {c: _jsonable(v) for c, v in zip(cols, row, strict=True)},
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    for row in cur
                ]
                tables[t] = len(lines)
                files[f"tables/{t}.jsonl"] = ("\n".join(lines) + ("\n" if lines else "")).encode()
        finally:
            dst.close()
        files["library.sqlite"] = copy.read_bytes()
    missing = []
    for name, path in texts.items():
        if path.exists():
            files[name] = path.read_bytes()
        else:
            missing.append(name)
    manifest: dict[str, Any] = {
        "format": BUNDLE_FORMAT,
        "created": now.astimezone(UTC).isoformat(),
        "integrity_check": integrity,
        "tables": tables,
        "missing": missing,
        "files": {n: hashlib.sha256(b).hexdigest() for n, b in sorted(files.items())},
        "readme": (
            "The avatar's memory of the owner, in open formats. library.sqlite is the "
            "database; tables/*.jsonl, where present, is the same data, one JSON object per row. Text files "
            "are as they were in the repository. Hashes are SHA-256. See docs/legacy.md."
        ),
    }
    files["MANIFEST.json"] = json.dumps(manifest, indent=2, sort_keys=True).encode()
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as tar:
        stamp = int(now.timestamp())
        for name in sorted(files):
            info = tarfile.TarInfo(name)
            info.size = len(files[name])
            info.mtime = stamp
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(files[name]))
    return gzip.compress(raw.getvalue(), mtime=0), manifest


def verify_bundle(data: bytes) -> dict[str, Any]:
    """Open a bundle and check every file against the manifest. Returns the manifest plus
    `ok` and `bad` (names whose hash does not match, or that are missing)."""
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(data)), mode="r") as tar:
        contents = {}
        for m in tar.getmembers():
            if not m.isfile():
                continue
            fh = tar.extractfile(m)
            assert fh is not None
            contents[m.name] = fh.read()
    manifest: dict[str, Any] = json.loads(contents.pop("MANIFEST.json"))
    if manifest.get("format") != BUNDLE_FORMAT:
        raise ValueError(f"unknown bundle format {manifest.get('format')!r}")
    bad = [
        name
        for name, sha in manifest["files"].items()
        if hashlib.sha256(contents.get(name, b"\0missing")).hexdigest() != sha
    ]
    return manifest | {"ok": not bad and manifest["integrity_check"] == "ok", "bad": bad}


def period(now: datetime, every_months: int) -> str:
    """The bundle period `now` falls in, named by its first month: 2026-10 for Oct-Dec 2026
    when bundles are quarterly."""
    start = (now.month - 1) // every_months * every_months + 1
    return f"{now.year}-{start:02d}"


def bundle_key(prefix: str, now: datetime, every_months: int) -> str:
    return f"{prefix}legacy/{period(now.astimezone(UTC), every_months)}.tar.gz.age"


def periodic_bundle(
    cfg: LegacyConfig,
    recipients: list[str],
    library_path: Path,
    texts: Mapping[str, Path],
    stores: list[tuple[Any, Any]],
    *,
    now: datetime | None = None,
) -> dict[str, str]:
    """Put this period's encrypted bundle in every replica store that lacks it. Per store:
    `ok`, `present` or the error. Never raises; does nothing while legacy is off."""
    from .replicas import encrypt

    if not cfg.enabled or not cfg.recovery.recipient:
        return {}
    now = now or datetime.now(UTC)
    todo = []
    out: dict[str, str] = {}
    for target, store in stores:
        key = bundle_key(target.prefix, now, cfg.bundle.every_months)
        try:
            if key in store.list(f"{target.prefix}legacy/"):
                out[target.name] = "present"
            else:
                todo.append((target, store, key))
        except Exception as exc:  # noqa: BLE001
            out[target.name] = f"{type(exc).__name__}: {exc}"[:300]
    if not todo:
        return out
    try:
        data, _ = build_bundle(library_path, texts, now=now)
        cipher = encrypt(data, sorted(set(recipients) | {cfg.recovery.recipient}))
    except Exception as exc:  # noqa: BLE001
        return out | {"bundle": f"{type(exc).__name__}: {exc}"[:300]}
    for target, store, key in todo:
        try:
            store.put(key, cipher)
            out[target.name] = "ok"
        except Exception as exc:  # noqa: BLE001
            out[target.name] = f"{type(exc).__name__}: {exc}"[:300]
    return out


def default_texts(repo_root: Path) -> dict[str, Path]:
    """The repository files every bundle carries."""
    return {
        "persona.yaml": repo_root / "config" / "persona.yaml",
        "interests.yaml": repo_root / "config" / "interests.yaml",
        "legacy.yaml": repo_root / "config" / "legacy.yaml",
        "legacy.md": repo_root / "docs" / "legacy.md",
        "persona.md": repo_root / "docs" / "persona.md",
    }
