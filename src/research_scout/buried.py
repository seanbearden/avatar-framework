"""The buried memory: the avatar's memory in pieces at several companies, found again from a key.

the owner's idea (2026-12-22): bury something, tell nobody, and come back years later to dig it up.
The encrypted copies in `replicas.py` are the everyday backup. This is for the day those are
gone, wiped or poisoned. See docs/buried-memory.md. Off until the owner turns it on.

How one burial is made, once a week:

1. The library and the persona files are packed (`legacy.build_bundle`) and encrypted with
   `age` to the buried key. The job holds only the public half: it can bury, never read.
2. The result is encrypted again under a one-time key K, then cut into n pieces of which any k
   rebuild it (Reed-Solomon). K is shared k of n (Shamir) and one share travels in each piece.
   So fewer than k pieces reveal nothing, *even to someone who has stolen the buried key*
   (Krawczyk 1993, "Secret sharing made short").
3. Each piece carries a signed, dated header with the SHA-256 of every piece, and is sealed so
   that all of it looks random. Its name is HMAC(label key, day and number): no index is kept
   anywhere, and a name says nothing to anyone without the key.
4. The pieces go to different companies. The config refuses a layout in which losing one company
   loses the memory, one company alone could rebuild it, or a thief of the job's credentials
   could delete enough pieces to destroy it.

Later runs notice missing pieces and regrow them from any k others, without being able to read
them. `dig` needs the root key (rebuilt from 2 of 3 shares) and goes back in time: newest
burial first, or the newest one before a given day, if the memory was poisoned that day.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import re
import secrets
import struct
import tarfile
from base64 import b64encode
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from itertools import product
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .legacy import (
    _div,
    _mul,
    build_bundle,
    combine,
    split,
    verify_bundle,
)
from .replicas import ReplicaTarget, _aws_config, decrypt, encrypt, public_of, s3_credentials
from .settings import SECTIONS, load_yaml, validated

WRITER_ENV = "AVATAR_BURIED_WRITER"
WRITER_PREFIX = "avatar-buried-writer-v1-"
MAX_PIECES = 24
HORIZON_DAYS = 3650  # how far back `dig` looks
TENDED = 3  # the newest burials that every run counts and regrows
# A piece must have reached its host about when its header says it was made. The header is
# signed by the job, so whoever steals the job can write any date; the host's clock is not theirs.
LATE = timedelta(hours=36)
ROOT_SHARES = (2, 3)


# ---- configuration --------------------------------------------------------------------------


class Host(ReplicaTarget):
    endpoint: str = ""  # both may come with the login instead (see `with_login`)
    bucket: str = ""
    company: str = Field(min_length=1)  # who can lose or close it; what independence counts
    prefix: str = "buried/"
    pieces: int = Field(default=2, ge=1, le=8)
    # What stops the job's own credentials from destroying pieces here:
    #   write-once     they may only create new objects (the AWS role's policy)
    #   locked         the bucket has a lock or retention rule (R2, Oracle)
    #   no-delete-key  they cannot delete, and the bucket keeps old versions (B2)
    guard: Literal["none", "write-once", "locked", "no-delete-key"] = "none"
    # Bucket in the path or in the host name; Tigris documents only the second.
    addressing: Literal["path", "virtual"] = "path"
    max_gb: float = Field(default=4.0, gt=0)  # stop burying here above this


class BuriedConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    recipient: str = ""  # the buried key's age public half
    verify_key: str = ""  # checks the signatures (Ed25519 public key, hex)
    threshold: int = Field(default=4, ge=2, le=MAX_PIECES)
    every_days: int = Field(default=7, ge=1, le=90)
    hosts: list[Host] = Field(default_factory=list)

    @model_validator(mode="after")
    def _ready(self) -> BuriedConfig:
        names = [h.name for h in self.hosts]
        if len(names) != len(set(names)):
            raise ValueError("each buried host needs its own name")
        if self.enabled and (problems := self.problems()):
            raise ValueError("buried memory: " + "; ".join(problems))
        return self

    @property
    def pieces(self) -> int:
        return sum(h.pieces for h in self.hosts)

    def per_company(self) -> dict[str, int]:
        out: dict[str, int] = defaultdict(int)
        for h in self.hosts:
            out[h.company.lower()] += h.pieces
        return dict(out)

    def problems(self) -> list[str]:
        """Why this layout does not protect the memory. Empty when it does."""
        out: list[str] = []
        k, n, by = self.threshold, self.pieces, self.per_company()
        if not self.recipient.startswith("age1"):
            out.append("no buried key yet (recipient)")
        if len(self.verify_key) != 64:
            out.append("no signature key yet (verify_key)")
        if n > MAX_PIECES:
            out.append(f"at most {MAX_PIECES} pieces")
        if len(by) < 3:
            out.append(f"at least 3 companies are needed; {len(by)} named")
        for company, held in sorted(by.items()):
            if n - held < k:
                out.append(f"losing {company} would leave {n - held} pieces; {k} are needed")
            if held >= k:
                out.append(f"{company} alone would hold enough pieces to rebuild the memory")
        guarded = sum(h.pieces for h in self.hosts if h.guard != "none")
        if guarded < k:
            out.append(
                f"only {guarded} pieces are safe from the job's own credentials; {k} are needed"
            )
        return out

    def layout(self) -> list[Host]:
        """Host of piece 1, 2, ...: round the hosts in turn."""
        out: list[Host] = []
        for turn in range(max((h.pieces for h in self.hosts), default=0)):
            out += [h for h in self.hosts if h.pieces > turn]
        return out

    def odds_lost(self, survives: float) -> float:
        """Chance the memory is lost if each company independently still has its pieces with
        probability `survives`. A company fails as a whole, so its pieces are not independent."""
        held = list(self.per_company().values())
        lost = 0.0
        for alive in product((True, False), repeat=len(held)):
            if sum(h for h, a in zip(held, alive, strict=True) if a) < self.threshold:
                p = 1.0
                for a in alive:
                    p *= survives if a else 1 - survives
                lost += p
        return lost


def load_buried_config(path: Path) -> BuriedConfig:
    return validated(
        BuriedConfig, load_yaml(path), path, section="buried", sections=SECTIONS["memory"]
    )


# ---- keys -----------------------------------------------------------------------------------
# One root of 32 random bytes; everything else is derived from it (HKDF-SHA256), so 2 of 3
# shares of one short secret bring everything back. The job gets only the writer half: the
# label key (to find and seal pieces) and the signing key. It never gets the age identity.


def _derive(root: bytes, what: str) -> bytes:
    from cryptography.hazmat.primitives.hashes import SHA256
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    return HKDF(
        algorithm=SHA256(), length=32, salt=None, info=f"avatar-buried/1/{what}".encode()
    ).derive(root)


_BECH = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"


def _age_identity(raw: bytes) -> str:
    """32 bytes as an age identity (bech32, BIP 173)."""

    def polymod(values: list[int]) -> int:
        chk = 1
        for v in values:
            top = chk >> 25
            chk = (chk & 0x1FFFFFF) << 5 ^ v
            for i, g in enumerate((0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3)):
                chk ^= g if top >> i & 1 else 0
        return chk

    hrp = "age-secret-key-"
    bits = "".join(f"{b:08b}" for b in raw)
    bits += "0" * (-len(bits) % 5)
    data = [int(bits[i : i + 5], 2) for i in range(0, len(bits), 5)]
    head = [ord(c) >> 5 for c in hrp] + [0] + [ord(c) & 31 for c in hrp]
    check = polymod(head + data + [0] * 6) ^ 1
    data += [check >> 5 * (5 - i) & 31 for i in range(6)]
    return (hrp + "1" + "".join(_BECH[d] for d in data)).upper()


@dataclass(frozen=True)
class Writer:
    """What the job holds: enough to bury, find, check and regrow pieces, not to read them."""

    label_key: bytes = field(repr=False)
    sign_key: bytes = field(repr=False)

    @classmethod
    def from_root(cls, root: bytes) -> Writer:
        return cls(_derive(root, "label"), _derive(root, "sign"))

    @classmethod
    def parse(cls, text: str) -> Writer:
        text = text.strip()
        raw = bytes.fromhex(text.removeprefix(WRITER_PREFIX))
        if not text.startswith(WRITER_PREFIX) or len(raw) != 64:
            raise ValueError(f"{WRITER_ENV} is not a buried-memory writer key")
        return cls(raw[:32], raw[32:])

    def text(self) -> str:
        return WRITER_PREFIX + (self.label_key + self.sign_key).hex()

    def verify_key(self) -> str:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        return (
            Ed25519PrivateKey.from_private_bytes(self.sign_key)
            .public_key()
            .public_bytes_raw()
            .hex()
        )

    def sign(self, data: bytes) -> bytes:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        return Ed25519PrivateKey.from_private_bytes(self.sign_key).sign(data)

    def _mac(self, what: str, day: date, i: int) -> bytes:
        return hmac.new(self.label_key, f"{what}|{day}|{i}".encode(), hashlib.sha256).digest()

    def name(self, day: date, i: int) -> str:
        return self._mac("name", day, i).hex()[:40]

    def seal(self, day: date, i: int, plain: bytes) -> bytes:
        from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

        nonce = secrets.token_bytes(12)
        return nonce + ChaCha20Poly1305(self._mac("seal", day, i)).encrypt(nonce, plain, None)

    def unseal(self, day: date, i: int, blob: bytes) -> bytes:
        from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

        return ChaCha20Poly1305(self._mac("seal", day, i)).decrypt(blob[:12], blob[12:], None)


def identity_of(root: bytes) -> str:
    return _age_identity(_derive(root, "age"))


@dataclass(frozen=True)
class NewKeys:
    writer: str = field(repr=False)
    shares: list[str] = field(repr=False)
    recipient: str
    verify_key: str


def new_keys() -> NewKeys:
    """A new root, already split. The root itself is never returned or written."""
    root = secrets.token_bytes(32)
    k, n = ROOT_SHARES
    shares = split(root, k, n)
    for pair in ((0, 1), (0, 2), (1, 2)):
        if combine(shares[i] for i in pair) != root:  # prove it before anyone relies on it
            raise RuntimeError("the shares do not rebuild the key")
    writer = Writer.from_root(root)
    return NewKeys(writer.text(), shares, public_of(identity_of(root)), writer.verify_key())


def root_from_shares(lines: Iterable[str], cfg: BuriedConfig) -> bytes:
    root = combine(lines)
    if len(root) != 32:
        raise ValueError("these shares do not rebuild a buried-memory key")
    if cfg.recipient and public_of(identity_of(root)) != cfg.recipient:
        raise ValueError("the rebuilt key is not the one in config/memory.yaml (buried.recipient)")
    return root


# ---- cutting and rebuilding ----------------------------------------------------------------
# Piece x holds, for every byte position, the value at x of a polynomial of degree k-1 over
# GF(2^8). Any k values fix the polynomial, so any other one follows by Lagrange interpolation.
# For the data the polynomial passes through the k data blocks at x = 1..k (Reed-Solomon); for
# the key K it passes through K at x = 0 and random values elsewhere (Shamir).


def interpolate(points: Mapping[int, bytes], at: int) -> bytes:
    """The block at `at`, from exactly as many blocks as the polynomial needs."""
    if at in points:
        return points[at]
    acc, size = 0, len(next(iter(points.values())))
    for xj, block in points.items():
        num, den = 1, 1
        for xm in points:
            if xm != xj:
                num, den = _mul(num, xm ^ at), _mul(den, xm ^ xj)
        c = _div(num, den)
        # Multiply a whole block by a constant with a lookup table, then XOR it as one integer.
        table = bytes(_mul(c, v) for v in range(256))
        acc ^= int.from_bytes(block.translate(table), "big")
    return acc.to_bytes(size, "big")


def _cut(data: bytes, k: int, n: int) -> dict[int, bytes]:
    size = -(-len(data) // k)
    data = data.ljust(size * k, b"\0")
    blocks = {x: data[(x - 1) * size : x * size] for x in range(1, k + 1)}
    return blocks | {x: interpolate(blocks, x) for x in range(k + 1, n + 1)}


def _share_key(key: bytes, k: int, n: int) -> dict[int, bytes]:
    fixed = {0: key} | {x: secrets.token_bytes(len(key)) for x in range(1, k)}
    return {x: interpolate(fixed, x) for x in range(1, n + 1)}


@dataclass(frozen=True)
class Piece:
    day: date
    index: int
    head: bytes  # canonical JSON, signed
    sig: bytes
    body: bytes  # this piece's 32-byte share of K, then its data block
    stored: datetime | None = None  # by the host's clock

    @property
    def meta(self) -> dict[str, Any]:
        out: dict[str, Any] = json.loads(self.head)
        return out

    def pack(self) -> bytes:
        return struct.pack(">I", len(self.head)) + self.head + self.sig + self.body


def make_pieces(
    payload: bytes, writer: Writer, recipient: str, k: int, n: int, now: datetime
) -> list[Piece]:
    from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

    once = secrets.token_bytes(32)
    # K encrypts exactly one message, so a fixed nonce never repeats under it.
    data = ChaCha20Poly1305(once).encrypt(bytes(12), encrypt(payload, recipient), None)
    blocks, shares = _cut(data, k, n), _share_key(once, k, n)
    bodies = {x: shares[x] + blocks[x] for x in blocks}
    day = now.astimezone(UTC).date()
    head = json.dumps(
        {
            "v": 1,
            "day": day.isoformat(),
            "created": now.astimezone(UTC).isoformat(),
            "k": k,
            "n": n,
            "size": len(data),
            "pieces": [hashlib.sha256(bodies[x]).hexdigest() for x in range(1, n + 1)],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    sig = writer.sign(head)
    return [Piece(day, x, head, sig, bodies[x]) for x in range(1, n + 1)]


def open_piece(
    writer: Writer, verify_key: str, day: date, i: int, blob: bytes, stored: datetime | None = None
) -> Piece:
    """Unseal and check one piece: seal, signature, day, number and hash. Raises if any is off."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    plain = writer.unseal(day, i, blob)
    (size,) = struct.unpack(">I", plain[:4])
    head, sig, body = plain[4 : 4 + size], plain[4 + size : 68 + size], plain[68 + size :]
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(verify_key)).verify(sig, head)
    piece = Piece(day, i, head, sig, body, stored)
    meta = piece.meta
    if meta["v"] != 1 or meta["day"] != day.isoformat() or not 1 <= i <= meta["n"]:
        raise ValueError("the header belongs to another piece")
    if hashlib.sha256(body).hexdigest() != meta["pieces"][i - 1]:
        raise ValueError("the piece does not match its signed hash")
    return piece


def regrow(pieces: list[Piece], i: int) -> Piece:
    """Piece i again, from any k others of its burial. Needs no key beyond the writer's, and the
    signed header proves the result is the original piece, byte for byte."""
    meta = pieces[0].meta
    body = interpolate({p.index: p.body for p in pieces[: meta["k"]]}, i)
    if hashlib.sha256(body).hexdigest() != meta["pieces"][i - 1]:
        raise ValueError("the regrown piece does not match its signed hash")
    return Piece(pieces[0].day, i, pieces[0].head, pieces[0].sig, body)


def rebuild(pieces: list[Piece], identity: str) -> bytes:
    from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

    meta = pieces[0].meta
    k = meta["k"]
    if len(pieces) < k:
        raise ValueError(f"{len(pieces)} good pieces; {k} are needed")
    points = {p.index: p.body for p in pieces[:k]}
    key = interpolate({x: b[:32] for x, b in points.items()}, 0)
    blocks = {x: b[32:] for x, b in points.items()}
    data = b"".join(interpolate(blocks, x) for x in range(1, k + 1))[: meta["size"]]
    return decrypt(ChaCha20Poly1305(key).decrypt(bytes(12), data, None), identity)


# ---- hosts ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Found:
    size: int
    stored: datetime


class PieceHost(Protocol):
    def listing(self, history: bool = False) -> dict[str, Found]:
        """Objects by name. `history`: also ones that were deleted but live on as old versions."""

    def put(self, name: str, data: bytes) -> None:
        """Create; never replace."""

    def bodies(self, name: str, history: bool = False) -> list[tuple[bytes, datetime]]:
        """The object; with `history`, then any older versions of it the host kept."""

    def delete(self, name: str) -> None:
        """Every version of it. Only with the owner's credentials."""


LOGIN_FIELDS = "ENDPOINT BUCKET KEY_ID SECRET"


def with_login(host: Host) -> tuple[Host, dict[str, str]]:
    """The host and its boto3 credentials. AVATAR_BURIED_<NAME> holds one line, LOGIN_FIELDS
    separated by spaces, so connecting a company is one thing to paste. Without it, the host's own
    settings and `s3_credentials` count. Errors never show the line: it holds a secret."""
    line = os.environ.get(f"AVATAR_BURIED_{host.name.upper()}", "")
    if host.auth != "keys" or not line.strip():
        return host, s3_credentials(host)
    parts = line.split()
    if len(parts) != 4 or not parts[0].startswith("https://"):
        raise ValueError(f"AVATAR_BURIED_{host.name.upper()} must be: {LOGIN_FIELDS}")
    endpoint, bucket, key_id, secret = parts
    # Backblaze and Oracle name their region in the endpoint and check it in the signature.
    m = re.search(r"//s3\.([a-z0-9-]+)\.backblazeb2\.com|\.objectstorage\.([a-z0-9-]+)\.", endpoint)
    region = (m[1] or m[2]) if m else host.region
    found = host.model_copy(update={"endpoint": endpoint, "bucket": bucket, "region": region})
    return found, {"aws_access_key_id": key_id, "aws_secret_access_key": secret}


class S3Host:
    def __init__(self, host: Host, client: Any = None) -> None:
        creds: dict[str, str] = {}
        if client is None:
            host, creds = with_login(host)
        self.host = host
        if client is None:
            import boto3
            from botocore.config import Config  # type: ignore[import-untyped]

            # No SDK checksums: not every S3-compatible service takes the AWS defaults, and every
            # piece has its own signed SHA-256.
            config = _aws_config().merge(
                Config(
                    s3={"addressing_style": host.addressing},
                    request_checksum_calculation="when_required",
                    response_checksum_validation="when_required",
                )
            )
            client = boto3.client(
                "s3",
                endpoint_url=host.endpoint,
                region_name=host.region,
                config=config,
                **creds,
            )
        self._s3 = client

    def listing(self, history: bool = False) -> dict[str, Found]:
        # ListObjects, not V2: Oracle's S3 API documents only the first.
        out: dict[str, Found] = {}
        kw: dict[str, Any] = {"Bucket": self.host.bucket, "Prefix": self.host.prefix}
        while True:
            resp = self._s3.list_objects(**kw)
            rows = resp.get("Contents", [])
            for o in rows:
                out[o["Key"][len(self.host.prefix) :]] = Found(o["Size"], o["LastModified"])
            if not resp.get("IsTruncated") or not rows:
                break
            kw["Marker"] = rows[-1]["Key"]
        for v in self._versions(self.host.prefix) if history else []:
            if not v.get("marker"):
                name = v["Key"][len(self.host.prefix) :]
                out.setdefault(name, Found(v["Size"], v["LastModified"]))
        return out

    def put(self, name: str, data: bytes) -> None:
        kw: dict[str, Any] = {"IfNoneMatch": "*"} if self.host.guard == "write-once" else {}
        # A bucket with a default Object Lock retention takes no upload without it.
        kw["ContentMD5"] = b64encode(hashlib.md5(data, usedforsecurity=False).digest()).decode()
        self._s3.put_object(Bucket=self.host.bucket, Key=self.host.prefix + name, Body=data, **kw)

    def _versions(self, prefix: str) -> list[dict[str, Any]]:
        """Versions and delete markers, newest first per key; none if the host keeps none, does
        not offer the call or does not allow it."""
        out: list[dict[str, Any]] = []
        kw: dict[str, Any] = {"Bucket": self.host.bucket, "Prefix": prefix}
        while True:
            try:
                resp = self._s3.list_object_versions(**kw)
            except Exception:  # noqa: BLE001
                return out
            out += resp.get("Versions", [])
            out += [m | {"marker": True} for m in resp.get("DeleteMarkers", [])]
            if not resp.get("IsTruncated") or not resp.get("NextKeyMarker"):
                return out
            kw["KeyMarker"] = resp["NextKeyMarker"]
            if resp.get("NextVersionIdMarker"):
                kw["VersionIdMarker"] = resp["NextVersionIdMarker"]

    def bodies(self, name: str, history: bool = False) -> list[tuple[bytes, datetime]]:
        key = self.host.prefix + name
        out: list[tuple[bytes, datetime]] = []
        try:
            o = self._s3.get_object(Bucket=self.host.bucket, Key=key)
            out.append((bytes(o["Body"].read()), o["LastModified"]))
        except Exception as exc:  # deleted, with older versions perhaps still there
            code = str(getattr(exc, "response", {}).get("Error", {}).get("Code", ""))
            if code not in ("NoSuchKey", "404", "NotFound"):
                raise
        for v in self._versions(key) if history else []:
            if v["Key"] != key or v.get("marker") or (v.get("IsLatest") and out):
                continue
            o = self._s3.get_object(Bucket=self.host.bucket, Key=key, VersionId=v["VersionId"])
            out.append((bytes(o["Body"].read()), o["LastModified"]))
        return out

    def delete(self, name: str) -> None:
        key = self.host.prefix + name
        versions = [v for v in self._versions(key) if v["Key"] == key]
        for v in versions:
            self._s3.delete_object(Bucket=self.host.bucket, Key=key, VersionId=v["VersionId"])
        if not versions:
            self._s3.delete_object(Bucket=self.host.bucket, Key=key)

    def can_delete(self, name: str) -> bool | None:
        """Try to destroy `name` with these credentials, as a thief would. None: no clear answer."""
        key = self.host.prefix + name
        try:
            made = self._s3.head_object(Bucket=self.host.bucket, Key=key)
        except Exception:  # noqa: BLE001 - not there yet, or not allowed to look
            made = {}
        try:
            if not made:
                self.put(name, b"probe: may these credentials delete?")
                made = self._s3.head_object(Bucket=self.host.bucket, Key=key)
            kw = {"VersionId": v} if (v := made.get("VersionId")) else {}
            self._s3.delete_object(Bucket=self.host.bucket, Key=key, **kw)
        except Exception as exc:  # noqa: BLE001
            code = getattr(exc, "response", {}).get("ResponseMetadata", {}).get("HTTPStatusCode")
            return False if made and code in (401, 403, 409) else None
        return True


Hosts = dict[str, PieceHost]


def make_hosts(cfg: BuriedConfig, *, owner: bool = False) -> tuple[Hosts, dict[str, str]]:
    """Hosts that could be reached, and why the others could not. `owner`: with key pairs from
    the environment everywhere, for a machine that is not the job."""
    out: Hosts = {}
    errors: dict[str, str] = {}
    for h in cfg.hosts:
        try:
            out[h.name] = S3Host(h.model_copy(update={"auth": "keys"}) if owner else h)
        except Exception as exc:  # noqa: BLE001 - reported, never fatal
            errors[h.name] = f"{type(exc).__name__}: {exc}"[:300]
    return out, errors


# ---- finding -------------------------------------------------------------------------------


@dataclass
class Survey:
    """What every host lists, matched to days and piece numbers with the label key."""

    days: dict[date, dict[int, list[str]]] = field(default_factory=dict)  # day -> piece -> hosts
    used: dict[str, int] = field(default_factory=dict)  # bytes per host that answered
    errors: dict[str, str] = field(default_factory=dict)

    def newest(self) -> list[date]:
        return sorted(self.days, reverse=True)


def survey(writer: Writer, hosts: Hosts, now: datetime, *, history: bool = False) -> Survey:
    out = Survey()
    where: dict[str, list[str]] = defaultdict(list)
    for name, host in hosts.items():
        try:
            listing = host.listing(history)
        except Exception as exc:  # noqa: BLE001
            out.errors[name] = f"{type(exc).__name__}: {exc}"[:300]
            continue
        out.used[name] = sum(f.size for f in listing.values())
        for label in listing:
            where[label].append(name)
    today = now.astimezone(UTC).date()
    for back in range(HORIZON_DAYS if where else 0):
        day = today - timedelta(days=back)
        for i in range(1, MAX_PIECES + 1):
            if at := where.get(writer.name(day, i)):
                out.days.setdefault(day, {})[i] = at
    return out


@dataclass
class Burial:
    day: date
    pieces: list[Piece]  # good ones, one per number, all of one burial
    damaged: list[int]  # numbers whose current object at some host is not a good piece

    @property
    def k(self) -> int:
        return int(self.pieces[0].meta["k"]) if self.pieces else 0

    @property
    def n(self) -> int:
        return int(self.pieces[0].meta["n"]) if self.pieces else 0

    @property
    def whole(self) -> bool:
        return bool(self.pieces) and len(self.pieces) >= self.k

    @property
    def on_time(self) -> bool:
        """Did at least k pieces reach their hosts when the burial says it was made? Regrown
        pieces arrive later, which is fine as long as k first ones are left to vouch for it."""
        if not self.pieces:
            return False
        made = datetime.fromisoformat(self.pieces[0].meta["created"])
        ok = [p for p in self.pieces if p.stored and abs(p.stored - made) <= LATE]
        return len(ok) >= self.k


def fetch(
    writer: Writer, verify_key: str, hosts: Hosts, sv: Survey, day: date, *, history: bool = False
) -> Burial:
    """The good pieces of one day. Anything that fails its checks is left out, not trusted."""
    groups: dict[bytes, dict[int, Piece]] = defaultdict(dict)
    damaged: set[int] = set()
    for i, at in sv.days.get(day, {}).items():
        for name in at:
            try:
                found = hosts[name].bodies(writer.name(day, i), history)
            except Exception:  # noqa: BLE001 - one unreadable copy must not stop the others
                damaged.add(i)
                continue
            if not found:  # listed, but the host has nothing to give
                damaged.add(i)
            for nth, (blob, stored) in enumerate(found):
                try:
                    piece = open_piece(writer, verify_key, day, i, blob, stored)
                except Exception:  # noqa: BLE001
                    if nth == 0:
                        damaged.add(i)
                    continue
                old = groups[piece.head].get(i)
                # Of two copies of a piece keep the one that arrived first.
                if old is None or (old.stored and stored < old.stored):
                    groups[piece.head][i] = piece
    # Two burials under one day: one that can be rebuilt and whose pieces arrived when it says
    # they did beats a larger one that did not.
    burials = [Burial(day, [g[i] for i in sorted(g)], sorted(damaged)) for g in groups.values()]
    return max(
        burials,
        key=lambda b: (b.whole and b.on_time, b.whole, len(b.pieces)),
        default=Burial(day, [], sorted(damaged)),
    )


# ---- what the job does -----------------------------------------------------------------------


def _bury(
    cfg: BuriedConfig, writer: Writer, hosts: Hosts, sv: Survey, payload: bytes, now: datetime
) -> tuple[int, dict[str, str]]:
    layout, errors, put = cfg.layout(), {}, 0
    for piece in make_pieces(payload, writer, cfg.recipient, cfg.threshold, len(layout), now):
        host = layout[piece.index - 1]
        if host.name not in sv.used:
            continue  # already reported by the survey
        blob = writer.seal(piece.day, piece.index, piece.pack())
        if sv.used[host.name] + len(blob) > host.max_gb * 1e9:
            errors[host.name] = f"full: over {host.max_gb} GB buried there"
            continue
        try:
            hosts[host.name].put(writer.name(piece.day, piece.index), blob)
            sv.used[host.name] += len(blob)
            put += 1
        except Exception as exc:  # noqa: BLE001
            errors[host.name] = f"{type(exc).__name__}: {exc}"[:300]
    return put, errors


def _regrow_missing(
    cfg: BuriedConfig, writer: Writer, hosts: Hosts, sv: Survey, day: date
) -> tuple[int, str]:
    """Put back the pieces of `day` that no host lists. Returns how many, and what is wrong."""
    b = fetch(writer, cfg.verify_key, hosts, sv, day)
    if not b.whole:
        return 0, f"{day}: only {len(b.pieces)} good pieces found; it may be lost"
    layout, back = cfg.layout(), 0
    missing = [i for i in range(1, b.n + 1) if i not in sv.days[day]]
    for i in missing:
        host = layout[i - 1] if i <= len(layout) else None
        if host is None or host.name not in sv.used:
            continue
        try:
            hosts[host.name].put(
                writer.name(day, i), writer.seal(day, i, regrow(b.pieces, i).pack())
            )
            back += 1
        except Exception:  # noqa: BLE001, S112 - counted below as still missing
            continue
    wrong = []
    if missing and not sv.errors:
        # With every host answering, a missing piece was deleted or never arrived.
        wrong.append(f"{len(missing)} of {b.n} pieces were missing, {back} put back")
    if b.damaged:
        wrong.append(f"damaged pieces: {', '.join(map(str, b.damaged))}")
    return back, f"{day}: " + "; ".join(wrong) if wrong else ""


def _unguarded(
    cfg: BuriedConfig, writer: Writer, hosts: Hosts, sv: Survey, now: datetime
) -> dict[str, str]:
    """`guard` in the settings is a claim. Once a week it is tried: a harmless probe object, one
    per month, that these credentials should not be able to delete."""
    out: dict[str, str] = {}
    probe = writer._mac("probe", now.date().replace(day=1), 0).hex()[:40]
    for h in cfg.hosts:
        host = hosts.get(h.name)
        if h.guard == "none" or h.name not in sv.used or not isinstance(host, S3Host):
            continue
        if host.can_delete(probe):
            out[f"{h.name} guard"] = f"the job can delete at {h.company}; set up: {h.guard}"
    return out


def tend(
    cfg: BuriedConfig,
    writer: Writer,
    hosts: Hosts,
    library_path: Path,
    texts: Mapping[str, Path],
    *,
    host_errors: Mapping[str, str] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """After a saved run: regrow missing pieces of recent burials, and bury a new one when it is
    due. The new one is read back and rebuilt as far as the job can (up to the age layer)."""
    now = now or datetime.now(UTC)
    if writer.verify_key() != cfg.verify_key:
        return {"error": f"{WRITER_ENV} does not belong to buried.verify_key"}
    sv = survey(writer, hosts, now)
    errors = dict(host_errors or {}) | sv.errors
    out: dict[str, Any] = {}
    recent = sv.newest()[:TENDED]
    since = now.astimezone(UTC).date() - timedelta(days=cfg.every_days)
    due = not any(d > since and len(sv.days[d]) >= cfg.threshold for d in recent)
    for day in recent:
        # Missing pieces show in the listing. Damaged ones only by reading, so once per burial.
        if len(sv.days[day]) < cfg.pieces or due:
            back, wrong = _regrow_missing(cfg, writer, hosts, sv, day)
            out["regrown"] = out.get("regrown", 0) + back
            if wrong:
                errors[str(day)] = wrong
    today = now.astimezone(UTC).date()
    if due and today not in sv.days:  # names are used once: a failed burial waits a day
        if (
            len(cfg.layout()) - sum(h.pieces for h in cfg.hosts if h.name not in sv.used)
            < cfg.threshold
        ):
            errors["buried"] = "too few hosts answer to bury anything"
        else:
            payload, _ = build_bundle(library_path, texts, now=now, jsonl=False)
            put, failed = _bury(cfg, writer, hosts, sv, payload, now)
            errors |= failed | _unguarded(cfg, writer, hosts, sv, now)
            b = fetch(writer, cfg.verify_key, hosts, survey(writer, hosts, now), today)
            out |= {"day": str(today), "put": put, "read_back": len(b.pieces), "of": cfg.pieces}
            if not b.whole:
                errors["buried"] = f"only {len(b.pieces)} pieces read back; {cfg.threshold} needed"
    return out | ({"errors": errors} if errors else {})


# ---- status, digging up, forgetting ------------------------------------------------------------


@dataclass(frozen=True)
class DayStatus:
    day: date
    listed: int
    good: int | None  # None: only counted, not read
    detail: str


def status(
    cfg: BuriedConfig, writer: Writer, hosts: Hosts, *, now: datetime | None = None, read: int = 0
) -> tuple[list[DayStatus], dict[str, str]]:
    """Every burial that can be found, newest first; the newest `read` are fetched and checked."""
    sv = survey(writer, hosts, now or datetime.now(UTC))
    out = []
    for nth, day in enumerate(sv.newest()):
        listed = len(sv.days[day])
        if nth >= read:
            out.append(DayStatus(day, listed, None, ""))
            continue
        b = fetch(writer, cfg.verify_key, hosts, sv, day)
        notes = [] if b.whole else ["cannot be rebuilt"]
        if b.damaged:
            notes.append("damaged: " + ", ".join(map(str, b.damaged)))
        if b.whole and not b.on_time:
            notes.append("reached its hosts later than its date says")
        out.append(DayStatus(day, listed, len(b.pieces), "; ".join(notes) or "ok"))
    return out, sv.errors


@dataclass(frozen=True)
class Dug:
    day: date
    pieces: int
    manifest: dict[str, Any]
    files: list[str]
    skipped: list[str]  # newer burials that were passed over, and why


def dig(
    cfg: BuriedConfig,
    root: bytes,
    hosts: Hosts,
    dest: Path,
    *,
    before: date | None = None,
    allow_late: bool = False,
    now: datetime | None = None,
) -> Dug:
    """The way back: the newest sound burial (before `before`, if given) into the new folder
    `dest`. Old versions are searched too, so pieces that were deleted or overwritten at a host
    that keeps history still count. Nothing doubtful is restored; every refusal is listed."""
    if dest.exists():
        raise FileExistsError(f"{dest} exists; dig into a new folder")
    writer, identity = Writer.from_root(root), identity_of(root)
    sv = survey(writer, hosts, now or datetime.now(UTC), history=True)
    skipped = [f"{name}: {err}" for name, err in sv.errors.items()]
    for day in sv.newest():
        if before and day >= before:
            continue
        b = fetch(writer, writer.verify_key(), hosts, sv, day, history=True)
        if not b.whole:
            skipped.append(
                f"{day}: {len(b.pieces)} good pieces of the {b.k or cfg.threshold} needed"
            )
            continue
        if not b.on_time and not allow_late:
            skipped.append(f"{day}: its pieces arrived later than its date says; it may be forged")
            continue
        try:
            payload = rebuild(b.pieces, identity)
            manifest = verify_bundle(payload)
        except Exception as exc:  # noqa: BLE001
            skipped.append(f"{day}: {type(exc).__name__}: {exc}")
            continue
        if not manifest["ok"]:
            skipped.append(f"{day}: files that fail their hash: {manifest['bad']}")
            continue
        files = _unpack(payload, dest, set(manifest["files"]))
        return Dug(day, len(b.pieces), manifest, files, skipped)
    raise RuntimeError("nothing sound to dig up. " + "; ".join(skipped or ["no pieces found"]))


def _unpack(payload: bytes, dest: Path, names: set[str]) -> list[str]:
    dest.mkdir(parents=True, mode=0o700)
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
        for name in sorted(names):
            if Path(name).name != name:
                raise ValueError(f"unexpected path in the bundle: {name}")
            fh = tar.extractfile(name)
            assert fh is not None
            (dest / name).write_bytes(fh.read())
    return sorted(names)


def forget(
    writer: Writer, hosts: Hosts, *, day: date | None = None, now: datetime | None = None
) -> dict[str, str]:
    """Delete every version of every piece of one day, or of all days (`day` None). the owner's, with
    the owner's credentials: the job's own are not supposed to be able to do this."""
    sv = survey(writer, hosts, now or datetime.now(UTC), history=True)
    out = {name: f"not reached: {err}" for name, err in sv.errors.items()}
    for d in [day] if day else sv.newest():
        for i, at in sv.days.get(d, {}).items():
            for name in at:
                try:
                    hosts[name].delete(writer.name(d, i))
                    done = "deleted"
                except Exception as exc:  # noqa: BLE001 - a locked bucket refuses until it expires
                    done = f"refused: {type(exc).__name__}: {exc}"[:200]
                out[f"{d} piece {i} at {name}"] = done
    return out


def writer_from_env() -> Writer:
    text = os.environ.get(WRITER_ENV, "")
    if not text:
        raise RuntimeError(f"set {WRITER_ENV}")
    return Writer.parse(text)
