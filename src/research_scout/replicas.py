"""Encrypted copies of the library outside Google: the private half of the memory layer.

The library in the GCS bucket stays the system of record. After each saved run, the exact file
that was uploaded is encrypted and copied to one or more S3-compatible stores at other
companies (Cloudflare R2 and Backblaze B2 on their free tiers). See docs/memory-layer.md.

* **Encryption is to a public key.** The file is encrypted with `age` (https://age-encryption.org)
  to a recipient (`age1...`) named in config/memory.yaml. The job never holds the private key,
  so a stolen job credential or a leaked replica bucket reveals nothing. the owner keeps the
  identity (`AGE-SECRET-KEY-...`) off the cloud; `research-scout memory keygen` makes the pair
  on his machine. A replica can be decrypted with the standard `age` tool as well as with
  `research-scout memory verify`.
* **Never in the way.** A replica that fails is reported and counted; it never fails the run.
* **Nothing is overwritten or deleted.** Every copy has a new name (time and library
  generation), and nothing here deletes. A Backblaze key can be issued without delete rights.
* **A manifest per copy** (plaintext JSON: generation, SHA-256 of the plaintext, size, time,
  run) so the cloud side can check presence, size and age without the key. Only the full drill
  on the owner's machine (`memory verify --identity`) can prove a copy decrypts into a sound library.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import sqlite3
import stat
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from .settings import SECTIONS, load_yaml, validated


class ReplicaTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,30}$")
    endpoint: str  # e.g. https://<account>.r2.cloudflarestorage.com
    bucket: str
    region: str = "auto"
    prefix: str = "avatar/"
    # "keys": an access key pair from the environment (R2, B2). "gcp-oidc": no stored key; the
    # job's Google identity is exchanged for short-lived AWS credentials on `role_arn`
    # (docs/survival.md, "Second cloud").
    auth: Literal["keys", "gcp-oidc"] = "keys"
    role_arn: str = ""
    # When this target was turned on (ISO 8601, set by the deploy). Until a scout run has
    # finished after it, "no copies yet" is expected and the doctor reports it as a note.
    since: str = ""


class ReplicaConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    recipient: str = ""  # the owner's age public key, age1...; may be empty
    # The AWS body's age public key. Its private half is only in AWS Secrets Manager, so a copy
    # can be restored when all of Google Cloud is gone, and never by anything inside it.
    body_recipient: str = ""
    # The legacy recovery key (docs/legacy.md), split among the stewards. Set from
    # config/legacy.yaml when legacy is on, not in this file.
    legacy_recipient: str = ""
    targets: list[ReplicaTarget] = Field(default_factory=list)
    max_age_days: float = Field(default=3.0, gt=0)

    def recipients(self) -> list[str]:
        return [r for r in (self.recipient, self.body_recipient, self.legacy_recipient) if r]


def load_replica_config(path: Path) -> ReplicaConfig:
    return validated(
        ReplicaConfig, load_yaml(path), path, section="replicas", sections=SECTIONS["memory"]
    )


class BlobStore(Protocol):
    name: str

    def put(self, key: str, data: bytes) -> None: ...

    def get(self, key: str) -> bytes: ...

    def size(self, key: str) -> int: ...

    def list(self, prefix: str) -> list[str]:
        """Keys under prefix, sorted."""


def s3_credentials(target: ReplicaTarget) -> dict[str, str]:
    """boto3 client arguments for a target: keys from the environment, or a Google sign-in."""
    if target.auth == "gcp-oidc":
        return gcp_to_aws(target.role_arn, target.region)
    env = f"AVATAR_REPLICA_{target.name.upper()}"
    key_id, secret = os.environ.get(f"{env}_KEY_ID"), os.environ.get(f"{env}_SECRET")
    if not key_id or not secret:
        raise RuntimeError(f"set {env}_KEY_ID and {env}_SECRET")
    return {"aws_access_key_id": key_id, "aws_secret_access_key": secret}


class S3Store:
    """An S3-compatible bucket. Credentials come from the environment, never from a file in git:
    AVATAR_REPLICA_<NAME>_KEY_ID and AVATAR_REPLICA_<NAME>_SECRET."""

    def __init__(self, target: ReplicaTarget, client: Any = None) -> None:
        self.name, self.bucket = target.name, target.bucket
        if client is not None:
            self._s3 = client
            return
        import boto3  # optional dependency: pip install avatar[memory]

        creds = s3_credentials(target)
        self._s3 = boto3.client(
            "s3",
            endpoint_url=target.endpoint,
            region_name=target.region,
            config=_aws_config(),
            **creds,
        )

    def put(self, key: str, data: bytes) -> None:
        self._s3.put_object(Bucket=self.bucket, Key=key, Body=data)

    def get(self, key: str) -> bytes:
        return bytes(self._s3.get_object(Bucket=self.bucket, Key=key)["Body"].read())

    def size(self, key: str) -> int:
        return int(self._s3.head_object(Bucket=self.bucket, Key=key)["ContentLength"])

    def list(self, prefix: str) -> list[str]:
        keys: list[str] = []
        token: str | None = None
        while True:
            kw: dict[str, Any] = {"Bucket": self.bucket, "Prefix": prefix}
            if token:
                kw["ContinuationToken"] = token
            resp = self._s3.list_objects_v2(**kw)
            keys += [o["Key"] for o in resp.get("Contents", [])]
            if not resp.get("IsTruncated"):
                return sorted(keys)
            token = resp.get("NextContinuationToken")


GCP_AUDIENCE = "avatar-aws"  # must match infra/aws: accounts.google.com:oaud


# Short timeouts: botocore's default is 60 s to connect, retried, which let one unreachable STS
# endpoint eat a whole 300 s job (2026-12-20). A copy that misses one run is taken by the next.
def _aws_config() -> Any:
    from botocore.config import Config  # type: ignore[import-untyped]

    return Config(
        connect_timeout=10, read_timeout=30, retries={"max_attempts": 3, "mode": "standard"}
    )


GLOBAL_STS = "https://sts.amazonaws.com"


def gcp_to_aws(role_arn: str, region: str, *, client_factory: Any = None) -> dict[str, str]:
    """Short-lived AWS credentials for this Google identity, with no stored key: the metadata
    server signs an ID token for GCP_AUDIENCE, and AWS STS trusts it for exactly one role, on
    the condition that its subject is this job's service account (infra/aws/main.tf).

    The regional STS endpoint first; if it cannot be reached, the global one, which is a
    different front door to the same service (its credentials work in every default region)."""
    import google.auth.transport.requests
    from botocore.exceptions import (  # type: ignore[import-untyped]
        ConnectTimeoutError,
        EndpointConnectionError,
    )
    from google.oauth2 import id_token

    if not role_arn:
        raise RuntimeError("gcp-oidc needs role_arn")
    if client_factory is None:
        import boto3

        def client_factory(**kw: Any) -> Any:
            return boto3.client("sts", config=_aws_config(), **kw)

    token = id_token.fetch_id_token(google.auth.transport.requests.Request(), GCP_AUDIENCE)
    errors: list[str] = []
    for kw in ({"region_name": region}, {"region_name": "us-east-1", "endpoint_url": GLOBAL_STS}):
        try:
            c = client_factory(**kw).assume_role_with_web_identity(
                RoleArn=role_arn, RoleSessionName="avatar-replica", WebIdentityToken=token
            )["Credentials"]
        except (ConnectTimeoutError, EndpointConnectionError) as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
            continue
        return {
            "aws_access_key_id": c["AccessKeyId"],
            "aws_secret_access_key": c["SecretAccessKey"],
            "aws_session_token": c["SessionToken"],
        }
    raise ConnectionError("no STS endpoint reachable: " + "; ".join(errors))


def make_stores(cfg: ReplicaConfig) -> tuple[list[tuple[ReplicaTarget, BlobStore]], dict[str, str]]:
    """Stores that could be built, and why the others could not."""
    stores: list[tuple[ReplicaTarget, BlobStore]] = []
    errors: dict[str, str] = {}
    for t in cfg.targets:
        try:
            stores.append((t, S3Store(t)))
        except Exception as exc:  # noqa: BLE001 - reported, never fatal
            errors[t.name] = f"{type(exc).__name__}: {exc}"[:300]
    return stores, errors


# ---- encryption ---------------------------------------------------------------------------


def encrypt(data: bytes, recipient: str | list[str]) -> bytes:
    """Encrypt once to every recipient: any one of their identities can decrypt."""
    import pyrage

    names = [recipient] if isinstance(recipient, str) else recipient
    return bytes(pyrage.encrypt(data, [pyrage.x25519.Recipient.from_str(r) for r in names]))


def public_of(identity: str) -> str:
    from pyrage import x25519

    return str(x25519.Identity.from_str(identity).to_public())


def decrypt(data: bytes, identity: str) -> bytes:
    import pyrage

    return bytes(pyrage.decrypt(data, [pyrage.x25519.Identity.from_str(identity)]))


def keygen(identity_path: Path) -> str:
    """Make a key pair on this machine. Writes the identity (private) with owner-only
    permissions, refuses to overwrite, and returns the recipient (public) for the config."""
    from pyrage import x25519

    if identity_path.exists():
        raise FileExistsError(f"{identity_path} exists; not overwriting a key")
    ident = x25519.Identity.generate()
    recipient = str(ident.to_public())
    identity_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(identity_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, stat.S_IRUSR | stat.S_IWUSR)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(f"# avatar library key, made {datetime.now(UTC):%Y-%m-%d}\n")
        fh.write(f"# public key: {recipient}\n{ident}\n")
    return recipient


def read_identity(path: Path) -> str:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("AGE-SECRET-KEY-"):
            return line.strip()
    raise ValueError(f"no AGE-SECRET-KEY line in {path}")


# ---- replicate, status, verify ------------------------------------------------------------


def _stamp(now: datetime) -> str:
    return now.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")


def latest_manifest(store: BlobStore, prefix: str) -> dict[str, Any] | None:
    keys = [k for k in store.list(prefix + "manifests/") if k.endswith(".json")]
    if not keys:
        return None
    out: dict[str, Any] = json.loads(store.get(keys[-1]))
    out["_key"] = keys[-1]
    return out


def _there(store: BlobStore, manifest: dict[str, Any]) -> bool:
    """Is the manifest's object still there, at its size? If not, a new copy is due."""
    try:
        return bool(store.size(manifest["object"]) == manifest["encrypted_size"])
    except Exception:  # noqa: BLE001
        return False


def replicate(
    cfg: ReplicaConfig,
    library_path: Path,
    *,
    generation: int,
    run_id: str,
    stores: list[tuple[ReplicaTarget, BlobStore]],
    now: datetime | None = None,
) -> dict[str, str]:
    """Encrypt the library once and copy it to every store. Per store: `ok`, `unchanged`
    (the newest copy has these bytes for the same recipients) or the error. Never raises."""
    if not cfg.enabled:
        return {}
    recipients = cfg.recipients()
    if not recipients or not all(r.startswith("age1") for r in recipients):
        return {
            "config": "replicas need an age public key (age1...) in recipient or body_recipient"
        }
    now = now or datetime.now(UTC)
    try:
        plain = library_path.read_bytes()
    except OSError as exc:
        return {target.name: f"{type(exc).__name__}: {exc}"[:300] for target, _ in stores}
    sha = hashlib.sha256(plain).hexdigest()
    try:
        cipher = encrypt(plain, recipients)
    except Exception as exc:  # noqa: BLE001
        return {"encrypt": f"{type(exc).__name__}: {exc}"[:300]}
    size = len(plain)
    del plain  # the library twice over is enough to hold while it is sent
    # Readers sort keys. Keep the old seconds prefix and sort after legacy "-g" names.
    stamp = f"{_stamp(now)}-t{now.microsecond:06d}"
    suffix = secrets.token_hex(12)
    recipient_hash = hashlib.sha256("\n".join(sorted(set(recipients))).encode()).hexdigest()
    manifest = {
        "generation": generation,
        "recipients_sha256": recipient_hash,
        "sha256": sha,
        "size": size,
        "encrypted_size": len(cipher),
        "encrypted_sha256": hashlib.sha256(cipher).hexdigest(),
        "created": now.astimezone(UTC).isoformat(),
        "run_id": run_id,
        "object": None,
        "format": "age-x25519/sqlite",
    }
    out: dict[str, str] = {}
    for target, store in stores:
        try:
            last = latest_manifest(store, target.prefix)
            if (
                last is not None
                and last.get("sha256") == sha
                and last.get("recipients_sha256") == recipient_hash
                and _there(store, last)
            ):
                out[target.name] = "unchanged"
                continue
            sequence = 0
            if last and last.get("created") == manifest["created"]:
                sequence = last.get("sequence", 0) + 1
            name = f"{stamp}-{sequence:08d}-g{generation:020d}-{suffix}"
            obj = f"{target.prefix}library/{name}.sqlite.age"
            # Data first, manifest second: a manifest never points at a missing object.
            store.put(obj, cipher)
            store.put(
                f"{target.prefix}manifests/{name}.json",
                json.dumps(
                    manifest | {"object": obj, "sequence": sequence}, sort_keys=True
                ).encode(),
            )
            out[target.name] = "ok"
        except Exception as exc:  # noqa: BLE001 - a replica must never fail the run
            out[target.name] = f"{type(exc).__name__}: {exc}"[:300]
    return out


@dataclass(frozen=True)
class ReplicaStatus:
    target: str
    newest: str | None
    age_days: float | None
    generation: int | None
    stale: bool
    detail: str


def status(
    cfg: ReplicaConfig,
    stores: list[tuple[ReplicaTarget, BlobStore]],
    *,
    now: datetime | None = None,
) -> list[ReplicaStatus]:
    """Cloud-side check, no key needed: does each store have a recent copy whose object exists
    at the size its manifest says?"""
    now = now or datetime.now(UTC)
    out: list[ReplicaStatus] = []
    for target, store in stores:
        try:
            m = latest_manifest(store, target.prefix)
            if m is None:
                out.append(ReplicaStatus(target.name, None, None, None, True, "no copies yet"))
                continue
            age = (now - datetime.fromisoformat(m["created"])).total_seconds() / 86400
            ok_size = store.size(m["object"]) == m["encrypted_size"]
            stale = age > cfg.max_age_days or not ok_size
            detail = "size matches manifest" if ok_size else "object size differs from manifest"
            out.append(ReplicaStatus(target.name, m["object"], age, m["generation"], stale, detail))
        except Exception as exc:  # noqa: BLE001
            out.append(
                ReplicaStatus(target.name, None, None, None, True, f"{type(exc).__name__}: {exc}")
            )
    return out


def restore(store: BlobStore, prefix: str, identity: str, dest: Path) -> dict[str, Any]:
    """Newest copy -> decrypt -> SHA-256 against its manifest -> SQLite integrity -> `dest`.
    How a body outside Google gets its memory back. Raises rather than restore anything doubtful."""
    m = latest_manifest(store, prefix)
    if m is None:
        raise RuntimeError("no copies to restore from")
    result = {k: m[k] for k in ("generation", "created", "sha256", "_key")}
    plain = decrypt(store.get(m["object"]), identity)
    if hashlib.sha256(plain).hexdigest() != m["sha256"]:
        raise RuntimeError("SHA-256 differs from the manifest")
    if not plain:
        raise RuntimeError("the library is empty")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        tmp = Path(folder) / "library.sqlite"
        tmp.write_bytes(plain)
        db = sqlite3.connect(str(tmp))
        try:
            check = db.execute("PRAGMA integrity_check").fetchone()[0]
        finally:
            db.close()
        if check != "ok":
            raise RuntimeError(f"integrity_check said {check}")
        tmp.replace(dest)
    return result


def _why_unreadable(cipher: bytes, manifest: dict[str, Any]) -> str:
    """What is wrong with a copy that does not decrypt."""
    size, sha = manifest.get("encrypted_size"), manifest.get("encrypted_sha256")
    if not cipher:
        return "the copy is empty"
    if size is not None and len(cipher) < size:
        return f"the copy is truncated: {len(cipher)} of {size} bytes"
    if (size is not None and len(cipher) != size) or (
        sha and hashlib.sha256(cipher).hexdigest() != sha
    ):
        return "the copy was altered: these are not the bytes that were uploaded"
    if sha:
        return "the copy is as uploaded, but not encrypted to this key"
    return "the copy was altered, or is not encrypted to this key"  # an older manifest


def verify(store: BlobStore, target: ReplicaTarget, identity: str) -> dict[str, Any]:
    """The full drill: newest copy -> decrypt -> SHA-256 -> SQLite integrity check -> counts.
    Needs the private key, so it runs on the owner's machine."""
    from .library import LEGACY, MIGRATIONS

    m = latest_manifest(store, target.prefix)
    if m is None:
        raise RuntimeError(f"{target.name}: no copies")
    cipher = store.get(m["object"])
    public_of(identity)  # a bad identity is the key's fault, not the copy's
    try:
        plain = decrypt(cipher, identity)
    except Exception as exc:
        raise RuntimeError(
            f"{target.name}: {_why_unreadable(cipher, m)} ({type(exc).__name__}: {exc})"
        ) from exc
    sha = hashlib.sha256(plain).hexdigest()
    if sha != m["sha256"]:
        raise RuntimeError(f"{target.name}: SHA-256 differs from the manifest")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "library.sqlite"
        path.write_bytes(plain)
        db = sqlite3.connect(str(path))
        try:
            check = db.execute("PRAGMA integrity_check").fetchone()[0]
            items = db.execute("SELECT COUNT(*) FROM items").fetchone()[0]
            runs = db.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
            applied = set()
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='schema_migrations'").fetchone():
                applied = {r[0] for r in db.execute("SELECT name FROM schema_migrations")}
        except sqlite3.DatabaseError as exc:
            raise RuntimeError(f"{target.name}: not a sound library: {exc}") from exc
        finally:
            db.close()
    if check != "ok":
        raise RuntimeError(f"{target.name}: integrity_check said {check}")
    if newer := sorted(applied - {name for name, _ in MIGRATIONS} - set(LEGACY)):
        raise RuntimeError(
            f"{target.name}: the copy has a newer schema than this code ({', '.join(newer)}); "
            "update research-scout and verify again"
        )
    return {
        "target": target.name,
        "object": m["object"],
        "generation": m["generation"],
        "created": m["created"],
        "items": items,
        "runs": runs,
    }
