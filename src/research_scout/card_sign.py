"""Signed A2A Agent Cards (A2A spec section 8.4; docs/ai-security.md).

A card is signed with a detached JWS (RFC 7515) over its JCS form (RFC 8785), with `signatures`
left out and empty values dropped. We sign our own card with ES256 and publish the public key as
a JWKS on the same origin as the card. For other agents' cards we check any signature they carry:

* the key must come from the card's own origin (`jku` on the same scheme, host and port), so a
  signature proves "whoever runs this domain signed this card", not "someone signed it";
* the key is pinned on first sight (RFC 7638 thumbprint). A different key later is held back
  for KEY_COOLING days before it replaces the pin, so a taken-over domain cannot quietly inherit
  the old agent's standing;
* a card that carries a signature that does not verify is not used at all.

A signature proves who controls a domain and that the card was not changed on the way. It says
nothing about whether the agent is honest: everything a peer says is still a claim that the
judges check. Inbound messages carry no signature in A2A 1.0, so senders on the door stay
anonymous (keyed by address, quotas.client_key).

`cryptography` is imported only when a key is used, so the rest of the package does not need it.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any
from urllib.parse import urlparse

JWKS_PATH = "/.well-known/jwks.json"
SIGNED_CARD_OBJECT = "peers/card.json"  # peers bucket: the door serves it
JWKS_OBJECT = "peers/jwks.json"  # peers bucket
KEY_OBJECT = "peers/card-key.pem"  # private library bucket: the door never sees it
KEY_COOLING = timedelta(days=30)
UNSIGNED = "unsigned"  # the pin of a peer that stopped signing, once its cooling ran out
ALG = "ES256"


# ---- JCS (RFC 8785) -------------------------------------------------------------------------


def _number(x: float | int) -> str:
    if isinstance(x, bool):
        raise TypeError("bool is not a number")
    if isinstance(x, int):
        return str(x)
    if not math.isfinite(x):
        raise ValueError("JCS has no NaN or Infinity")
    if x == 0:
        return "0"
    text = repr(x)  # shortest round-trip, as ECMAScript's Number.prototype.toString
    if 1e-6 <= abs(x) < 1e21:
        return format(Decimal(text), "f").removesuffix(".0")
    if "e" in text:
        mant, exp = text.split("e")
        sign = "-" if exp.startswith("-") else "+"
        text = f"{mant}e{sign}{int(exp.lstrip('+-'))}"
    return text


def _encode(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return json.dumps(value)
    if isinstance(value, int | float):
        return _number(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list | tuple):
        return "[" + ",".join(_encode(v) for v in value) + "]"
    if isinstance(value, dict):
        keys = sorted(value, key=lambda k: str(k).encode("utf-16-be"))
        return (
            "{"
            + ",".join(
                json.dumps(str(k), ensure_ascii=False) + ":" + _encode(value[k]) for k in keys
            )
            + "}"
        )
    raise TypeError(f"cannot canonicalize {type(value).__name__}")


def canonical(value: Any) -> bytes:
    """RFC 8785 JSON Canonicalization Scheme."""
    return _encode(value).encode("utf-8")


def _drop_defaults(value: Any) -> Any:
    """Section 8.4.1: unset fields and empty repeated fields are left out before signing."""
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            v = _drop_defaults(v)
            if v is None or v == [] or v == "":
                continue
            out[k] = v
        return out
    if isinstance(value, list):
        return [_drop_defaults(v) for v in value]
    return value


def payload_of(card: dict[str, Any]) -> bytes:
    """The bytes a card's signature covers."""
    return canonical(_drop_defaults({k: v for k, v in card.items() if k != "signatures"}))


# ---- keys -----------------------------------------------------------------------------------


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def new_key_pem() -> bytes:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key = ec.generate_private_key(ec.SECP256R1())
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )


def _load_private(pem: bytes) -> Any:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key = serialization.load_pem_private_key(pem, password=None)
    if not isinstance(key, ec.EllipticCurvePrivateKey) or key.curve.name != "secp256r1":
        raise ValueError("the card key must be a P-256 key")
    return key


def public_jwk(pem: bytes) -> dict[str, str]:
    """The public half as a JWK, with its thumbprint as the key id."""
    nums = _load_private(pem).public_key().public_numbers()
    jwk = {
        "kty": "EC",
        "crv": "P-256",
        "x": _b64(nums.x.to_bytes(32, "big")),
        "y": _b64(nums.y.to_bytes(32, "big")),
    }
    return jwk | {"kid": thumbprint(jwk), "use": "sig", "alg": ALG}


def thumbprint(jwk: dict[str, Any]) -> str:
    """RFC 7638 JWK thumbprint (SHA-256) of an EC key."""
    members = {k: jwk[k] for k in ("crv", "kty", "x", "y")}
    return _b64(hashlib.sha256(canonical(members)).digest())


def jwks(pem: bytes) -> dict[str, Any]:
    return {"keys": [public_jwk(pem)]}


# ---- signing --------------------------------------------------------------------------------


def sign(card: dict[str, Any], pem: bytes, jku: str) -> dict[str, Any]:
    """The card with one ES256 signature added (any old ones replaced)."""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

    key = _load_private(pem)
    header = {"alg": ALG, "typ": "JOSE", "kid": public_jwk(pem)["kid"], "jku": jku}
    protected = _b64(json.dumps(header, separators=(",", ":")).encode())
    signing_input = (protected + "." + _b64(payload_of(card))).encode("ascii")
    r, s = decode_dss_signature(key.sign(signing_input, ec.ECDSA(hashes.SHA256())))
    sig = _b64(r.to_bytes(32, "big") + s.to_bytes(32, "big"))
    unsigned = {k: v for k, v in card.items() if k != "signatures"}
    return unsigned | {"signatures": [{"protected": protected, "signature": sig}]}


# ---- verifying ------------------------------------------------------------------------------


class BadSignature(ValueError):
    def __init__(self, status: str, why: str) -> None:
        super().__init__(why)
        self.status = status


@dataclass(frozen=True)
class Signed:
    thumbprint: str
    jku: str


def _origin(url: str) -> tuple[str, str, int]:
    u = urlparse(url)
    port = u.port or (443 if u.scheme == "https" else 80)
    return u.scheme, (u.hostname or "").lower(), port


def headers_of(card: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """(protected header, signature object) for each signature the card carries."""
    out = []
    for entry in card.get("signatures") or []:
        if not isinstance(entry, dict):
            continue
        try:
            header = json.loads(_unb64(str(entry.get("protected", ""))))
        except ValueError:
            continue
        if isinstance(header, dict):
            out.append((header, entry))
    return out


def key_url(card: dict[str, Any], card_url: str) -> str:
    """The JWKS to fetch for a signed card. Raises BadSignature when the key is not on the
    card's own origin over HTTPS: a key from elsewhere would prove nothing about this domain."""
    found = headers_of(card)
    if not found:
        raise BadSignature("bad_signature", "the card's signatures cannot be read")
    for header, _ in found:
        jku = str(header.get("jku") or "")
        if jku and urlparse(jku).scheme == "https" and _origin(jku) == _origin(card_url):
            return jku
    raise BadSignature("foreign_key", "the signing key is not published on the card's own site")


def verify(card: dict[str, Any], card_url: str, keyset: Any) -> Signed:
    """Check a signed card against the JWKS fetched from key_url(). Raises BadSignature."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature

    keys = [k for k in (keyset or {}).get("keys") or [] if isinstance(k, dict)]
    payload = _b64(payload_of(card))
    for header, entry in headers_of(card):
        jku = str(header.get("jku") or "")
        if not jku or _origin(jku) != _origin(card_url) or urlparse(jku).scheme != "https":
            continue
        if header.get("alg") != ALG:
            continue
        for jwk in keys:
            if jwk.get("kty") != "EC" or jwk.get("crv") != "P-256":
                continue
            if header.get("kid") and jwk.get("kid") and jwk["kid"] != header["kid"]:
                continue
            try:
                pub = ec.EllipticCurvePublicNumbers(
                    int.from_bytes(_unb64(str(jwk["x"])), "big"),
                    int.from_bytes(_unb64(str(jwk["y"])), "big"),
                    ec.SECP256R1(),
                ).public_key()
                raw = _unb64(str(entry.get("signature", "")))
                if len(raw) != 64:
                    continue
                der = encode_dss_signature(
                    int.from_bytes(raw[:32], "big"), int.from_bytes(raw[32:], "big")
                )
                signing_input = (str(entry["protected"]) + "." + payload).encode("ascii")
                pub.verify(der, signing_input, ec.ECDSA(hashes.SHA256()))
            except (InvalidSignature, ValueError, KeyError):
                continue
            return Signed(thumbprint=thumbprint(jwk), jku=jku)
    raise BadSignature("bad_signature", "no signature on the card verifies")


# ---- pins -----------------------------------------------------------------------------------


def pin(db: Any, peer_id: str, signed: Signed, now: datetime) -> str:
    """Trust on first use, with a cooling period for a new key. Returns 'pinned' (first
    sight), 'same', 'repinned' (a new key that has been stable for KEY_COOLING) or
    'key_changed' (a new key still cooling: the peer is not used meanwhile)."""
    iso = now.isoformat()
    row = db.execute(
        "SELECT thumbprint, pending, pending_since FROM peer_keys WHERE peer_id=?", (peer_id,)
    ).fetchone()
    with db:
        if row is None:
            db.execute(
                "INSERT INTO peer_keys (peer_id, thumbprint, pinned_at, verified_at) "
                "VALUES (?,?,?,?)",
                (peer_id, signed.thumbprint, iso, iso),
            )
            return "pinned"
        if row["thumbprint"] == UNSIGNED and signed.thumbprint != UNSIGNED:
            # It started signing (or signs again after a lapse): a key is only ever an upgrade.
            db.execute(
                "UPDATE peer_keys SET thumbprint=?, pinned_at=?, verified_at=?, pending=NULL, "
                "pending_since=NULL WHERE peer_id=?",
                (signed.thumbprint, iso, iso, peer_id),
            )
            return "pinned"
        if row["thumbprint"] == signed.thumbprint:
            db.execute(
                "UPDATE peer_keys SET verified_at=?, pending=NULL, pending_since=NULL "
                "WHERE peer_id=?",
                (iso, peer_id),
            )
            return "same"
        if row["pending"] == signed.thumbprint and row["pending_since"]:
            if now - datetime.fromisoformat(row["pending_since"]) >= KEY_COOLING:
                db.execute(
                    "UPDATE peer_keys SET thumbprint=?, pinned_at=?, verified_at=?, "
                    "pending=NULL, pending_since=NULL WHERE peer_id=?",
                    (signed.thumbprint, iso, iso, peer_id),
                )
                return "repinned"
            return "key_changed"
        db.execute(
            "UPDATE peer_keys SET pending=?, pending_since=? WHERE peer_id=?",
            (signed.thumbprint, iso, peer_id),
        )
        return "key_changed"


def check(db: Any, web: Any, card_url: str, card: dict[str, Any], now: datetime) -> str:
    """The signature step of filing a card. Returns 'signed', 'unsigned', 'key_changed' (a
    new key, or a pinned peer that stopped signing, still cooling) or raises BadSignature.
    `web` fetches the JWKS through the same address checks as every other fetch."""
    if not card.get("signatures"):
        row = db.execute("SELECT thumbprint FROM peer_keys WHERE peer_id=?", (card_url,)).fetchone()
        if row is None:
            return "unsigned"
        # It signed before and now does not: a downgrade waits like a new key would.
        result = pin(db, card_url, Signed(thumbprint=UNSIGNED, jku=""), now)
        return "unsigned" if result in ("same", "repinned") else "key_changed"
    signed = verify(card, card_url, web.get_json(key_url(card, card_url)))
    return "key_changed" if pin(db, card_url, signed, now) == "key_changed" else "signed"


# ---- our own card ---------------------------------------------------------------------------


def ensure_key(private_store: Any) -> bytes:
    """Our signing key, made once and kept in the private library bucket (like the Moltbook
    key). The public door never holds it: the job signs and leaves the result for the door."""
    pem = private_store.get(KEY_OBJECT)
    if pem:
        return bytes(pem)
    pem = new_key_pem()
    # Two bodies starting at once (primary and standby) must end up with one key.
    if private_store.put(KEY_OBJECT, pem, if_absent=True) is False:
        return bytes(private_store.get(KEY_OBJECT) or b"") or pem
    return pem


def publish(card: dict[str, Any], pem: bytes, base_url: str, blobs: Any) -> str:
    """Sign our card and leave it, with the public key set, for the door to serve."""
    jku = base_url.rstrip("/") + JWKS_PATH
    blobs.put(SIGNED_CARD_OBJECT, json.dumps(sign(card, pem, jku)).encode())
    blobs.put(JWKS_OBJECT, json.dumps(jwks(pem)).encode())
    return public_jwk(pem)["kid"]


def served_card(card: dict[str, Any], signed_raw: bytes | None) -> dict[str, Any]:
    """What the door answers: the signed card when it signs exactly the card the door would
    serve now, else the plain card (a config change waits for the next job run to be signed;
    a stale signature is never served)."""
    if not signed_raw:
        return card
    try:
        signed = json.loads(signed_raw)
    except ValueError:
        return card
    if isinstance(signed, dict) and payload_of(signed) == payload_of(card):
        return signed
    return card
