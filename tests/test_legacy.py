"""The legacy plan's code (docs/legacy.md): stewards, the split recovery key, the bundle."""

from __future__ import annotations

import itertools
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError
from pyrage import x25519

from research_scout import legacy as lg
from research_scout import replicas as rp

ROOT = Path(__file__).parents[1]
NOW = datetime(2026, 12, 21, 3, 0, tzinfo=UTC)


def people(stewards: int = 3, agreed: str = "2026-12-21") -> list[dict[str, str]]:
    out = [{"github": f"steward-{i}", "role": "steward", "agreed": agreed} for i in range(stewards)]
    return out + [{"github": "the-trustee", "role": "trustee", "agreed": agreed}]


def ready(**over: Any) -> dict[str, Any]:
    identity = x25519.Identity.generate()
    base: dict[str, Any] = {
        "enabled": True,
        "people": people(),
        "recovery": {"recipient": str(identity.to_public()), "threshold": 3, "shares": 4},
    }
    return base | over


# ---- the config ------------------------------------------------------------------------------


def test_the_shipped_file_loads_and_is_off() -> None:
    cfg = lg.load_legacy_config(ROOT / "config" / "legacy.yaml")
    assert cfg.enabled is False
    assert cfg.vehicle == "undecided"
    assert cfg.people == []


def test_a_ready_file_loads() -> None:
    cfg = lg.LegacyConfig.model_validate(ready())
    assert cfg.problems() == []
    assert cfg.votes_needed("pause") == 1
    assert cfg.votes_needed("switch-off") == 2


@pytest.mark.parametrize(
    "over",
    [
        {"people": people(stewards=2)},  # even: a vote could tie
        {"people": people(stewards=6)},
        {"people": people()[:3]},  # no trustee
        {"people": people(agreed="")},  # not agreed in writing
        {"recovery": {"recipient": "", "threshold": 3, "shares": 4}},
        {"recovery": {"recipient": "age1x", "threshold": 2, "shares": 4}},  # not a majority
    ],
)
def test_it_cannot_be_turned_on_half_ready(over: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        lg.LegacyConfig.model_validate(ready(**over))
    # Off, the same file loads, and `check` lists what is missing.
    assert lg.LegacyConfig.model_validate(ready(**over) | {"enabled": False}).problems()


def test_the_handover_trigger_is_not_a_setting() -> None:
    # Being unreachable is not being dead: the absence alarm can never start the handover.
    with pytest.raises(ValidationError):
        lg.LegacyConfig.model_validate({"handover_trigger": "absence"})
    with pytest.raises(ValidationError):
        lg.LegacyConfig.model_validate({"persona_frozen_after_death": False})


def test_real_names_and_contacts_do_not_fit() -> None:
    with pytest.raises(ValidationError):
        lg.LegacyConfig.model_validate({"people": [{"github": "Jane Doe"}]})
    with pytest.raises(ValidationError):
        lg.LegacyConfig.model_validate({"people": [{"github": "jane@example.com"}]})
    with pytest.raises(ValidationError):
        lg.LegacyConfig.model_validate({"people": [{"github": "a"}, {"github": "A"}]})


@pytest.mark.skipif(not (ROOT / "config").exists(), reason="reads config/, which is private")
def test_the_file_has_no_field_for_the_avatar_to_resist_a_stop() -> None:
    """The plan's one hard line in code: nothing in the config can make the avatar keep itself
    running. Stopping stays the stewards' switch (STOP, docs/survival.md)."""
    fields = set(lg.LegacyConfig.model_fields)
    assert fields == {
        "enabled",
        "vehicle",
        "people",
        "recovery",
        "bundle",
        "handover_trigger",
        "persona_frozen_after_death",
    }
    text = (ROOT / "config" / "legacy.yaml").read_text()
    assert yaml.safe_load(text)["enabled"] is False


# ---- Shamir ----------------------------------------------------------------------------------


def test_any_k_shares_rebuild_the_secret() -> None:
    secret = b"AGE-SECRET-KEY-1" + bytes(range(256))
    shares = lg.split(secret, 3, 5)
    assert len(shares) == 5
    for subset in itertools.combinations(shares, 3):
        assert lg.combine(subset) == secret
    assert lg.combine(shares) == secret  # extra shares are fine


def test_fewer_than_k_shares_are_refused() -> None:
    shares = lg.split(b"secret", 3, 5)
    with pytest.raises(ValueError, match="needs 3"):
        lg.combine(shares[:2])
    with pytest.raises(ValueError, match="needs 3"):
        lg.combine([shares[0], shares[0], shares[1]])  # a duplicate is not a second share


def test_k_minus_one_shares_fit_every_secret() -> None:
    """Perfect secrecy, checked directly for one byte: for any 2 shares of a 3-of-n split, each
    of the 256 possible secret bytes has a polynomial through them."""
    shares = [lg.parse_share(s) for s in lg.split(b"\x42", 3, 5)[:2]]
    (_, x1, y1), (_, x2, y2) = shares
    reachable = set()
    for a1 in range(256):
        for a0 in range(256):
            # f(x) = a0 + a1 x + a2 x^2; solve a2 from share 1, test share 2.
            r1 = y1[0] ^ a0 ^ lg._mul(a1, x1)
            a2 = lg._div(r1, lg._mul(x1, x1))
            if a0 ^ lg._mul(a1, x2) ^ lg._mul(a2, lg._mul(x2, x2)) == y2[0]:
                reachable.add(a0)
    assert reachable == set(range(256))


def test_a_mistyped_share_is_caught() -> None:
    share = lg.split(b"secret", 2, 3)[0]
    bad = share[:-12] + ("0" if share[-12] != "0" else "1") + share[-11:]
    with pytest.raises(ValueError, match="checksum"):
        lg.parse_share(bad)
    with pytest.raises(ValueError, match="not an avatar"):
        lg.parse_share("hello")


def test_shares_of_different_splits_do_not_mix() -> None:
    a, b = lg.split(b"one", 2, 3), lg.split(b"two", 3, 3)
    with pytest.raises(ValueError, match="different splits"):
        lg.combine([a[0], b[1]])


def test_the_field_arithmetic() -> None:
    for a in range(1, 256):
        assert lg._mul(a, lg._div(1, a)) == 1
    assert lg._mul(0x57, 0x83) == 0xC1  # FIPS-197, section 4.2


def test_the_recovery_key_round_trips_and_is_checked(tmp_path: Path) -> None:
    identity = x25519.Identity.generate()
    cfg = lg.LegacyConfig.model_validate(ready())
    with pytest.raises(ValueError, match="not the recovery key"):
        lg.split_identity(str(identity), cfg)
    cfg = lg.LegacyConfig.model_validate(
        ready(recovery={"recipient": str(identity.to_public()), "threshold": 3, "shares": 4})
    )
    public, shares = lg.split_identity(str(identity), cfg)
    assert public == str(identity.to_public())
    assert lg.combine_identity(shares[1:], cfg) == str(identity)
    other = lg.split(str(x25519.Identity.generate()).encode(), 3, 4)
    with pytest.raises(ValueError, match="does not match"):
        lg.combine_identity(other, cfg)


# ---- the bundle ------------------------------------------------------------------------------


def library(tmp_path: Path) -> Path:
    path = tmp_path / "library.sqlite"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE items (id TEXT, title TEXT, blob BLOB)")
    db.execute("INSERT INTO items VALUES ('a', 'Memcomputing ☃', x'00ff')")
    db.execute("CREATE TABLE empty_one (x INTEGER)")
    db.commit()
    db.close()
    return path


def test_a_bundle_holds_open_formats_and_verifies(tmp_path: Path) -> None:
    persona = tmp_path / "persona.yaml"
    persona.write_text("voice: plain\n")
    data, manifest = lg.build_bundle(
        library(tmp_path), {"persona.yaml": persona, "gone.md": tmp_path / "gone.md"}, now=NOW
    )
    assert manifest["tables"] == {"empty_one": 0, "items": 1}
    assert manifest["missing"] == ["gone.md"]
    assert {"library.sqlite", "tables/items.jsonl", "persona.yaml"} <= set(manifest["files"])
    result = lg.verify_bundle(data)
    assert result["ok"] and result["integrity_check"] == "ok"


def test_a_tampered_bundle_fails(tmp_path: Path) -> None:
    import gzip
    import io
    import tarfile

    data, _ = lg.build_bundle(library(tmp_path), {}, now=NOW)
    raw = io.BytesIO(gzip.decompress(data))
    out = io.BytesIO()
    with tarfile.open(fileobj=raw) as src, tarfile.open(fileobj=out, mode="w") as dst:
        for m in src.getmembers():
            body = src.extractfile(m).read()  # type: ignore[union-attr]
            if m.name == "tables/items.jsonl":
                body = body.replace(b"Memcomputing", b"Mischief")
                m.size = len(body)
            dst.addfile(m, io.BytesIO(body))
    result = lg.verify_bundle(gzip.compress(out.getvalue()))
    assert not result["ok"] and result["bad"] == ["tables/items.jsonl"]


class Blobs:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def put(self, key: str, data: bytes) -> None:
        assert key not in self.objects
        self.objects[key] = data

    def list(self, prefix: str) -> list[str]:
        return [k for k in self.objects if k.startswith(prefix)]


def test_one_encrypted_bundle_per_period(tmp_path: Path) -> None:
    recovery = x25519.Identity.generate()
    owner = x25519.Identity.generate()
    cfg = lg.LegacyConfig.model_validate(
        ready(recovery={"recipient": str(recovery.to_public()), "threshold": 3, "shares": 4})
    )
    target = rp.ReplicaTarget(name="r2", endpoint="https://x", bucket="b")
    store = Blobs()
    lib = library(tmp_path)
    args = (cfg, [str(owner.to_public())], lib, {}, [(target, store)])
    assert lg.periodic_bundle(*args, now=NOW) == {"r2": "ok"}
    assert lg.periodic_bundle(*args, now=NOW.replace(day=30)) == {"r2": "present"}
    assert lg.periodic_bundle(*args, now=datetime(2027, 1, 2, tzinfo=UTC)) == {"r2": "ok"}
    assert sorted(store.objects) == [
        "avatar/legacy/2026-10.tar.gz.age",
        "avatar/legacy/2027-01.tar.gz.age",
    ]
    cipher = store.objects["avatar/legacy/2026-10.tar.gz.age"]
    for who in (recovery, owner):  # the stewards' rebuilt key, and the owner's own
        assert lg.verify_bundle(rp.decrypt(cipher, str(who)))["ok"]


def test_no_bundle_while_off(tmp_path: Path) -> None:
    target = rp.ReplicaTarget(name="r2", endpoint="https://x", bucket="b")
    store = Blobs()
    off = lg.LegacyConfig()
    assert lg.periodic_bundle(off, ["age1x"], library(tmp_path), {}, [(target, store)]) == {}
    assert store.objects == {}


def test_replicas_add_the_recovery_key_only_when_set() -> None:
    cfg = rp.ReplicaConfig(recipient="age1owner")
    assert cfg.recipients() == ["age1owner"]
    assert cfg.model_copy(update={"legacy_recipient": "age1rec"}).recipients() == [
        "age1owner",
        "age1rec",
    ]


def test_the_period_names() -> None:
    assert lg.period(NOW, 3) == "2026-10"
    assert lg.period(datetime(2027, 2, 1, tzinfo=UTC), 3) == "2027-01"
    assert lg.period(datetime(2027, 8, 1, tzinfo=UTC), 6) == "2027-07"
    assert lg.period(datetime(2027, 8, 1, tzinfo=UTC), 1) == "2027-08"
