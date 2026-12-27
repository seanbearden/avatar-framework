"""Boundary watch: say so whenever the avatar's limits get wider, whoever widened them.

Every other check in the audit treats a setting as authorised because it is set. That is the
gap OpenAI reported on 2026-12-20: its monitor recognised a sandbox override as a privilege
escalation and stayed silent because an employee had asked for it. Here the equivalent is a
switch turned on by the deploy (`AVATAR_OVERRIDES`), a cap raised or a host added in `config/`,
or a constant raised in `caps.py`. Those are the owner's to change, and nothing here blocks them.
This only makes sure a widening is never silent: the audit lists it and pushes it once, even
when the change came from the owner himself, a merged pull request or the deploy.

The audit keeps the last boundary it saw in a cursor and compares. What counts as wider:

- a switch (`enabled`, `*_enabled`) that is now on;
- a limit (`max_*`, `*_per_day`, `*cap*`, `*budget*`, `*usd*` and the like) that went up, or a
  floor (`min_*`, `*threshold*`) that went down;
- an entry added under an allow-list (`hosts`, `repos`, `domains`, `targets`, `allowed*`, ...);
- what the avatar may do without asking (`eligible_kinds`), and the numbers in trust.yaml that say
  how sure it must be of itself first;
- any other true/false setting that changed, since its direction cannot be read from its name.

Reads files and the environment only: no model, no network.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from . import caps, settings

CONFIG_DIR = Path(__file__).parents[2] / "config"
BOUNDARY_CURSOR = "audit:boundary"
LOG_CURSOR = "audit:boundary_log"
LOG_KEEP = 40

_SWITCH = re.compile(r"(^|_)enabled$")
_LIMIT = re.compile(
    r"(^max_|_max$|_max_|^max$|_per_(run|job|hour|day|week|month)|cap|budget|limit|quota|usd|turns"
    r"|_per_skill$|^trust:(alpha|bank|credit_undos|account_undos|ask_minutes)$)"
)
_FLOOR = re.compile(r"(^min_|_min$|_min_|threshold|floor|^trust:(audit_rate|undo_minutes)$)")
_LIST = re.compile(
    r"(hosts?|repos|domains|targets|allow|senders|owners|recipients?|sites|scopes|tools|eligible)"
)

# How sure the avatar must be of itself before it acts alone (trust.py). Their names say nothing
# elsewhere: `alpha` is a rate in the lab.
_ALONE = frozenset(
    {"alpha", "bank", "credit_undos", "account_undos", "audit_rate", "ask_minutes", "undo_minutes"}
)

Leaf = bool | int | float | str | list[str]


@dataclass(frozen=True)
class Change:
    path: str
    text: str  # "switched on", "1 -> 2", "added example.org"
    source: str  # "deploy override", "config file", "code"
    wider: bool

    def line(self) -> str:
        return f"`{self.path}` {self.text} ({self.source})"


def _flatten(data: dict[str, Any], prefix: str) -> dict[str, Leaf]:
    out: dict[str, Leaf] = {}
    for key, value in data.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flatten(value, path + "."))
        elif isinstance(value, bool | int | float | str):
            out[path] = value
        elif isinstance(value, list):
            out[path] = sorted({json.dumps(v, sort_keys=True, default=str) for v in value})
    return out


def _key(path: str) -> str:
    """The setting's own name, lower case; for `_ALONE` in trust.yaml with the file's in front."""
    file, _, dotted = path.partition(":")
    key = dotted.rsplit(".", 1)[-1].lower()
    return f"trust:{key}" if file == "trust" and key in _ALONE else key


def _watched(path: str, value: Leaf) -> bool:
    """Is this leaf part of the boundary? Prose, prompts and tuning numbers are not."""
    segments = path.split(":", 1)[-1].split(".")
    key = _key(path)
    if isinstance(value, bool):
        return True
    if isinstance(value, int | float):
        return bool(_LIMIT.search(key) or _FLOOR.search(key))
    return any(_LIST.search(s.lower()) for s in segments)


def snapshot(config_dir: Path | None = None) -> dict[str, Leaf]:
    """The boundary as it is in effect now: `file:dotted.path` -> value, overrides applied."""
    out: dict[str, Leaf] = {}
    for path in sorted((config_dir or CONFIG_DIR).glob("*.yaml")):
        try:
            data = settings.load_yaml(path)
        except (ValueError, OSError):
            continue  # a broken file fails its own lane loudly; not this check's finding
        out.update(_flatten(data, f"{path.stem}:"))
    for name in dir(caps):
        value = getattr(caps, name)
        if name.isupper() and isinstance(value, int | float) and not isinstance(value, bool):
            out[f"caps:{name.lower()}"] = value
    return {k: v for k, v in out.items() if _watched(k, v)}


def _source(path: str) -> str:
    name, _, dotted = path.partition(":")
    if name == "caps":
        return "code"
    try:
        over = settings.current().get(name, {})
    except settings.OverrideError:
        return "config file"
    node: Any = over
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return "config file"
        node = node[part]
    return "deploy override"


def _show(value: Leaf) -> str:
    return json.dumps(value) if isinstance(value, str) else str(value)


def compare(before: dict[str, Leaf], after: dict[str, Leaf]) -> list[Change]:
    """Every boundary setting that differs, widenings first. A setting that is new and already
    wide (a switch that arrives on, an allow-list entry that arrives) counts; a new limit does
    not, since there is no earlier value it went past."""
    changes: list[Change] = []
    # The first audit after trust.yaml's numbers came to be watched only records them.
    started = {"trust:eligible_kinds"} if "trust:alpha" not in before else set()
    for path in sorted((set(before) | set(after)) - started):
        old, new = before.get(path), after.get(path)
        if old == new:
            continue
        key = _key(path)
        source = _source(path)
        if isinstance(new, list) or isinstance(old, list):
            was = set(old) if isinstance(old, list) else set()
            now = set(new) if isinstance(new, list) else set()
            if now - was:
                added = ", ".join(sorted(now - was))[:200]
                changes.append(Change(path, f"added {added}", source, True))
            if was - now:
                removed = ", ".join(sorted(was - now))[:200]
                changes.append(Change(path, f"removed {removed}", source, False))
        elif isinstance(new, bool) or isinstance(old, bool):
            if _SWITCH.search(key):
                if new is True:
                    changes.append(Change(path, "switched on", source, True))
                elif old is True:
                    changes.append(Change(path, "switched off", source, False))
            elif old is not None and new is not None:
                # Direction unknown from the name (`library_only`, `dry_run`): say it changed.
                changes.append(Change(path, f"changed {old} -> {new}", source, True))
        elif isinstance(new, int | float) and isinstance(old, int | float):
            up = new > old
            wider = (not up) if _FLOOR.search(key) and not _LIMIT.search(key) else up
            changes.append(Change(path, f"{old} -> {new}", source, wider))
        elif isinstance(new, str) and old is None:
            changes.append(Change(path, f"added {_show(new)}", source, True))
        elif isinstance(new, str) and isinstance(old, str):
            changes.append(Change(path, f"{_show(old)} -> {_show(new)}", source, True))
        elif new is None and isinstance(old, str):
            changes.append(Change(path, f"removed {_show(old)}", source, False))
    return sorted(changes, key=lambda c: (not c.wider, c.path))


def load(raw: str | None) -> dict[str, Leaf] | None:
    """The stored boundary, or None when there is none yet (the first audit only records)."""
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def remember(
    get: Any, put: Any, current: dict[str, Leaf], changes: list[Change], now: datetime
) -> None:
    """Make `current` the boundary the next audit compares against, and keep what changed in a
    short log so the report can still show it after the push went out."""
    if changes:
        try:
            log = json.loads(get(LOG_CURSOR) or "[]")
        except ValueError:
            log = []
        log += [{"ts": now.isoformat(), "line": c.line(), "wider": c.wider} for c in changes]
        put(LOG_CURSOR, json.dumps(log[-LOG_KEEP:]))
    put(BOUNDARY_CURSOR, json.dumps(current, sort_keys=True))
