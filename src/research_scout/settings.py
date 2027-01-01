"""Read a config file, with the deploy's switches layered on top.

The config files in `config/` are baked into the image and stay the defaults: every lane is off
there until it is switched on. The deploy (`deploy/bootstrap.py`) switches lanes on without a
new image or a pull request by setting one environment variable on every container:

    AVATAR_OVERRIDES='{"delivery": {"enabled": true, "channel": "ntfy"},
                       "memory": {"notebook": {"enabled": true, "handle": "x.bsky.social"}}}'

Keys are config file names without `.yaml`. Only the settings in ALLOWED can be layered: the
switches, and values that exist only once something is deployed (a URL, a handle, a public
key). Everything that shapes behaviour (budgets, caps, prompts, topics, the interest file)
stays in the files, where a change is a reviewed pull request. An override outside the list,
or one that is not valid JSON, is an error, so a typo stops every job instead of silently
leaving a lane off.
"""

from __future__ import annotations

import copy
import json
import os
from collections.abc import Callable, Collection
from pathlib import Path
from typing import IO, Any, TypeVar

import yaml
from pydantic import BaseModel, ValidationError

ENV = "AVATAR_OVERRIDES"
M = TypeVar("M", bound=BaseModel)

# libyaml's safe loader reads the same files about ten times faster; a PyYAML built without
# libyaml has only the plain one.
_LOADER: Any = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

# file name -> dotted paths that may be overridden
ALLOWED: dict[str, frozenset[str]] = {
    "models": frozenset(
        {"triage.enabled", "triage.provider", "vetting.enabled", "vetting.provider"}
    ),
    "delivery": frozenset({"enabled", "channel"}),
    "arena": frozenset({"enabled"}),
    "memory": frozenset(
        {
            "replicas.enabled",
            "replicas.recipient",
            "replicas.body_recipient",
            "replicas.targets",
            "buried.enabled",
            "buried.recipient",
            "buried.verify_key",
            "buried.hosts",
            "notebook.enabled",
            "notebook.handle",
        }
    ),
    "peers": frozenset(
        {
            "peers.enabled",
            "peers.public_url",
            "peers.moltbook.enabled",
            "peers.moltbook.bond.enabled",
            "peers.moltbook.talk.enabled",
            "peers.moltbook.join.enabled",
        }
    ),
    "audience": frozenset({"enabled", "talk.enabled", "asks.enabled"}),
    "interview": frozenset({"enabled", "draft.enabled", "public_url"}),
    "coach": frozenset({"enabled", "public_url"}),
    "scrolling": frozenset({"enabled", "public_url"}),
    "health": frozenset({"enabled"}),
    "hardware": frozenset({"enabled", "public_url"}),
    "hardware_watch": frozenset({"enabled"}),
    "bills": frozenset({"enabled"}),
    "box": frozenset({"enabled", "public_url"}),
    "reader": frozenset({"enabled", "public_url"}),
    "netwatch": frozenset({"enabled"}),
    "display": frozenset({"enabled"}),
    "speaker": frozenset({"enabled"}),
    "timesaver": frozenset({"enabled", "public_url"}),
    "presence": frozenset({"enabled", "public_url"}),
    "vision": frozenset({"enabled"}),
    "workshop": frozenset({"workshop.enabled"}),
    "funding": frozenset({"enabled"}),
    "education": frozenset({"enabled"}),
    "community": frozenset({"enabled"}),
    "coauthors": frozenset({"enabled"}),
    "contests": frozenset({"enabled"}),
    "charts": frozenset({"enabled"}),
    "stocks": frozenset({"enabled"}),
    "lab": frozenset({"enabled"}),
    "threatwatch": frozenset({"enabled"}),
    "home": frozenset({"home.enabled"}),
    "chat": frozenset({"enabled"}),
    "phone": frozenset({"enabled", "screen_enabled", "dnc_registered_on", "talk_engine"}),
    "car": frozenset({"enabled"}),
    "mail": frozenset({"enabled"}),
    "guardian": frozenset({"enabled"}),
    "dev": frozenset({"enabled"}),
    "ideas": frozenset({"enabled"}),
    "linkedin": frozenset({"enabled"}),
    "earner": frozenset({"enabled"}),
    "youtube": frozenset({"enabled"}),
    "review": frozenset({"enabled"}),
    "follow": frozenset({"enabled"}),
    "expedition": frozenset({"enabled"}),
    "skills": frozenset({"run.enabled", "build.enabled", "build.model.provider"}),
}


class OverrideError(ValueError):
    pass


def _leaves(data: dict[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    """Dotted path of every leaf. A list is a leaf (replicas.targets is replaced whole)."""
    out: list[tuple[str, Any]] = []
    for key, value in data.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            out += _leaves(value, path + ".")
        else:
            out.append((path, value))
    return out


def parse(raw: str | None) -> dict[str, dict[str, Any]]:
    """The overrides in `raw` (the env var's value), checked against ALLOWED."""
    if not raw or not raw.strip():
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise OverrideError(f"{ENV} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise OverrideError(f"{ENV} must be a JSON object keyed by config file name")
    for name, section in data.items():
        if name not in ALLOWED:
            raise OverrideError(f"{ENV}: no config file {name!r} can be overridden")
        if not isinstance(section, dict):
            raise OverrideError(f"{ENV}: {name} must be an object")
        for path, _ in _leaves(section):
            if path not in ALLOWED[name]:
                raise OverrideError(
                    f"{ENV}: {name}.{path} cannot be overridden; change config/{name}.yaml"
                )
    return data


def current() -> dict[str, dict[str, Any]]:
    return parse(os.environ.get(ENV))


def merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """`over` laid on `base`; nested objects merge, anything else replaces."""
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def read_yaml(text: str | IO[str]) -> Any:
    """`yaml.safe_load`, through libyaml where it is there."""
    return yaml.load(text, Loader=_LOADER)  # noqa: S506 - a safe loader


def load_yaml(path: Path) -> dict[str, Any]:
    """The YAML file at `path` (empty if missing), with its overrides applied."""
    data: Any = {}
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            data = read_yaml(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must hold a mapping")
    over = current().get(path.stem)
    return merge(data, over) if over else data


class UnknownSetting(ValueError):
    """Keys in a config file that no setting reads. Ignored, a misspelling (`enabeld: false`)
    would leave the default in force without a word, so it is refused like a bad value."""

    def __init__(self, path: Path | str, keys: list[str]) -> None:
        self.path = Path(path)
        self.keys = keys
        try:
            over = {p for p, _ in _leaves(current().get(self.path.stem) or {})}
        except OverrideError:
            over = set()
        named = [
            f"{k} (from {ENV})" if any(p == k or p.startswith(k + ".") for p in over) else k
            for k in keys
        ]
        super().__init__(
            f"{self.path}: unknown setting {', '.join(named)}; nothing reads it (misspelled?)"
        )


# file name -> its sections, for the files that several loaders each read one part of
SECTIONS: dict[str, frozenset[str]] = {
    "memory": frozenset({"replicas", "buried", "notebook"}),
    "skills": frozenset({"run", "build", "automerge"}),
    "peers": frozenset({"peers"}),
    "home": frozenset({"home"}),
    "workshop": frozenset({"workshop"}),
}


def _dotted(loc: tuple[int | str, ...]) -> str:
    out = ""
    for part in loc:
        out += f"[{part}]" if isinstance(part, int) else (f".{part}" if out else str(part))
    return out


def _drop(data: Any, loc: tuple[int | str, ...]) -> None:
    for part in loc[:-1]:
        try:
            data = data[part]
        except (KeyError, IndexError, TypeError):
            return
    if isinstance(data, dict):
        data.pop(loc[-1], None)


def validated(
    model: type[M],
    data: Any,
    path: Path | str,
    *,
    section: str | None = None,
    sections: Collection[str] = (),
    on_unknown: Callable[[UnknownSetting], None] | None = None,
) -> M:
    """`data`, read from the config file at `path`, validated by `model`; a key that no
    setting reads raises UnknownSetting, which names the file and the key. With `section`,
    `model` reads only that part of the file and every top-level key must be in `sections`.

    With `on_unknown` (the safety lanes, whose job must not die of a stray key), the unknown
    keys are handed to it and left out, and the rest of the file is used."""
    data = copy.deepcopy(data)
    unknown: list[tuple[int | str, ...]] = []
    if section is not None:
        top = data if isinstance(data, dict) else {}
        unknown = [(k,) for k in top if k not in {section, *sections}]
        for loc in unknown:
            top.pop(loc[0])
        data = top.get(section) or {}
    try:
        result = model.model_validate(data)
    except ValidationError as exc:
        extra = [tuple(e["loc"]) for e in exc.errors() if e["type"] == "extra_forbidden"]
        if not extra:
            raise
        for loc in extra:
            _drop(data, loc)
        unknown += [(section, *loc) if section else loc for loc in extra]
        if on_unknown is None:
            raise UnknownSetting(path, [_dotted(loc) for loc in unknown]) from exc
        result = model.model_validate(data)
    if unknown:
        err = UnknownSetting(path, [_dotted(loc) for loc in unknown])
        if on_unknown is None:
            raise err
        on_unknown(err)
    return result


def switched_on() -> list[str]:
    """Every `enabled: true` the deploy set, as dotted names, for `doctor`."""
    on: list[str] = []
    for name, section in current().items():
        for path, value in _leaves(section):
            if path.endswith("enabled") and value is True:
                on.append(f"{name}.{path}".removesuffix(".enabled"))
    return sorted(on)
