"""What the avatar knows about its own accounts: plans, and what they include, and how its pull
requests travel (docs/collector.md).

`config/accounts.yaml` holds the facts, one sentence each. The chat, the phone and the weekly
time-saver put them in their prompts, so an answer or a plan rests on the real limits.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

import yaml

DEFAULT_PATH = Path(
    os.environ.get("AVATAR_ACCOUNTS", Path(__file__).resolve().parents[2] / "config/accounts.yaml")
)


def load_facts(path: Path) -> list[str]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    facts = [" ".join(str(f).split()) for f in raw.get("facts") or []]
    if not facts:
        raise ValueError(f"{path}: no facts")
    return facts


@functools.cache
def block() -> str:
    """The facts as a prompt section, or "" where the file does not exist (the public copy)."""
    if not DEFAULT_PATH.exists():
        return ""
    lines = "\n".join(f"- {f}" for f in load_facts(DEFAULT_PATH))
    return f"Your accounts (facts, as true as the brief):\n{lines}"
