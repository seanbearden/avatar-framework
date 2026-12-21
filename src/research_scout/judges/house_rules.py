"""The parts of the judges' fixed rules that say something about the owner himself.

The safety rules of triage and vetting are fixed: no proposal (arena.py) can change them. Most
of their text is generic. The money paragraph is not: it says which of the owner's problems
are about money. That paragraph lives in private config (config/judge_rules.yaml, or the path in
AVATAR_JUDGE_RULES), so the code can be published without it (docs/public-layer.md).

With the file in place the prompts are exactly what they were. Without it (a public copy, or a
broken path), each judge uses its built-in money paragraph: the same scam rules, written for
anyone. Read once, at import, like the rest of the prompt.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

ENV = "AVATAR_JUDGE_RULES"
DEFAULT_PATH = "config/judge_rules.yaml"


def load(path: str | Path | None = None) -> dict[str, str]:
    p = Path(path or os.environ.get(ENV, DEFAULT_PATH))
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): v.strip() for k, v in data.items() if isinstance(v, str) and v.strip()}


def rule(name: str, fallback: str, rules: dict[str, str] | None = None) -> str:
    """The owner's paragraph `name`, or `fallback` when there is none."""
    return (load() if rules is None else rules).get(name, fallback)
