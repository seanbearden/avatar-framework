"""The avatar's own skills: small plug-ins it drafted for itself and the owner merged (docs/skills.md).

Importing this package imports every module in it, so a merged skill file is all it takes: there
is no list to edit. What a skill may contain is checked by `skills_guard.py`, in CI for every
file here and before the avatar ever opens a pull request.
"""

from __future__ import annotations

import importlib
import pkgutil

from .base import SKILLS, Context, FakeContext, Skill, SkillResult, register

_RESERVED = {"base"}

for _mod in pkgutil.iter_modules(__path__):
    if _mod.name not in _RESERVED and not _mod.name.startswith("_"):
        importlib.import_module(f"{__name__}.{_mod.name}")

__all__ = ["SKILLS", "Context", "FakeContext", "Skill", "SkillResult", "register"]
