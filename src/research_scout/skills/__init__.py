"""The avatar's own skills: small plug-ins it drafted for itself and the owner merged (docs/skills.md).

A merged skill file is all it takes: there is no list to edit (`skills_runtime.installed`). Nothing
here imports the modules, because nothing in the avatar may execute one outside its own process
(skills_room.py); only a skill's test imports it. What a skill may contain is checked by
`skills_guard.py`, in CI for every file here, before the avatar ever opens a pull request, and
again before each run.
"""

from __future__ import annotations

from .base import Context, FakeContext, Skill, SkillResult, register

__all__ = ["Context", "FakeContext", "Skill", "SkillResult", "register"]
