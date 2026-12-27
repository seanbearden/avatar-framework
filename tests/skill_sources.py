"""A skill written as a class in a test, as the text the runtime takes (skills_runtime.SkillSource).

The class goes into the skill's room as source, so it may use only what HEAD imports, and it is
not held to the guard: these are the skills that got past it."""

from __future__ import annotations

import inspect
import textwrap
from typing import Any

from research_scout.skills.base import Skill
from research_scout.skills_runtime import SkillSource

HEAD = """from __future__ import annotations

import dataclasses
import itertools
import time
from typing import Any, ClassVar

from .base import Context, Skill, SkillError, SkillResult, register

"""


def source(cls: type[Skill], **attrs: Any) -> SkillSource:
    """`attrs` are set on the class once it is in the room."""
    text = HEAD + textwrap.dedent(inspect.getsource(cls)) + f"\nregister({cls.__name__})\n"
    text += "".join(f"{cls.__name__}.{k} = {v!r}\n" for k, v in attrs.items())
    return SkillSource(cls.name, text, cls.version, cls.description, tuple(cls.hosts))


def body(
    run: str, *, name: str = "probe", top: str = "", hosts: tuple[str, ...] = ()
) -> SkillSource:
    """A skill whose `run(self, ctx)` is this code."""
    text = f"{HEAD}{top}\n@register\nclass Probe(Skill):\n    name = {name!r}\n"
    text += f"    description = 'A test'\n    hosts = {hosts!r}\n    def run(self, ctx):\n"
    return SkillSource(name, text + textwrap.indent(run, " " * 8), 1, "A test", hosts)
