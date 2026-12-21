"""Source plug-ins.

A source turns "what is new since T" into Items. To add one: write a class with `name`, `version`
and `fetch`, and decorate it with `@register`. The pipeline handles storage, de-duplication,
cursors and failure isolation, so a source stays a few dozen lines.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Protocol

from ..interests import InterestModel
from ..models import Item


class Source(Protocol):
    name: str
    version: str

    def fetch(self, since: datetime, interests: InterestModel) -> list[Item]: ...


SOURCES: dict[str, Callable[[], Source]] = {}


def register(factory: Callable[[], Source]) -> Callable[[], Source]:
    SOURCES[factory().name] = factory
    return factory
