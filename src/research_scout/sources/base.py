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


# What reading one entry of a stranger's answer can raise: a number, a null or a list where text
# was expected (pydantic's ValidationError is a ValueError), a date in year 0 or 99999. The
# entry is skipped and counted; the rest of the answer is read.
BAD_ENTRY = (ValueError, TypeError, AttributeError, KeyError, OverflowError, OSError)


def skipped_note(skipped: list[int]) -> str:
    return f"{sum(skipped)} entr(ies) unreadable and skipped"


SOURCES: dict[str, Callable[[], Source]] = {}


def register(factory: Callable[[], Source]) -> Callable[[], Source]:
    SOURCES[factory().name] = factory
    return factory
