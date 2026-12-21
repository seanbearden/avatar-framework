"""Judge plug-ins.

A judge maps (item, interest model) to a score in [0, 1] plus its reasons. Judges are versioned:
bump `version` whenever the logic or prompt changes. The effective version also carries the
interest model's fingerprint, so editing the interests makes old scores recognisably stale and
`rescore` fills in new ones next to them. Old judgements are never deleted, which is what lets
two versions be compared on the same items.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from ..interests import InterestModel
from ..models import Item, Judgement


class Judge(Protocol):
    name: str
    version: str

    def judge(self, item: Item, interests: InterestModel) -> Judgement: ...


JUDGES: dict[str, Callable[[], Judge]] = {}


def register(factory: Callable[[], Judge]) -> Callable[[], Judge]:
    JUDGES[factory().name] = factory
    return factory


def effective_version(judge: Judge, interests: InterestModel) -> str:
    return f"{judge.version}+{interests.fingerprint()}"
