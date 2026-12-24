"""Run one paid judge over items, one after the other, until it is done or has to stop."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

from ..interests import InterestModel
from ..ledger import BudgetExceeded
from ..library import Library
from ..models import Item
from .triage import JudgeError, TriageJudge
from .vet import VetJudge

MAX_CONSECUTIVE_ERRORS = 3


def judge_in_turn(
    library: Library,
    judge: TriageJudge | VetJudge,
    interests: InterestModel,
    run_id: str,
    items: Iterable[tuple[Item, dict[str, Any]]],
    out: dict[str, Any],
) -> Iterator[Item]:
    """Yields each item once its judgement is stored. Every item comes with what to note in its
    judgement's payload.

    A refused budget stops it at once, and so do MAX_CONSECUTIVE_ERRORS failures in a row; the
    reason goes in out["stopped"]. Each failure adds one to out["skipped"]."""
    streak = 0
    for item, notes in items:
        try:
            j = judge.judge(item, interests)
        except BudgetExceeded as exc:
            out["stopped"] = f"budget: {exc}"
            break
        except JudgeError as exc:
            out["skipped"] += 1
            streak += 1
            if streak >= MAX_CONSECUTIVE_ERRORS:
                out["stopped"] = f"{streak} failures in a row, last: {exc}"
                break
            continue
        streak = 0
        j.payload.update(notes)
        library.add_judgement(j, run_id)
        yield item
