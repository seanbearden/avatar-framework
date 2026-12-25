"""Run one paid judge over items, one after the other or a few at once, until it is done or has
to stop."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from typing import Any

from ..failkind import classify
from ..interests import InterestModel
from ..ledger import BudgetExceeded
from ..library import Library
from ..models import Item
from .triage import JudgeError, TriageJudge, build_prompt
from .vet import VetJudge

MAX_CONSECUTIVE_ERRORS = 3
OUT_OF_TIME = "out of time"
# How long to leave a provider alone that asked for fewer calls. Its limits are per minute.
EASE_OFF_S = 20.0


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


def judge_together(
    library: Library,
    judge: TriageJudge,
    interests: InterestModel,
    run_id: str,
    items: Iterable[tuple[Item, dict[str, Any]]],
    out: dict[str, Any],
    *,
    at_once: int,
    seconds: float | None = None,
    purpose: str = "triage",
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Iterator[Item]:
    """`judge_in_turn` with up to `at_once` calls under way at a time.

    Only the calls themselves run in other threads. Room under the caps is kept for each at its
    worst case before it starts; its cost and its judgement are stored here, as each comes back.
    When it has to stop it starts nothing new, and still books and stores what is under way,
    which is paid for. `seconds` is how long it may go on starting calls.

    A provider that says "too many requests" gets a pause and then one call at a time, and an
    item refused that way is asked once more."""
    queue = deque(items)
    asked_again: set[str] = set()
    until = None if seconds is None else clock() + seconds
    streak, width = 0, max(1, at_once)
    # In the order they were started, which is the order they are looked at in.
    running: dict[Future[Any], tuple[Item, dict[str, Any], str, float]] = {}
    with ThreadPoolExecutor(width) as pool:
        while queue or running:
            while queue and out["stopped"] is None and len(running) < width:
                if until is not None and clock() >= until:
                    out["stopped"] = OUT_OF_TIME
                    break
                item, notes = queue[0]
                prompt = build_prompt(item, interests)
                try:
                    worst = judge.hold(prompt)
                except BudgetExceeded as exc:
                    if not running:  # else what is held may come free: ask again after them
                        out["stopped"] = f"budget: {exc}"
                    break
                queue.popleft()
                running[pool.submit(judge.ask, prompt)] = (item, notes, prompt, worst)
            if not running:
                break
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            eased = False
            for call in [c for c in running if c in done]:
                item, notes, prompt, worst = running.pop(call)
                judge.ledger.release(worst)
                try:
                    j = judge.read(item, interests, prompt, call.result(), purpose)
                except JudgeError as exc:
                    if classify(exc) == "rate" and item.id not in asked_again:
                        asked_again.add(item.id)
                        queue.appendleft((item, notes))
                        eased = eased or width > 1
                        width = 1
                        continue
                    out["skipped"] += 1
                    streak += 1
                    if streak >= MAX_CONSECUTIVE_ERRORS and out["stopped"] is None:
                        out["stopped"] = f"{streak} failures in a row, last: {exc}"
                    continue
                streak = 0
                j.payload.update(notes)
                library.add_judgement(j, run_id)
                yield item
            if eased and out["stopped"] is None:
                sleep(EASE_OFF_S)
