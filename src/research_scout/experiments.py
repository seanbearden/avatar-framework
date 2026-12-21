"""The experiment list: claims a computer could test, kept in one place.

the owner's stance on P vs NP and unconventional computing is "the experimentalist to the
theorist": find a precise claim and supply evidence for or against it. The vetter already
writes, for each item it reads, one sentence saying what experiment could test a claim
(`testable`). Until now that sentence appeared once in a daily digest and was gone the next
day. This gathers them into a standing list.

It is a view, not a store: it reads the newest vetting verdict of each item, so there is
nothing to keep in step. An item leaves the list when a later verdict drops it or has no test,
when the owner rates it not useful or wrong, or when it is older than the window.

Nothing here runs an experiment. Each line is the vetter's reading of text it could not
verify, and says what that text was.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from .details import basis
from .library import Library

WINDOW_DAYS = 120
_RANK = {"surface": 0, "hold": 1}


@dataclass(frozen=True)
class Experiment:
    item_id: str
    title: str
    url: str
    problem_id: str | None
    test: str
    verdict: str
    score: float
    work_credibility: float
    evidence: str
    vetted_at: str
    lab: dict[str, Any] | None = None  # the vetter's request to the lab, unvalidated


def open_experiments(
    lib: Library, *, days: int = WINDOW_DAYS, now: datetime | None = None
) -> list[Experiment]:
    since = ((now or datetime.now(UTC)) - timedelta(days=days)).isoformat()
    labels = lib.labels()
    latest: dict[str, Experiment | None] = {}
    rows = lib.db.execute(
        "SELECT j.item_id, j.score, j.problem_id, j.payload, j.created_at, i.title, i.url "
        "FROM judgements j JOIN items i ON i.id = j.item_id "
        "WHERE j.judge='vet' AND j.created_at >= ? ORDER BY j.id",
        (since,),
    )
    for r in rows:
        try:
            p = json.loads(r["payload"])
        except ValueError:
            continue
        # A challenger's trial verdict is a test of the challenger, not the scout's opinion.
        if not isinstance(p, dict) or p.get("challenge") or p.get("arena"):
            continue
        test = " ".join(str(p.get("testable") or "").split())
        verdict = str(p.get("verdict"))
        if not test or verdict not in _RANK:
            latest[r["item_id"]] = None  # a newer verdict without a test retires the entry
            continue
        latest[r["item_id"]] = Experiment(
            item_id=r["item_id"],
            title=" ".join(str(r["title"]).split())[:140],
            url=str(r["url"]),
            problem_id=r["problem_id"],
            test=test[:400],
            verdict=verdict,
            score=float(r["score"]),
            work_credibility=float(p.get("work_credibility") or 0.0),
            evidence=basis(p.get("evidence")),
            vetted_at=str(r["created_at"])[:10],
            lab=p["lab"] if isinstance(p.get("lab"), dict) else None,
        )
    out = [e for i, e in latest.items() if e is not None and labels.get(i) is not False]
    return sorted(out, key=lambda e: (_RANK[e.verdict], -e.score, e.item_id))


def render(experiments: list[Experiment], *, days: int = WINDOW_DAYS) -> str:
    lines = [
        "# Claims a computer could test",
        "",
        f"From items vetted in the last {days} days. Each test is the vetter's own sentence, "
        "written from the text named beside it. Nothing here has been run or verified.",
        "",
    ]
    if not experiments:
        return "\n".join([*lines, "None yet.", ""])
    by: dict[str, list[Experiment]] = {}
    for e in experiments:
        by.setdefault(e.problem_id or "no problem matched", []).append(e)
    for problem in sorted(by, key=lambda k: (-len(by[k]), k)):
        lines += [f"## {problem} ({len(by[problem])})", ""]
        for e in by[problem]:
            held = "" if e.verdict == "surface" else " (held: evidence thin)"
            lines.append(f"- **{e.test}**{held}")
            lines.append(
                f"  From [{e.title}]({e.url}) `{e.item_id}`, vetted {e.vetted_at} from "
                f"{e.evidence}; work credibility {e.work_credibility:.2f}"
            )
        lines.append("")
    return "\n".join(lines)
