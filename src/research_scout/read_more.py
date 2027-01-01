"""Reading more: for a number of days, triage also reads what came in past its usual places.

A scout run triages `max_items_per_run` items. In the week to 2026-12-25 it collected 4,219 and
triaged 978, and whether the rest held anything good could not be known, because nothing read it.
This reads it, for `days` days from the first run that has it, and then stops by itself. It was a
trial of a week; on 2027-01-01 the owner chose to keep it (`days: 3650`, ALWAYS).

The usual places are filled first and by the usual rule (pipeline.select_for_triage). The rest is
read after them: items first seen in the last `window_hours`, best keyword score first. It has its
own limits on number, dollars and time, all inside the ledger's caps, so that vetting and the
steps after it keep their room. Links other agents sent are left out, because the limit on how
many of one sender's are read is a defense (docs/abuse.md).

Each judgement made this way is marked `more` in its payload and booked as `triage-more`, and
`digest_lines` counts what became of them next to the usual ones: what the vetter said, what
reached the owner and what he found useful.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Collection
from datetime import datetime, timedelta
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .clock import utc_iso
from .interests import InterestModel
from .judges.triage import TriageJudge
from .judges.turns import judge_together
from .ledger import money
from .library import Library, on_trial
from .models import Item

PURPOSE = "triage-more"
CURSOR = "triage:more"  # when it began and for how many days, as JSON
ALWAYS = 3650.0  # as many days or more: kept on, so the digest counts the last week only
TOLD_FOR = timedelta(days=7)  # the result stays in the digest this long, while ratings come in


class ReadMoreConfig(BaseModel):
    """config/models.yaml, under `triage.read_more`."""

    model_config = ConfigDict(extra="forbid")

    # Counted from the first run that reads more. 0 is off.
    days: float = Field(default=0.0, ge=0.0, le=3650.0)
    calls_at_once: int = Field(default=6, ge=1, le=16)
    window_hours: float = Field(default=48.0, gt=0.0, le=336.0)
    max_items_per_run: int = Field(default=900, ge=1, le=2000)
    max_usd_per_run: float = Field(default=0.5, ge=0.0, le=1.0)
    max_seconds_per_run: float = Field(default=300.0, ge=0.0, le=1200.0)
    # Left for vetting and the steps after it, out of what the job can still spare.
    leave_seconds: float = Field(default=480.0, ge=0.0, le=1800.0)


def _began(library: Library) -> tuple[datetime, float] | None:
    if (raw := library.get_cursor(CURSOR)) is None:
        return None
    kept = json.loads(raw)
    return datetime.fromisoformat(kept["began"]), float(kept["days"])


def reading_more(
    library: Library, cfg: ReadMoreConfig | None, now: datetime
) -> ReadMoreConfig | None:
    """The settings while it is on, else None. The first run with it on starts its days."""
    if cfg is None or cfg.days <= 0:
        return None
    kept = _began(library)
    began = kept[0] if kept else now
    if kept is None or kept[1] != cfg.days:
        library.set_cursor(CURSOR, json.dumps({"began": utc_iso(began), "days": cfg.days}))
    return cfg if now < began + timedelta(days=cfg.days) else None


def the_rest(
    library: Library,
    judge: TriageJudge,
    interests: InterestModel,
    cfg: ReadMoreConfig,
    now: datetime,
    skip_sources: Collection[str] = (),
    skip: Collection[str] = (),
) -> list[Item]:
    """What came in lately and is still unread, best keyword score first. `skip` names items to
    leave out."""
    recent = library.first_seen_since(now - timedelta(hours=cfg.window_hours))
    # An item whose paid call gave no usable answer is not paid for again here.
    failed = {
        *library.failed_calls(judge.name),
        *library.failed_calls(PURPOSE, judge=judge.name),
    }
    version = f"{judge.version}+{interests.fingerprint()}"
    ids = [
        w.id
        for w in library.waiting(judge.name, version)
        if w.id in recent
        and w.id not in failed
        and w.id not in skip
        and w.source not in skip_sources
    ]
    prior = library.scores("keyword")
    ids.sort(key=lambda i: (-prior.get(i, 0.0), i))
    return library.get_items(ids[: cfg.max_items_per_run])


def read_the_rest(
    library: Library,
    judge: TriageJudge,
    interests: InterestModel,
    run_id: str,
    cfg: ReadMoreConfig,
    *,
    now: datetime,
    time_left: Callable[[], float | None] | None = None,
    skip_sources: Collection[str] = (),
) -> dict[str, Any]:
    out: dict[str, Any] = {"judged": 0, "skipped": 0, "usd": 0.0, "stopped": None}
    items = the_rest(library, judge, interests, cfg, now, skip_sources)
    out["waiting"] = len(items)
    spare = time_left() if time_left is not None else None
    seconds = cfg.max_seconds_per_run
    if spare is not None:
        seconds = min(seconds, spare - cfg.leave_seconds)
    before = judge.ledger.job_spent
    with judge.ledger.within(cfg.max_usd_per_run):
        for _ in judge_together(
            library,
            judge,
            interests,
            run_id,
            ((i, {"explore": False, "more": True}) for i in items),
            out,
            at_once=cfg.calls_at_once,
            seconds=seconds,
            purpose=PURPOSE,
        ):
            out["judged"] += 1
    out["usd"] = round(judge.ledger.job_spent - before, 6)
    return out


# ---- what came of it -----------------------------------------------------------------------------


def reached(library: Library, since: str) -> set[str]:
    return {
        r[0]
        for r in library.db.execute(
            "SELECT item_id FROM deliveries WHERE event = 'sent' AND ts >= ? "
            "UNION SELECT item_id FROM feed_cards WHERE state = 'sent' AND ts >= ?",
            (since, since),
        )
    }


def results(library: Library, began: datetime) -> dict[str, dict[str, Any]]:
    """What became of the items triaged since `began`, for the extra ones ("more") and the
    usual ones ("usual"). Vetted counts only items that won their place by triage score, which
    is the contest the extra reading changes."""
    since = utc_iso(began)
    q = library.db.execute
    read: dict[str, bool] = {}
    for r in q(
        "SELECT item_id, payload FROM judgements WHERE judge = 'triage' AND created_at >= ?",
        (since,),
    ):
        if not on_trial(r["payload"]):
            more = bool(json.loads(r["payload"] or "{}").get("more"))
            read[r["item_id"]] = read.get(r["item_id"], False) or more
    verdicts: dict[str, str] = {}
    for r in q(
        "SELECT item_id, payload FROM judgements WHERE judge = 'vet' AND created_at >= ? "
        "ORDER BY id",
        (since,),
    ):
        payload = json.loads(r["payload"] or "{}")
        if not on_trial(payload) and payload.get("escalated_for") == "threshold":
            verdicts.setdefault(r["item_id"], str(payload.get("verdict")))
    shown, labels = reached(library, since), library.labels()
    out: dict[str, dict[str, Any]] = {}
    for name, extra in (("more", True), ("usual", False)):
        mine = {i for i, more in read.items() if more is extra}
        sent = mine & shown
        out[name] = {
            "read": len(mine),
            "vetted": sum(i in verdicts for i in mine),
            "verdicts": dict(Counter(verdicts[i] for i in mine if i in verdicts)),
            "reached": len(sent),
            "rated": sum(i in labels for i in sent),
            "useful": sum(labels.get(i) is True for i in sent),
        }
    return out


def _said(name: str, c: dict[str, Any]) -> str:
    verdicts = ", ".join(f"{n} {v}" for v, n in sorted(c["verdicts"].items()))
    return (
        f"- {name}: {c['read']:,} read, {c['vetted']} of them good enough to be vetted"
        + (f" ({verdicts})" if verdicts else "")
        + f", {c['reached']} reached you, {c['useful']} useful of {c['rated']} rated."
    )


def digest_lines(library: Library, now: datetime) -> list[str]:
    """The count so far, while it runs and for a week after. Kept on, the count of a week."""
    kept = _began(library)
    if kept is None:
        return []
    began, days = kept
    ends = began + timedelta(days=days)
    if now < began or now >= ends + TOLD_FOR:
        return []
    always = days >= ALWAYS
    if always:
        began = max(began, now - TOLD_FOR)
    usd = library.db.execute(
        "SELECT COALESCE(SUM(usd), 0) FROM costs WHERE purpose = ? AND ts >= ?",
        (PURPOSE, utc_iso(began)),
    ).fetchone()[0]
    counted = results(library, began)
    day = f"day {(now - began).days + 1} of {days:g}" if now < ends else "ended"
    span = (
        f"the last {TOLD_FOR.days} days, {money(float(usd))}"
        if always
        else f"{day}, {money(float(usd))} so far"
    )
    return [
        f"**Reading past the usual limit** ({span}):",
        "",
        _said("Extra items", counted["more"]),
        _said("The usual ones", counted["usual"]),
        "",
    ]
