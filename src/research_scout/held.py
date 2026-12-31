"""The held pile: what the vetter called promising but thin, followed until it is settled.

"Hold" means an item bears on one of the owner's problems and the evidence behind it is thin, so it
should wait for more. Until now nothing then gathered more: no later look at the paper, the
repository or the page, and no second vetting. A held item stayed held for good. This module
works the pile on every scout run:

1. **Enrol.** Every item whose latest vetting verdict is "hold" gets a row (`held_items`):
   when it was held, and a fingerprint and a sketch of the evidence the vetter read.
2. **Look for new evidence, for free.** A few items a run (`checks_per_run`), those whose
   time is up first and then the ones not looked at for longest, have their evidence fetched
   again the way the vetter's was (details.py): the paper's text, the README, the linked
   page. No model is called. What comes back is compared with what the vetter read.
3. **A second look, only on new evidence.** New evidence is text the vetter could not read
   before (it had only the abstract, or the link did not open), or text of which at least
   `min_change` changed (the share of its three-word phrases that differ, estimated from the
   two sketches). The vetter then reads the item again as it would a new one: it is not told
   its first verdict, for the reason it is not told triage's score (judges/vet.py).
4. **A last look when its time is up.** `days` after it was held, any change at all in the
   text earns the item a second look, and one of its `looks_per_item` is kept for that day.
   With no change it is closed, with that as its reason. A text that cannot be read on that
   day is tried for `check_every_days` more, then the item is closed saying so.
5. **Settle.** "surface" on a second look: the item has graduated and is passed on, to the
   drip like any item worth a look; if the owner was shown it already, the quiet feed tells him
   once. "drop": it leaves the pile with the vetter's reason. Still "hold": it waits on,
   compared from now on with the text just read, or is closed if its time is up.

Second looks cost what any vetting costs and come out of the same caps. A run gives at most
`looks_per_run`: first to items whose time is up, then to the ones the vetter scored highest.
An item whose time is up and which has still had no look `check_every_days` later is closed
and says so, so the pile cannot back up.

An item the owner rated not useful, knew it or wrong leaves the pile at once: he has settled it.

What counts as evidence is narrow on purpose: the text the vetter would read now. A paper
that gained a version, a repository whose README now shows results, a page that opens where it
did not. A fetch that fails is not news. Citations and replications elsewhere are not looked
for.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .clock import utc_iso
from .dates import note_read
from .details import UNREAD, basis, fingerprint, kind_of, overlap, sketch, still_there
from .failkind import failed_as
from .interests import InterestModel
from .judges.triage import JudgeError
from .judges.vet import VetJudge
from .ledger import BudgetExceeded
from .library import Library, on_trial
from .models import Item, Judgement

REASON = "second_look"  # what the escalation log calls a second look
SETTLED_BY_RATING = {"not_useful": "not useful", "knew_it": "knew it", "wrong": "wrong"}
MAX_REASON_CHARS = 400
OUT_OF_TIME = "out of time; the rest wait for the next run"
SLIGHT = 0.025  # a change estimated smaller than this is called slight
# A text in which nearly all of the earlier one stands, and at least this much is new, has
# grown. Below that a few words were changed.
ALL_THERE, GROWN = 0.95, 0.1
# The scout runs once a day at the same time, and an item is held some minutes into its run.
# Counted to the minute, "3 days later" would then fall just after the run three days on and
# be acted on a day late. With this much slack "3 days" is the third daily run, and "14" the
# fourteenth.
SLACK = timedelta(hours=1)
_SAME_KIND = {"detail": "readme"}  # judgements made before papers were read say "detail"


class HeldConfig(BaseModel):
    """How the held pile is worked (config/models.yaml, under `vetting.held`)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    # A held item is settled this many days after the vetter said "hold", give or take the
    # few days a second look may take to come.
    days: float = Field(default=14.0, gt=0.0, le=90.0)
    # An item's evidence is fetched again no more often than this. It is also how long an
    # item whose time is up may wait for its second look before it is closed without one.
    check_every_days: float = Field(default=3.0, gt=0.0, le=30.0)
    # Free looks per run. Each is one or two requests to arXiv, GitHub or the linked page.
    checks_per_run: int = Field(default=20, ge=0, le=200)
    # Second looks by the vetter, which cost what any vetting costs: per run, and per item.
    # The last of an item's looks is kept for the day its time is up.
    looks_per_run: int = Field(default=3, ge=0, le=20)
    looks_per_item: int = Field(default=2, ge=0, le=5)
    # Before its time is up, an item gets a second look only if at least this share of the
    # text changed. (Text that could not be read before always counts.)
    min_change: float = Field(default=0.05, ge=0.0, le=1.0)
    # The pile never takes more of a run than this, however many items are due.
    budget_seconds: float = Field(default=120.0, gt=0.0, le=600.0)


@dataclass(frozen=True)
class Held:
    item_id: str
    held_at: datetime
    judgement_id: int
    fingerprint: str
    sketch: tuple[int, ...]
    evidence: str
    checked_at: datetime | None
    checks: int
    looks: int
    state: str
    reason: str
    settled_at: datetime | None


@dataclass(frozen=True)
class Change:
    """New evidence: what it is, in words, and how much of the text it is. `size` is one minus
    the estimated overlap of the old and the new text (details.overlap), 1.0 for text that
    could not be read before, and None when there is no sketch of the old text to tell by."""

    words: str
    size: float | None


def _ints(text: str) -> tuple[int, ...]:
    try:
        values = json.loads(text) if text else []
    except ValueError:
        return ()
    return tuple(v for v in values if isinstance(v, int)) if isinstance(values, list) else ()


def _row(r: Any) -> Held:
    return Held(
        item_id=r["item_id"],
        held_at=datetime.fromisoformat(r["held_at"]),
        judgement_id=r["judgement_id"],
        fingerprint=r["fingerprint"],
        sketch=_ints(r["sketch"]),
        evidence=r["evidence"],
        checked_at=datetime.fromisoformat(r["checked_at"]) if r["checked_at"] else None,
        checks=r["checks"],
        looks=r["looks"],
        state=r["state"],
        reason=r["reason"],
        settled_at=datetime.fromisoformat(r["settled_at"]) if r["settled_at"] else None,
    )


def rows(lib: Library, state: str | None = None) -> list[Held]:
    """The pile, oldest hold first; one state of it when named."""
    sql, args = "SELECT * FROM held_items", []
    if state is not None:
        sql, args = sql + " WHERE state = ?", [state]
    return [_row(r) for r in lib.db.execute(sql + " ORDER BY held_at, item_id", args)]


def _latest_vets(lib: Library) -> dict[str, dict[str, Any]]:
    """Item id -> the vetter's latest judgement of it, whatever the vetter's version. What a
    model on trial said of an item is left out: it decides nothing."""
    out: dict[str, dict[str, Any]] = {}
    for r in lib.db.execute(
        "SELECT id, item_id, judge_version, created_at, score, payload FROM judgements "
        "WHERE judge = 'vet' ORDER BY id"
    ):
        if on_trial(r["payload"]):
            continue  # another model on trial (promote.py, arena.py), not the vetter's word
        try:
            payload = json.loads(r["payload"])
        except json.JSONDecodeError:
            continue
        out[r["item_id"]] = {
            "id": int(r["id"]),
            "at": datetime.fromisoformat(r["created_at"]),
            "version": r["judge_version"],
            "score": float(r["score"]),
            "payload": payload if isinstance(payload, dict) else {},
        }
    return out


def _settle(lib: Library, item_id: str, state: str, reason: str, now: datetime) -> None:
    """Part of the caller's transaction with the judgement that settled the item."""
    lib.db.execute(
        "UPDATE held_items SET state = ?, reason = ?, settled_at = ? WHERE item_id = ?",
        (
            state,
            " ".join(reason.split())[:MAX_REASON_CHARS].rstrip(". "),
            utc_iso(now),
            item_id,
        ),
    )


def _read_by(vet: dict[str, Any]) -> tuple[str, str, str]:
    """(fingerprint, sketch as JSON, kind) of the evidence a vetting judgement was made from."""
    payload = vet["payload"]
    marks = payload.get("evidence_sketch")
    return (
        str(payload.get("evidence_hash") or ""),
        json.dumps(marks) if isinstance(marks, list) and marks else "",
        str(payload.get("evidence") or "abstract_only"),
    )


def enrol(
    lib: Library, cfg: HeldConfig, now: datetime, latest: dict[str, dict[str, Any]] | None = None
) -> int:
    """Put every held item the pile does not know into it. Returns how many were added.

    An item held longer ago than `days` and never enrolled is left out: its time was up
    before the pile existed. An item that was settled and is then held again by a later
    vetting (its abstract changed, say) starts over."""
    known = {r.item_id: r for r in rows(lib)}
    added = 0
    for item_id, vet in (latest if latest is not None else _latest_vets(lib)).items():
        if vet["payload"].get("verdict") != "hold":
            continue
        row = known.get(item_id)
        if row is None:
            if vet["at"] < now - timedelta(days=cfg.days):
                continue
        elif row.state == "waiting" or vet["id"] <= row.judgement_id:
            continue
        mark, marks, kind = _read_by(vet)
        with lib.db:
            lib.db.execute(
                "INSERT INTO held_items (item_id, held_at, judgement_id, fingerprint, sketch, "
                "evidence, state) VALUES (?,?,?,?,?,?,'waiting') ON CONFLICT(item_id) DO UPDATE "
                "SET held_at = excluded.held_at, judgement_id = excluded.judgement_id, "
                "fingerprint = excluded.fingerprint, sketch = excluded.sketch, "
                "evidence = excluded.evidence, checked_at = NULL, checks = 0, looks = 0, "
                "state = 'waiting', reason = '', settled_at = NULL",
                (item_id, utc_iso(vet["at"]), vet["id"], mark, marks, kind),
            )
        added += 1
    return added


def _why_again(lib: Library, row: Held, vet: dict[str, Any]) -> str:
    """Why the scout vetted a held item again by itself, as far as the record shows."""
    was = lib.db.execute(
        "SELECT judge_version FROM judgements WHERE id = ?", (row.judgement_id,)
    ).fetchone()
    if was is not None and was["judge_version"] == vet["version"]:
        return "its title or abstract changed and it was vetted again"
    return "the vetter or the interests it works from changed and it was vetted again"


def _apply_vet(
    lib: Library, row: Held, vet: dict[str, Any], now: datetime, out: dict[str, Any]
) -> None:
    """Advance the judgement id only with its result. A saved second look can be replayed
    here if the job stopped after recording the judgement."""
    payload = vet["payload"]
    second = payload.get("second_look")
    why = second["why"] if second else _why_again(lib, row, vet)
    mark, marks, kind = _read_by(vet)
    with lib.db:
        lib.db.execute(
            "UPDATE held_items SET judgement_id = ?, fingerprint = ?, sketch = ?, "
            "evidence = ? WHERE item_id = ?",
            (vet["id"], mark, marks, kind, row.item_id),
        )
        if second:
            lib.db.execute(
                "UPDATE held_items SET looks = ?, checks = checks + 1, checked_at = ? "
                "WHERE item_id = ?",
                (second["n"], utc_iso(vet["at"]), row.item_id),
            )
        verdict = payload.get("verdict")
        if verdict == "surface":
            _settle(lib, row.item_id, "graduated", why, now)
            out["graduated"].append(row.item_id)
        elif verdict == "drop":
            said = str(payload.get("summary", "")).strip()
            then = "then " if second else ""
            _settle(lib, row.item_id, "dropped", f"{why}; the vetter {then}dropped it: {said}", now)
            out["dropped"].append(row.item_id)
        elif second and second.get("final"):
            _settle(
                lib, row.item_id, "closed", f"{why}, and it is still thin {second['final']}", now
            )
            out["closed"].append(row.item_id)


def settle_outside(
    lib: Library,
    now: datetime,
    out: dict[str, Any],
    latest: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Settle what something else has already decided: the owner rated the item, or the scout
    vetted it again by itself (its abstract or the vetter's version changed)."""
    latest = latest if latest is not None else _latest_vets(lib)
    rating = {
        r["item_id"]: r["kind"]
        for r in lib.db.execute("SELECT item_id, kind FROM feedback ORDER BY id")
    }
    for row in rows(lib, "waiting"):
        vet = latest.get(row.item_id)
        said = SETTLED_BY_RATING.get(rating.get(row.item_id, ""))
        if said is not None:
            with lib.db:
                if vet and vet["id"] > row.judgement_id:
                    lib.db.execute(
                        "UPDATE held_items SET judgement_id = ? WHERE item_id = ?",
                        (vet["id"], row.item_id),
                    )
                _settle(lib, row.item_id, "closed", f"rated {said}", now)
            out["closed"].append(row.item_id)
        elif vet and vet["id"] > row.judgement_id:
            _apply_vet(lib, row, vet, now, out)


def due(lib: Library, cfg: HeldConfig, now: datetime) -> list[Held]:
    """Waiting items it is time to look at: those whose time is up first, then the ones not
    looked at for longest."""

    def final(r: Held) -> bool:
        return r.held_at + timedelta(days=cfg.days) - SLACK <= now

    def last(r: Held) -> datetime:
        return r.checked_at or r.held_at

    picks = [
        r
        for r in rows(lib, "waiting")
        if final(r) or last(r) + timedelta(days=cfg.check_every_days) - SLACK <= now
    ]
    picks.sort(key=lambda r: (not final(r), last(r), r.item_id))
    return picks


def _how_much(size: float | None) -> str:
    if size is None:
        return ""
    return " slightly" if size < SLIGHT else f" by {_share(size)}"


def _share(size: float) -> str:
    return f"about {min(95, max(5, round(size * 20) * 5))}%"


def what_changed(row: Held, detail: str) -> tuple[Change | None, bool]:
    """(what is new about the evidence, or None; whether, when nothing is new, to take this
    text as the one to compare with from now on)."""
    kind, mark = kind_of(detail), fingerprint(detail)
    if not mark:
        return None, False  # nothing could be read this time, which is not news
    if row.evidence in UNREAD:
        # The vetter had only the abstract, or a link that did not open.
        return Change(f"{basis(kind)} can be read now", 1.0), False
    if not row.fingerprint or _SAME_KIND.get(kind, kind) != _SAME_KIND.get(
        row.evidence, row.evidence
    ):
        # Nothing to compare with: it was held before fingerprints were kept, or the same
        # paper came as a PDF then and as a web page now, whose words differ either way.
        return None, True
    if mark == row.fingerprint:
        return None, False
    shared = overlap(row.sketch, sketch(detail))
    size = None if shared is None else 1.0 - shared
    if size is not None and size >= GROWN and still_there(row.sketch, detail) >= ALL_THERE:
        # All that the vetter read still stands, so the text may be the same and only more of
        # it read than last time (papers.select).
        more = f"there is more of {basis(kind)} to read, {_share(size)} of it new"
        return Change(more, size), False
    return Change(f"{basis(kind)} changed{_how_much(size)}", size), False


def _touch(lib: Library, row: Held, now: datetime, *, adopt: str | None = None) -> None:
    """Record a free look. `adopt` is evidence text to compare with from now on."""
    with lib.db:
        lib.db.execute(
            "UPDATE held_items SET checked_at = ?, checks = checks + 1 WHERE item_id = ?",
            (utc_iso(now), row.item_id),
        )
        if adopt is not None:
            lib.db.execute(
                "UPDATE held_items SET fingerprint = ?, sketch = ?, evidence = ? WHERE item_id = ?",
                (fingerprint(adopt), json.dumps(sketch(adopt)), kind_of(adopt), row.item_id),
            )


def work_held(
    lib: Library,
    vet: VetJudge,
    interests: InterestModel,
    run_id: str,
    *,
    cfg: HeldConfig | None = None,
    now: datetime | None = None,
    time_left: Callable[[], float | None] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Work the pile once. `time_left` says how many seconds the calling job can still spare
    (None when it has no limit); the pile also stops at its own `budget_seconds`."""
    cfg = cfg or getattr(vet, "held", None) or HeldConfig()
    if not cfg.enabled:
        return {"enabled": False}
    now = now or datetime.now(UTC)
    out: dict[str, Any] = {
        "enrolled": 0,
        "checked": 0,
        "changed": 0,
        "small": 0,
        "looked": 0,
        "skipped": 0,
        "graduated": [],
        "dropped": [],
        "closed": [],
        "usd": 0.0,
        "stopped": None,
    }
    latest = _latest_vets(lib)
    out["enrolled"] = enrol(lib, cfg, now, latest)
    settle_outside(lib, now, out, latest)
    spent_before = vet.ledger.job_spent
    started = clock()
    after = f"after {cfg.days:g} days"
    fp = interests.fingerprint()

    def out_of_time() -> bool:
        spare = time_left() if time_left is not None else None
        return clock() - started >= cfg.budget_seconds or (spare is not None and spare <= 0)

    def time_up(row: Held) -> bool:
        return row.held_at + timedelta(days=cfg.days) - SLACK <= now

    def close(row: Held, why: str) -> None:
        with lib.db:
            _settle(lib, row.item_id, "closed", why, now)
        out["closed"].append(row.item_id)

    # 1. Free looks: fetch the evidence again and compare it with what the vetter read.
    wants: list[tuple[Held, Item, str, Change]] = []
    for row in due(lib, cfg, now)[: cfg.checks_per_run]:
        if out_of_time():
            out["stopped"] = OUT_OF_TIME
            break
        item = lib.get_item(row.item_id)
        if item is None:
            close(row, "the item is no longer in the library")
            continue
        detail = ""
        if vet.detail_fn is not None:
            try:
                detail = vet.detail_fn(item)
            except Exception:  # noqa: BLE001 - a failed fetch is a missed look, not an error
                detail = ""
        note_read(lib, item, detail, now)
        out["checked"] += 1
        change, adopt = what_changed(row, detail)
        # On its last day a fetch that fails is still not news: it says nothing about whether
        # there is new evidence. It waits one round of free looks more, and no longer.
        unread = not fingerprint(detail) and row.evidence not in UNREAD
        if change is None and unread and time_up(row):
            _touch(lib, row, now)
            if row.held_at + timedelta(days=cfg.days + cfg.check_every_days) - SLACK <= now:
                close(row, f"its evidence could not be read again {after}")
            continue
        if change is None:
            _touch(lib, row, now, adopt=detail if adopt else None)
            if time_up(row):
                close(
                    row,
                    f"still thin on its second look, and nothing new since, {after}"
                    if row.looks
                    else f"no new evidence {after}",
                )
            continue
        out["changed"] += 1
        if not time_up(row) and change.size is not None and change.size < cfg.min_change:
            # Too little to pay the vetter for. The text the vetter read stays the one to
            # compare with, so small changes add up, and its last day takes any change.
            out["small"] += 1
            _touch(lib, row, now)
            continue
        wants.append((row, item, detail, change))

    def look(row: Held, item: Item, detail: str, change: Change) -> tuple[int, Judgement] | None:
        before = latest.get(row.item_id, {})
        log: dict[str, Any] = {
            "run_id": run_id,
            "item_id": row.item_id,
            "from_judge": vet.name,
            "from_version": str(before.get("version", "")),
            "from_score": float(before.get("score", 0.0)),
            "to_judge": vet.name,
            "to_version": f"{vet.version}+{fp}",
            "reason": REASON,
        }
        try:
            j = vet.judge(item, interests, detail=detail)
        except BudgetExceeded as exc:
            lib.add_escalation(**log, outcome="refused_budget")
            out["stopped"] = f"budget: {exc}"
            return None
        except JudgeError as exc:
            lib.add_escalation(**log, outcome=failed_as(exc))
            out["skipped"] += 1
            return None
        j.payload["escalated_for"] = REASON
        j.payload["second_look"] = {
            "n": row.looks + 1,
            "why": change.words,
            "was_score": log["from_score"],
        }
        if time_up(row) and j.payload["verdict"] == "hold":
            j.payload["second_look"]["final"] = after
        lib.add_judgement(j, run_id)
        judgement_id = lib.db.execute("SELECT last_insert_rowid()").fetchone()[0]
        lib.add_escalation(
            **log,
            outcome="judged",
            to_score=j.score,
            verdict=str(j.payload["verdict"]),
            usd=j.cost_usd,
        )
        out["looked"] += 1
        return judgement_id, j

    # 2. Second looks, where there is new evidence: items whose time is up first, then the
    #    ones the vetter scored highest when it held them.
    def score(row: Held) -> float:
        return float(latest.get(row.item_id, {}).get("score", 0.0))

    wants.sort(key=lambda w: (not time_up(w[0]), -score(w[0]), w[0].held_at, w[0].item_id))
    for row, item, detail, change in wants:
        final = time_up(row)
        if cfg.looks_per_run == 0 or cfg.looks_per_item == 0:
            _touch(lib, row, now)
            if final:
                close(row, f"{change.words}, but second looks are switched off")
            continue
        if row.looks >= (cfg.looks_per_item if final else cfg.looks_per_item - 1):
            # Before its time is up: the last look is kept for that day. On that day: it
            # has had every look an item gets.
            _touch(lib, row, now)
            if final:
                close(
                    row,
                    f"{change.words}, but it had its {row.looks} second look(s) and was "
                    f"still thin {after}",
                )
            continue
        result = None
        if out["stopped"] is None and out["looked"] + out["skipped"] < cfg.looks_per_run:
            if out_of_time():
                out["stopped"] = OUT_OF_TIME
            else:
                result = look(row, item, detail, change)
        if result is None:
            # No second look was to be had this run. An item with time left tries again at
            # its next free look. One whose time is up stays due and comes first next run,
            # until it has waited as long as one round of free looks takes.
            if not final:
                _touch(lib, row, now)
            elif row.held_at + timedelta(days=cfg.days + cfg.check_every_days) - SLACK <= now:
                close(
                    row,
                    f"{change.words}, but no second look was to be had within "
                    f"{cfg.check_every_days:g} days of its time being up",
                )
            continue
        judgement_id, j = result
        _apply_vet(lib, row, {"id": judgement_id, "at": now, "payload": j.payload}, now, out)
    out["usd"] = round(vet.ledger.job_spent - spent_before, 6)
    out["seconds"] = round(clock() - started, 1)
    pile = rows(lib, "waiting")
    out["waiting"] = len(pile)
    out["overdue"] = sum(1 for r in pile if time_up(r))
    return out


_BRACKETS = str.maketrans("[]", "()")  # as digest.py, which imports this module


def digest_lines(lib: Library, now: datetime, days: float) -> list[str]:
    """The pile for the digest: how much is waiting, and what left it in the window."""
    since = now - timedelta(days=days)
    waiting = rows(lib, "waiting")
    settled = [r for r in rows(lib) if r.settled_at is not None and r.settled_at >= since]
    if not waiting and not settled:
        return []
    lines = ["## The held pile", ""]
    if waiting:
        oldest = max(0, (now - waiting[0].held_at).days)
        looked = sum(1 for r in waiting if r.looks)
        lines.append(
            f"- {len(waiting)} waiting for more evidence; the oldest was held {oldest} day(s) "
            "ago." + (f" {looked} had a second look and stayed thin." if looked else "")
        )
    says = {
        "graduated": "Now worth a look",
        "dropped": "Dropped on a second look",
        "closed": "Let go",
    }
    for state, lead in says.items():
        for r in settled:
            if r.state != state:
                continue
            item = lib.get_item(r.item_id)
            # The title and the reason are a stranger's words, or a model's about them.
            title = " ".join(item.title.split())[:120].translate(_BRACKETS) if item else r.item_id
            link = f"[{title}]({item.url})" if item else title
            reason = " ".join(r.reason.split()).translate(_BRACKETS)
            lines.append(f"- {lead}: {link} `{r.item_id}`: {reason}.")
    return [*lines, ""]
