"""The ladder: from a one-line hook down to the source, one tap a rung, and how far he went.

A card in Telegram is a hook: one line, a title, a label. the owner asked for something that pulls
him from the short form into the long one ("if I see in short form ... I peek up and then I
start going into longer formats"). So under every card there is a way down:

    the hook          the card itself
    1 minute          what it claims, why it got its label, the doubts, what could be tested
    5 minutes         a brief written from the paper's own text (briefs.py), when there is one
    the source        the paper, the repository, the page

Each rung is one tap on a button under the one before, and each tap is written down, so the
library knows for every card how deep he went. That is the measure the avatar is to be
rewarded on: depth reached, never cards opened.

The same buttons carry the two things that are there to make him better and not only better
informed (predict.py): a statement to put a probability on before the answer is shown, and a
week after a find he rated useful, one question about it, which comes back when he had lost it.

How a tap travels is how a rating travels (ratings.py), and for the same reasons:

1. When a card is claimed, the job writes what its rungs will say to the chat bucket, under
   the item's rating ticket: `depth/cards/<ticket>.json`. The texts are made from the
   library there and then, because the chat service has no library and calls no model.
2. the owner taps. The chat service has checked that the tap came from the paired private chat.
   `take_tap` reads that one object, answers with the next rung (a new silent message under
   the card) or rewrites the card (a prediction's answer), and writes one empty object whose
   name says everything: `depth/taps/<ticket>/<time>-<code>`.
3. The next job that holds the library lists `depth/taps/` and records what it has not seen
   (`sync_taps`).

What the source rung can know: Telegram does not tell a bot that a link in a message was
opened. With `source_button` off (the default) the link stays in the card, one tap from the
paper, and the record ends at the deepest rung the avatar itself served. With it on, the link
leaves the card's text and a Source button takes its place: the tap is recorded and answered
with the link, which costs him one more tap on the way to every source.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field

from .blobs import Blobs
from .clock import utc_iso
from .details import basis
from .judges.vet import VERDICT_LABELS
from .ratings import TICKET_TTL
from .ratings import keyboard as rating_keyboard

if TYPE_CHECKING:
    from .library import Library
    from .models import Item

CARDS = "depth/cards/"
TAPS = "depth/taps/"
TALLY = "depth/tally.json"  # his predictions so far, for the line under each answer
_PREDICTIONS = threading.Lock()
# callback_data is "<code>:<ticket>", in the namespace the rating buttons use (ru, rn, rk),
# with the Kalshi buttons and the time-saver's. None of those begins with d, p or q.
RUNGS: dict[str, str] = {"d1": "one", "d2": "five", "ds": "source"}
PROBS: dict[str, float] = {"p1": 0.1, "p3": 0.3, "p5": 0.5, "p7": 0.7, "p9": 0.9}
RECALL_SHOW = "qs"
GRADES: dict[str, str] = {"q2": "had_it", "q1": "partly", "q0": "lost_it"}
GRADE_WORDS = {"had_it": "Had it", "partly": "Partly", "lost_it": "Had lost it"}
CODES = frozenset(RUNGS) | frozenset(PROBS) | frozenset(GRADES) | {RECALL_SHOW}
ORDER = ("hook", "one", "five", "source")  # the ladder, top to bottom
MAX_TAPS_PER_SYNC = 500
MAX_ONE_CHARS = 1500  # about 220 words: a minute at an easy reading pace
MAX_QUOTE_CHARS = 160  # of a passage shown under a claim
MAX_FIVE_CHARS = 4000  # one Telegram message
MAX_REVEAL_CHARS = 4000  # the same: Telegram refuses a longer edit, and the card would be lost
COIN = 0.25  # what saying 50% every time scores: the number a prediction record has to beat
_TICKET = re.compile(r"[0-9a-f]{16}")
_TAP = re.compile(r"^depth/taps/([0-9a-f]{16})/(\d{13})-([a-z][a-z0-9])$")

Keyboard = list[list[dict[str, str]]]


class DepthConfig(BaseModel):
    """`depth:` in config/delivery.yaml."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    # A card carries the paper's key figure when one was found (figures.py).
    figure: bool = True
    # Take the link out of the card and put a Source button in its place, so that going to
    # the source is recorded too. It adds one tap on the way to every source.
    source_button: bool = False
    # Briefs written per scout run, each from one paper's text by the triage model, about a
    # cent apiece (briefs.py). 0 writes none, and the ladder then ends at the 1-minute rung.
    briefs_per_run: int = Field(default=8, ge=0, le=20)
    # Cards of a feed that ask for a prediction before they show what was found (predict.py).
    predict_per_feed: int = Field(default=2, ge=0, le=5)
    # A week after a find he rated useful: one question about it, at most one a day.
    recall: bool = True
    recall_after_days: float = Field(default=7.0, gt=0.0, le=60.0)
    # A find he had lost, or had only partly, comes back after some days (predict.py).
    recall_again: bool = True
    # A card with an animation from the avatar's own lab (labfilm.py): one for each claim the
    # lab has tried, and otherwise one from its standing experiments every `film_every_days`.
    film: bool = True
    film_every_days: float = Field(default=7.0, gt=0.0, le=60.0)
    # Under the film, the avatar's own plot of every SpinSAT run behind the card's numbers
    # (labplot.py).
    plot: bool = True
    # A repository's card carries the avatar's own plot of how its stars arrived (stars.py).
    star_plot: bool = True


def _line(text: object, limit: int) -> str:
    return " ".join(str(text or "").split())[:limit]


def site(url: str) -> str:
    """The host a link goes to, for a card that no longer shows the link itself."""
    host = (urlparse(url).hostname or "").lower()
    return host.removeprefix("www.")


# ---- the job's side: what the rungs say ---------------------------------------------------------


def one_minute(item: Item, vet: dict[str, Any], triage: dict[str, Any], *, link: bool) -> str:
    """The 1-minute rung, from what the judges already wrote. Nothing here is new text from a
    model: it is the vetter's own claims, doubts and reasons laid out to be read in a minute,
    or, for a card no vetter read, the abstract with triage's reason."""
    title = _line(item.title, 200)
    lines: list[str] = [title, ""]
    if vet.get("verdict") in VERDICT_LABELS:
        # Under a claim, the passage the vetter gave for it, when code found that passage in
        # the text the vetter read (quotes.py). A quote nobody could find is not shown.
        quotes, found = vet.get("quotes") or [], vet.get("quotes_found") or []
        claims, backed = [], 0
        for k, raw in enumerate(vet.get("claims") or []):
            if not (claim := _line(raw, 300)):
                continue
            claims.append(f"• {claim}")
            quote = _line(quotes[k], MAX_QUOTE_CHARS) if k < len(quotes) else ""
            if quote and k < len(found) and found[k] is True:
                more = "…" if len(" ".join(str(quotes[k]).split())) > MAX_QUOTE_CHARS else ""
                claims.append(f"   In its words: “{quote.rstrip()}{more}”")
                backed += 1
            if len([c for c in claims if c.startswith("•")]) == 3:
                break
        if claims:
            lines += ["What it claims", *claims, ""]
            if found and not backed:
                lines[-1:] = ["No passage for these was found in the text the vetter read.", ""]
        label = VERDICT_LABELS[str(vet["verdict"])]
        if summary := _line(vet.get("summary"), 600):
            lines += [f"Why “{label}”", summary, ""]
        flags = [_line(f, 300) for f in vet.get("red_flags") or [] if _line(f, 300)][:3]
        if flags:
            lines += ["Doubts", *(f"• {f}" for f in flags), ""]
        if falsifier := _line(vet.get("falsifier"), 300):
            lines += [f"Would show it wrong: {falsifier}", ""]
        if testable := _line(vet.get("testable"), 400):
            lines += [f"Could be tested: {testable}", ""]
        if vet.get("verdict") == "hold" and (waiting := _line(vet.get("waiting_for"), 300)):
            lines += [f"Held for: {waiting}", ""]
        again = vet.get("second_look")
        if isinstance(again, dict) and again.get("why"):
            lines += [f"A second look, because {_line(again['why'], 200)}.", ""]
        scores = " · ".join(
            f"{word} {float(vet[key]):.2f}"
            for word, key in (
                ("relevance", "relevance"),
                ("the work", "work_credibility"),
                ("the source", "source_credibility"),
            )
            if isinstance(vet.get(key), int | float)
        )
        last = f"Vetted from {basis(vet.get('evidence'))}; nothing was run."
        if scores:
            last += f"\nThe vetter's scores: {scores}."
    else:
        if hook := _line(triage.get("hook"), 200):
            lines += [hook, ""]
        if abstract := _line(item.abstract, 900):
            more = " …" if len(" ".join(item.abstract.split())) > 900 else ""
            lines += ["From its abstract", abstract + more, ""]
        if reason := _line(triage.get("reason"), 400):
            lines += [f"Why triage kept it: {reason}", ""]
        last = "No vetter has read this one. Everything above is the authors' own account."
    # What the label rests on is said even when the rest is too long for a minute.
    tail = f"\n\n{last}" + (f"\n\n{item.url}" if link else "")
    return _cut("\n".join(lines).strip(), MAX_ONE_CHARS - len(tail)) + tail


def _cut(text: str, room: int) -> str:
    """`text` in at most `room` characters, cut after a whole word when one fits."""
    if room <= 0:
        return ""
    if len(text) <= room:
        return text
    words = text[: room - 1].rsplit(None, 1)
    return words[0] + " …" if len(words) == 2 else text[: room - 1] + "…"


def five_minutes(item: Item, brief: str, *, link: bool) -> str:
    """The 5-minute rung: the brief (briefs.py) under the title, cut to one message."""
    head = f"{_line(item.title, 200)}\nA brief from the paper's text, written by a model.\n\n"
    tail = f"\n\n{item.url}" if link else ""
    return head + _cut(brief.strip(), MAX_FIVE_CHARS - len(head) - len(tail)) + tail


def brief_for(lib: Library, item_id: str) -> str:
    row = lib.db.execute("SELECT text FROM briefs WHERE item_id = ?", (item_id,)).fetchone()
    return str(row["text"]) if row is not None else ""


def ladder_row(tid: str, rung: str, record: dict[str, Any]) -> list[dict[str, str]]:
    """The buttons that lead down from `rung` ("hook", "one" or "five")."""
    row: list[dict[str, str]] = []
    if rung == "hook" and record.get("one"):
        row.append({"text": "More · 1 min", "callback_data": f"d1:{tid}"})
    if rung == "one" and record.get("five"):
        row.append({"text": "Brief · 5 min", "callback_data": f"d2:{tid}"})
    if record.get("source_button") and record.get("url"):
        row.append({"text": "Source", "callback_data": f"ds:{tid}"})
    if rung == "hook" and record.get("x"):
        row.append({"text": "Post on X", "url": str(record["x"])})
    return row


def card_keyboard(tid: str, rung: str, record: dict[str, Any]) -> Keyboard:
    """The rating buttons, and under them the way down from this rung."""
    row = ladder_row(tid, rung, record)
    return rating_keyboard(tid) + ([row] if row else [])


def read_card(blobs: Blobs, tid: str) -> dict[str, Any] | None:
    try:
        data = json.loads(blobs.get(f"{CARDS}{tid}.json") or b"")
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def write_card(blobs: Blobs, tid: str, record: dict[str, Any]) -> None:
    blobs.put(f"{CARDS}{tid}.json", json.dumps(record).encode())


def prepare(
    lib: Library,
    blobs: Blobs,
    cfg: DepthConfig,
    item: Item,
    tid: str,
    now: datetime,
    x_url: str = "",
) -> dict[str, Any]:
    """Write what this card's rungs will say to the chat bucket, and return that record. Called
    with the card's claim, before the card goes out: a button whose rung is not on file would
    answer "no longer on file".

    What an earlier card for the same ticket left there (a prediction he has answered, a
    recall question) is kept. `x_url` is where the card's "Post on X" leads (xposts.for_card)."""
    link = not cfg.source_button
    vet = lib.latest_payload("vet", item.id)
    triage = lib.latest_payload("triage", item.id)
    brief = brief_for(lib, item.id)
    record = read_card(blobs, tid) or {}
    record.update(
        {
            "expires_at": utc_iso(now + TICKET_TTL),
            "title": _line(item.title, 200),
            "url": item.url,
            "one": one_minute(item, vet, triage, link=link),
            "five": five_minutes(item, brief, link=link) if brief else "",
            "source_button": bool(cfg.source_button),
            "x": x_url,
        }
    )
    write_card(blobs, tid, record)
    return record


# ---- the chat service's side: one tap -----------------------------------------------------------


@dataclass(frozen=True)
class Tap:
    """What the chat service does about a tap: a toast, and then either nothing, a new silent
    message under the tapped one ("send"), or the tapped message rewritten ("replace")."""

    toast: str
    action: str = ""
    text: str = ""
    keyboard: Keyboard | None = None


def parse_callback(data: str) -> tuple[str, str] | None:
    """(code, ticket) when `data` is one of this module's buttons, else None."""
    code, _, tid = data.partition(":")
    if code in CODES and _TICKET.fullmatch(tid):
        return code, tid
    return None


def brier(p: float, truth: bool) -> float:
    return (p - (1.0 if truth else 0.0)) ** 2


def _tally(blobs: Blobs) -> tuple[int, float]:
    try:
        data = json.loads(blobs.get(TALLY) or b"")
        n, total = int(data["n"]), float(data["sum"])
    except (ValueError, KeyError, TypeError):
        return 0, 0.0
    # Finish an interrupted card write before another answer can advance the tally.
    if tid := data.get("pending"):
        record = read_card(blobs, tid)
        if record and isinstance(record.get("predict"), dict):
            record["predict"]["p"] = data["p"]
            write_card(blobs, tid, record)
        blobs.put(TALLY, json.dumps({"n": n, "sum": total}).encode())
    return n, total


def reveal_text(predict: dict[str, Any], p: float, n: int, total: float) -> str:
    """What replaces a prediction card once he has answered: the answer, his score, his record
    so far, the paper's own sentence, and under a rule the card he would otherwise have got."""
    truth = bool(predict.get("truth"))
    score = brier(p, truth)
    lines = [
        f"“{_line(predict.get('statement'), 400)}”",
        f"{'True' if truth else 'False'}. You said {p:.0%} true: Brier {score:.2f} "
        f"(always saying 50% scores {COIN:.2f}; lower is better).",
        f"Your record: {n} prediction{'s' if n != 1 else ''}, mean Brier {total / n:.2f}.",
    ]
    if quote := _line(predict.get("quote"), 400):
        lines.append(f"{predict.get('quote_from') or 'In the paper’s words'}: “{quote}”")
    if case := _case_against(predict, p, truth):
        lines += ["", case]
    head = "\n".join(lines)
    card = str(predict.get("card") or "").strip()
    room = MAX_REVEAL_CHARS - len(head) - 2
    if len(card) > room:  # keep the end, where the link is
        body, _, last = card.rpartition("\n")
        if len(last) + 3 > room:
            card = _cut(card, room)
        else:
            card = f"{body[: room - len(last) - 3].rstrip()} …\n{last}"
    return head + (f"\n\n{card}" if card else "")


def _case_against(predict: dict[str, Any], p: float, truth: bool) -> str:
    """The argument against the side he took, written before the answer was known. At 50% he
    took none, and gets the case for what turned out to be so."""
    cases = predict.get("against")
    if not isinstance(cases, dict):
        return ""
    side = (not truth) if p == 0.5 else p > 0.5
    case = _line(cases.get("true" if side else "false"), 400)
    if not case:
        return ""
    if p == 0.5:
        head = "The case for what came out"
    elif side == truth:
        head = "The best case against you, which lost this time"
    else:
        head = "The case against your guess"
    return f"{head} (my argument from before the run, not a finding): {case}"


def take_tap(blobs: Blobs, code: str, tid: str, *, now: datetime | None = None) -> Tap:
    """the owner tapped one of this module's buttons. No library and no model: everything said here
    was written to the bucket by the job that sent the card."""
    now = now or datetime.now(UTC)
    if code in PROBS:
        with _PREDICTIONS:
            return _take_tap(blobs, code, tid, now, _tally(blobs))
    return _take_tap(blobs, code, tid, now, None)


def _take_tap(
    blobs: Blobs, code: str, tid: str, now: datetime, tally: tuple[int, float] | None
) -> Tap:
    record = read_card(blobs, tid)
    try:
        expires = datetime.fromisoformat(str((record or {})["expires_at"]))
    except (KeyError, ValueError):
        return Tap("That one is no longer on file")
    assert record is not None
    if now >= expires:
        return Tap("Too old to open now")
    stamp = int(now.timestamp() * 1000)

    def note() -> None:
        blobs.put(f"{TAPS}{tid}/{stamp:013d}-{code}", b"", if_absent=True)

    if code in RUNGS:
        rung = RUNGS[code]
        text = str(record.get("url" if rung == "source" else rung) or "")
        if not text:
            return Tap("Nothing more on file for this one")
        note()
        if rung == "source":
            return Tap("The source", "send", text, None)
        return Tap(
            "1 minute" if rung == "one" else "5 minutes",
            "send",
            text,
            card_keyboard(tid, rung, record),
        )
    if code in PROBS:
        predict = record.get("predict")
        if not isinstance(predict, dict) or "truth" not in predict:
            return Tap("Nothing to predict here")
        assert tally is not None
        n, total = tally
        if predict.get("p") is not None:
            # The buttons are still there, so the message was never rewritten: show it now, or
            # the card behind the question would stay hidden for good.
            p, toast = float(predict["p"]), "Already answered: your first answer stands"
            if not n:
                n, total = 1, brier(p, bool(predict["truth"]))
        else:
            # The previous turn may have stopped between saving the tap and saving the card.
            first = next(
                (
                    m[3]
                    for name in sorted(blobs.list(f"{TAPS}{tid}/"))
                    if (m := _TAP.fullmatch(name)) and m[3] in PROBS
                ),
                None,
            )
            p = PROBS[first or code]
            toast = "Already answered: your first answer stands" if first else f"You said {p:.0%}"
            if not first:
                note()  # first: this is what the library counts
            n, total = n + 1, total + brier(p, bool(predict["truth"]))
            score = {"n": n, "sum": round(total, 6)}
            blobs.put(TALLY, json.dumps({**score, "pending": tid, "p": p}).encode())
            record["predict"] = {**predict, "p": p}
            write_card(blobs, tid, record)
            blobs.put(TALLY, json.dumps(score).encode())
        keyboard = card_keyboard(tid, "hook", record) if predict.get("rateable") else None
        return Tap(toast, "replace", reveal_text(record["predict"], p, n, total), keyboard)
    recall = record.get("recall")
    if not isinstance(recall, dict) or not recall.get("answer"):
        return Tap("Nothing to recall here")
    above = str(recall.get("head") or "A week ago you rated this useful:")
    head = f"{above}\n{record.get('title', '')}"
    if code == RECALL_SHOW:
        note()
        buttons = [
            [{"text": GRADE_WORDS[g], "callback_data": f"{c}:{tid}"} for c, g in GRADES.items()]
        ]
        return Tap(
            "Here it is",
            "replace",
            f"{head}\n\n{recall['answer']}\n\nHow much of that did you have?",
            buttons,
        )
    note()
    grade = GRADES[code]
    after = recall.get("after")
    again = str(after.get(grade) or "") if isinstance(after, dict) else ""
    return Tap(
        f"Noted: {GRADE_WORDS[grade].lower()}",
        "replace",
        f"{head}\n\n{recall['answer']}\n\nYou said: {GRADE_WORDS[grade].lower()}."
        + (f" {again}" if again else ""),
        card_keyboard(tid, "hook", record),
    )


# ---- the job's side again: taps into the library ------------------------------------------------


def _recall_row(lib: Library, item_id: str, tapped: str) -> tuple[str, int | None]:
    """Which question about a find a tap answers: the last one asked before it. A find keeps its
    ticket from one asking to the next, so the ticket alone cannot say."""
    for table in ("recall_repeats", "recalls"):
        row = lib.db.execute(
            f"SELECT id FROM {table} WHERE item_id = ? AND asked_at <= ? ORDER BY id DESC LIMIT 1",
            (item_id, tapped),
        ).fetchone()
        if row is not None:
            return table, int(row["id"])
    return "recalls", None


def sync_taps(lib: Library, blobs: Blobs | None) -> dict[str, Any] | None:
    """Record the taps not seen before. None when there is no chat bucket.

    Every object read is written to `depth_taps` with what became of it, so it is looked at
    once. A prediction is scored on his first tap; a recall keeps his latest grade."""
    if blobs is None:
        return None
    seen = {r["name"] for r in lib.db.execute("SELECT name FROM depth_taps")}
    fresh = [n for n in blobs.list(TAPS) if n not in seen]
    items = {
        r["ticket"]: r["item_id"]
        for r in lib.db.execute("SELECT ticket, item_id FROM rating_tickets")
    }
    asked = {
        r["ticket"]: r["item_id"] for r in lib.db.execute("SELECT ticket, item_id FROM predictions")
    }
    out: dict[str, Any] = {"read": 0, "rungs": 0, "predicted": 0, "recalled": 0, "rejected": {}}
    taps: list[tuple[str, str, str | None, str | None]] = []
    for name in fresh:
        m = _TAP.match(name)
        taps.append((m.group(2), name, m.group(1), m.group(3)) if m else ("", name, None, None))
    for stamp, name, tid, code in sorted(taps)[:MAX_TAPS_PER_SYNC]:
        out["read"] += 1
        tapped = utc_iso(datetime.fromtimestamp(int(stamp) / 1000, UTC)) if stamp else None
        item_id = items.get(tid or "") or asked.get(tid or "")
        if code not in CODES:
            outcome = "not a tap"
        elif code in PROBS:
            if tid not in asked:
                outcome = "unknown ticket"
            else:
                with lib.db:
                    done = lib.db.execute(
                        "UPDATE predictions SET p = ?, answered_at = ? "
                        "WHERE ticket = ? AND (p IS NULL OR answered_at > ?)",
                        (PROBS[code], tapped, tid, tapped),
                    ).rowcount
                outcome = "predicted" if done else "a later answer"
                out["predicted"] += int(bool(done))
        elif tid not in items:
            outcome = "unknown ticket"
        elif code in RUNGS:
            outcome = RUNGS[code]
            out["rungs"] += 1
        else:
            table, row = _recall_row(lib, str(item_id), tapped or "")
            with lib.db:
                if code == RECALL_SHOW:
                    done = lib.db.execute(
                        f"UPDATE {table} SET shown_at = ? WHERE id = ? AND shown_at IS NULL",
                        (tapped, row),
                    ).rowcount
                    outcome = "recall shown" if done else "shown before"
                else:
                    done = lib.db.execute(
                        f"UPDATE {table} SET grade = ?, graded_at = ? WHERE id = ? "
                        "AND (graded_at IS NULL OR graded_at <= ?)",
                        (GRADES[code or ""], tapped, row, tapped),
                    ).rowcount
                    if done:
                        outcome = "recall graded"
                    elif row is not None:
                        outcome = "older grade"
                    else:
                        outcome = "unknown ticket"
                    out["recalled"] += int(bool(done))
        if outcome in ("not a tap", "unknown ticket"):
            out["rejected"][outcome] = out["rejected"].get(outcome, 0) + 1
        with lib.db:
            lib.db.execute(
                "INSERT INTO depth_taps (name, ticket, code, item_id, tapped_at, outcome, seen_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (name, tid, code, item_id, tapped, outcome, utc_iso(datetime.now(UTC))),
            )
    return out


# ---- what the record says -----------------------------------------------------------------------


def reached(lib: Library, since: datetime | None = None) -> dict[str, str]:
    """For each item he went below the hook on: the deepest rung he reached."""
    out: dict[str, str] = {}
    for r in lib.db.execute(
        "SELECT item_id, outcome, tapped_at FROM depth_taps "
        "WHERE item_id IS NOT NULL AND outcome IN ('one', 'five', 'source')"
    ):
        if since is not None and str(r["tapped_at"] or "") < utc_iso(since):
            continue
        if ORDER.index(r["outcome"]) > ORDER.index(out.get(r["item_id"], "hook")):
            out[r["item_id"]] = r["outcome"]
    return out


def prediction_record(lib: Library) -> dict[str, Any]:
    """His predictions so far, scored the way the avatar's own forecasts are: the mean Brier
    score, beside what saying 50% every time would have scored."""
    rows = lib.db.execute("SELECT p, truth FROM predictions WHERE p IS NOT NULL").fetchall()
    n = len(rows)
    total = sum(brier(float(r["p"]), bool(r["truth"])) for r in rows)
    asked = lib.db.execute("SELECT COUNT(*) AS n FROM predictions").fetchone()["n"]
    return {"asked": int(asked), "answered": n, "brier": round(total / n, 4) if n else None}


def recall_line(lib: Library) -> str:
    """What he still had of the finds he called useful: a week later, and when one he had lost
    came back. Two numbers, because the second question is asked only about what he missed."""

    def count(table: str) -> tuple[int, int]:
        r = lib.db.execute(
            f"SELECT COUNT(*) AS n, COALESCE(SUM(grade = 'had_it'), 0) AS had FROM {table} "
            "WHERE grade IS NOT NULL"
        ).fetchone()
        return int(r["had"]), int(r["n"])

    (had, n), (back, m) = count("recalls"), count("recall_repeats")
    if not n:
        return ""
    line = f"Of {n} finds you rated useful, you still had {had} when first asked"
    return line + (f", and {back} of {m} when one you had missed came back." if m else ".")


def summary_line(lib: Library, now: datetime, days: float = 7.0) -> str:
    """One line for the digest: how deep he went this week, and his prediction record."""
    deep = reached(lib, now - timedelta(days=days))
    by = {rung: sum(1 for r in deep.values() if r == rung) for rung in ORDER[1:]}
    rec = prediction_record(lib)
    parts = []
    if deep:
        went = ", ".join(
            f"{n} to {word}"
            for word, n in (
                ("the 1-minute card", by["one"]),
                ("the 5-minute brief", by["five"]),
                ("the source", by["source"]),
            )
            if n
        )
        parts.append(f"Past the hook on {len(deep)} cards in {days:g} days ({went}).")
    if rec["answered"]:
        parts.append(
            f"Your predictions: {rec['answered']}, mean Brier {rec['brier']:.2f} "
            f"(50% every time scores {COIN:.2f})."
        )
    if line := recall_line(lib):
        parts.append(line)
    return " ".join(parts)
