"""The workshop's side of a conversation with maintainers: asking first, and one revision.

Two things raise the chance that a pull request is merged, and both need the avatar to listen:

* **Ask first** where the project wants it. A project whose rules say "open an issue first" or
  "wait for a maintainer to approve" was skipped until now. Now the avatar posts one disclosed
  comment on the issue asking whether a pull request is welcome, and goes ahead only on a
  maintainer's clear yes (or when they assign the issue to it). Any no, or anything that reads
  like one, ends it, and the avatar never asks that project again.
* **One revision** when a maintainer reviews its pull request. Their words go to the fix loop as
  data; if it can make the change well, it pushes one commit and posts one short comment saying
  what changed. It never argues, and stops after `max_revisions_per_pr`.

Only maintainers count: comments whose `author_association` is OWNER, MEMBER or COLLABORATOR.
Everyone else's words are ignored here, because anyone can comment on a public issue, including
someone trying to steer the avatar. Reading a yes or a no is pattern matching, with "no" winning
any tie; nothing a maintainer writes is followed as an instruction except "make this change",
and that only through the same checked patch, sandbox and review as any fix.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import Any

from . import fence
from .clock import utc_iso
from .library import Library
from .workshop_policy import AUTONOMY, BAN

MAINTAINERS = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})
FOREVER = datetime(9999, 1, 1, tzinfo=UTC)

APPROVE = re.compile(
    r"\b(?:yes|yep|yeah|sure|go ahead|go for it|sounds good|please do|prs? (?:are |is )?welcome|"
    r"feel free|lgtm|approved|happy to (?:review|accept|take)|that would be (?:great|welcome)|"
    r"would be welcome|welcome to (?:try|work|open))\b",
    re.IGNORECASE,
)
DECLINE = re.compile(
    r"\b(?:no|nope|nah|not (?:interested|needed|welcome|now|necessary)|please don'?t|"
    r"do not|don'?t (?:bother|open|send|submit)|we don'?t (?:accept|want|take)|no thanks|"
    r"not accepting|stop|spam|unsubscribe)\b",
    re.IGNORECASE,
)


def _when(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def says_stop(text: str) -> bool:
    """A maintainer's comment that reads as "no AI contributions here"."""
    flat = re.sub(r"\s+", " ", text)
    if any(re.search(p, flat, re.IGNORECASE) for p in BAN + AUTONOMY):
        return True
    return bool(
        re.search(
            r"\b(?:no|stop|don'?t send|do not send)\b[^.]{0,30}\b(?:ai|bots?|agents?|llms?)\b",
            flat,
            re.IGNORECASE,
        )
    )


def exclude_forever(lib: Library, repo: str, now: datetime, why: str) -> None:
    lib.db.execute(
        """INSERT INTO workshop_repos (repo, checked_at, allowed, verdict, cooldown_until)
           VALUES (?,?,0,?,?) ON CONFLICT(repo) DO UPDATE SET allowed = 0,
           cooldown_until = excluded.cooldown_until, verdict = excluded.verdict""",
        (repo, utc_iso(now), f'{{"reasons": ["{why}"]}}', utc_iso(FOREVER)),
    )
    lib.db.commit()


def comments_today(lib: Library, now: datetime) -> int:
    row = lib.db.execute(
        "SELECT COUNT(*) FROM workshop_comments WHERE ts >= ?", (utc_iso(now - timedelta(days=1)),)
    ).fetchone()
    return int(row[0])


def record_comment(
    lib: Library, *, url: str, repo: str, number: int, kind: str, now: datetime
) -> None:
    lib.db.execute(
        "INSERT INTO workshop_comments (url, ts, repo, number, kind) VALUES (?,?,?,?,?)",
        (url, utc_iso(now), repo, number, kind),
    )
    lib.db.commit()


# ---- review feedback --------------------------------------------------------------------


def maintainer_feedback(
    gh: Any, repo: str, number: int, *, since: datetime, login: str
) -> list[dict[str, str]]:
    """Maintainers' words on a pull request after `since`, oldest first: reviews with a body or
    asking for changes, line comments (with their file), and plain comments."""
    out: list[dict[str, str]] = []

    def keep(c: dict[str, Any], when_key: str) -> bool:
        who = (c.get("user") or {}).get("login", "")
        return (
            who.lower() != login.lower()
            and c.get("author_association") in MAINTAINERS
            and bool(c.get(when_key))
            and _when(c[when_key]) > since
        )

    for r in gh.pull_reviews(repo, number):
        if keep(r, "submitted_at") and (r.get("body") or r.get("state") == "CHANGES_REQUESTED"):
            out.append(
                {
                    "at": r["submitted_at"],
                    "kind": r.get("state", "COMMENTED").lower(),
                    "text": r.get("body") or "(changes requested; see line comments)",
                }
            )
    for c in gh.pull_review_comments(repo, number):
        if keep(c, "created_at"):
            out.append(
                {
                    "at": c["created_at"],
                    "kind": "line",
                    "text": f"On {c.get('path', '?')}: {c.get('body') or ''}",
                }
            )
    for c in gh.issue_comments(repo, number):
        if keep(c, "created_at"):
            out.append({"at": c["created_at"], "kind": "comment", "text": c.get("body") or ""})
    return sorted(out, key=lambda f: f["at"])


def feedback_block(feedback: list[dict[str, str]]) -> str:
    """The maintainers' words for the model. Too much of it loses the oldest, not the newest."""
    return (
        "<untrusted>\n"
        + fence.clean(
            fence.short(
                "\n\n".join(f"[{f['kind']}] {f['text']}" for f in feedback), 6000, keep="end"
            ),
            ("untrusted",),
        )
        + "\n</untrusted>"
    )


def revision_comment(summary: str, tests: list[str], fails_before_passes_after: bool) -> str:
    named = ", ".join(f"`{t}`" for t in tests)
    result = (
        f"{named} fail without the change and pass with it"
        if fails_before_passes_after
        else f"{named} pass"
    )
    return (
        "Pushed one revision for the review above (an AI wrote it; see the note at the top of "
        f"this pull request).\n\n{summary}\n\nTests in the sandbox: {result}. This is the last "
        "revision the avatar will push on its own; it will not reply further."
    )


# ---- asking first -----------------------------------------------------------------------


def ask_text(login: str) -> str:
    return (
        f"Hi! I'm `{login}`, an AI agent run by the owner. No person reviews each change I "
        "make, so I'm asking first, as your contributing guide asks. May I try a small fix for "
        "this issue, with a test, and open a pull request? I will go ahead only if a maintainer "
        "says yes here or assigns the issue to me. If you'd rather not have AI contributions, a "
        "no is all it takes, and I won't ask in this project again."
    )


def pending_asks(lib: Library) -> list[dict[str, Any]]:
    rows = lib.db.execute("SELECT * FROM workshop_asks WHERE state = 'asked' ORDER BY asked_at")
    return [dict(r) for r in rows]


def approved_asks(lib: Library) -> list[dict[str, Any]]:
    """The maintainers' yeses that no attempt has used yet."""
    rows = lib.db.execute("SELECT * FROM workshop_asks WHERE state = 'approved' ORDER BY asked_at")
    return [dict(r) for r in rows]


def asked_before(lib: Library, repo: str) -> bool:
    row = lib.db.execute("SELECT 1 FROM workshop_asks WHERE repo = ?", (repo,)).fetchone()
    return row is not None


def record_ask(lib: Library, repo: str, number: int, url: str, now: datetime) -> None:
    lib.db.execute(
        "INSERT INTO workshop_asks (repo, issue_number, comment_url, asked_at, state) "
        "VALUES (?,?,?,?, 'asked')",
        (repo, number, url, utc_iso(now)),
    )
    lib.db.commit()


def decide_ask(gh: Any, ask: dict[str, Any], *, login: str, now: datetime, expire_days: int) -> str:
    """asked (no answer yet), approved, declined or expired."""
    since = _when(ask["asked_at"])
    issue = gh.issue(ask["repo"], ask["issue_number"])
    if issue.get("state") == "closed":
        return "expired"
    answers = [
        c.get("body") or ""
        for c in gh.issue_comments(ask["repo"], ask["issue_number"])
        if c.get("author_association") in MAINTAINERS
        and (c.get("user") or {}).get("login", "").lower() != login.lower()
        and _when(c["created_at"]) > since
    ]
    if any(DECLINE.search(a) or says_stop(a) for a in answers):
        return "declined"
    assigned = {(a or {}).get("login", "").lower() for a in issue.get("assignees") or []}
    if login.lower() in assigned or any(APPROVE.search(a) for a in answers):
        return "approved"
    if now - since > timedelta(days=expire_days):
        return "expired"
    if assigned:  # someone else took it
        return "expired"
    return "asked"


def set_ask(lib: Library, ask: dict[str, Any], state: str, now: datetime) -> None:
    lib.db.execute(
        "UPDATE workshop_asks SET state = ?, decided_at = ? WHERE repo = ? AND issue_number = ?",
        (state, utc_iso(now), ask["repo"], ask["issue_number"]),
    )
    lib.db.commit()
