"""The avatar's workshop: small, disclosed pull requests to open-source projects in the owner's fields.

One run (docs/workshop.md):

1. Check every pull request it has open. A merge is the reward (avatar-drives: contribution that
   someone else chose to keep). A close without merge puts that project on a long cooldown.
2. Stop if the limits say so: STOP, too many open, today's or this week's quota used, or the last
   few pull requests were all closed (the avatar is doing something wrong; the owner is told).
3. Find open issues that maintainers have marked for outside help ("good first issue", "help
   wanted") in Python projects on the owner's topics, unassigned, with no linked pull request and
   nobody saying they are on it.
4. Read each project's own rules (workshop_policy.py) and skip any that do not accept this kind
   of contribution.
5. Run the fix loop (workshop_agent.py), with tests in the sandbox. Open a pull request only if
   the tests pass and its own strict review says ship.

The pull request comes from the avatar's account (`avatar-account`), says at the top that an AI
wrote it and that the owner is responsible, and tells maintainers how to opt out. The avatar never
replies in threads, argues, reopens, pings anyone, or writes about a maintainer anywhere.
"""

from __future__ import annotations

import json
import math
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from . import caps
from . import workshop_talk as talk
from .clock import utc_iso
from .errtext import error_text
from .evaluate import wilson
from .failkind import classify
from .library import Library
from .modelconfig import ModelSpec
from .settings import SECTIONS, load_yaml, validated
from .workshop_agent import Fix, Issue
from .workshop_policy import POLICY_FILES, Verdict, judge

ACCOUNT = "avatar-account"
OWNER_OWNERS = frozenset({"owner", ACCOUNT})
CLAIMED = re.compile(
    r"\b(?:i'?d like to|can i|could i|may i|i'?ll|i will|i am|i'm|let me)\s+(?:work on|take|pick up|"
    r"fix|tackle|handle|submit)|\bworking on (?:this|it)\b|\bassign (?:this|it) to me\b|"
    r"\b(?:opened|submitted|raised|created) (?:a )?(?:pr|pull request)\b",
    re.IGNORECASE,
)
_BRANCH = re.compile(r"fix-issue-(\d+)-\d{12}")  # as open_pull_request names them
LOOK_BACK_DAYS = 14  # for a pull request that no run wrote down
HUMAN_BOX = re.compile(
    r"^(\s*[-*]\s*)\[[xX]\](.*\b(?:i have|i've|i read|manually|personally|signed|agree|cla|dco|human)\b.*)$",
    re.IGNORECASE | re.MULTILINE,
)


class WorkshopModel(ModelSpec):
    model: str = "claude-sonnet-5-5"
    effort: Literal["low", "medium", "high"] = "medium"
    max_output_tokens: int = Field(default=6000, ge=256, le=8000)


class Topic(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    query: str  # GitHub issue search words


class WorkshopConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    login: str = ACCOUNT
    model: WorkshopModel = Field(default_factory=WorkshopModel)
    topics: list[Topic] = Field(default_factory=list)
    labels: list[str] = Field(default_factory=lambda: ["good first issue", "help wanted"])
    language: str = "Python"
    min_stars: int = Field(default=50, ge=0)
    max_issue_age_days: int = Field(default=365, ge=7)
    max_issue_comments: int = Field(default=12, ge=0)
    candidates_per_run: int = Field(default=8, ge=1, le=30)
    attempts_per_run: int = Field(default=1, ge=1, le=3)
    # Limits. caps.py holds the ceilings; these can only be lower.
    max_prs_per_day: int = Field(default=1, ge=0, le=caps.WORKSHOP_MAX_PRS_PER_DAY)
    max_prs_per_week: int = Field(default=3, ge=0, le=caps.WORKSHOP_MAX_PRS_PER_WEEK)
    max_open_prs: int = Field(default=2, ge=0, le=caps.WORKSHOP_MAX_OPEN_PRS)
    max_usd_per_attempt: float = Field(default=0.75, ge=0, le=caps.WORKSHOP_MAX_USD_PER_ATTEMPT)
    max_usd_per_day: float = Field(default=1.00, ge=0, le=caps.WORKSHOP_MAX_USD_PER_DAY)
    max_tries: int = Field(default=3, ge=1, le=caps.WORKSHOP_MAX_SANDBOX_RUNS_PER_ATTEMPT)
    max_changed_files: int = Field(default=3, ge=1, le=caps.WORKSHOP_MAX_CHANGED_FILES)
    max_changed_lines: int = Field(default=120, ge=1, le=caps.WORKSHOP_MAX_CHANGED_LINES)
    min_review_confidence: float = Field(default=0.75, ge=0.5, le=1.0)
    # Behaviour toward projects.
    cooldown_days_after_close: int = Field(default=90, ge=30)
    days_between_prs_per_project: int = Field(default=30, ge=7)
    pause_after_closed_in_a_row: int = Field(default=3, ge=1, le=5)
    exclude_repos: list[str] = Field(default_factory=list)
    # Talking with maintainers (workshop_talk.py).
    ask_first: bool = True
    max_pending_asks: int = Field(default=3, ge=0, le=caps.WORKSHOP_MAX_PENDING_ASKS)
    ask_expire_days: int = Field(default=30, ge=7, le=90)
    max_revisions_per_pr: int = Field(default=1, ge=0, le=caps.WORKSHOP_MAX_REVISIONS_PER_PR)
    max_comments_per_day: int = Field(default=2, ge=0, le=caps.WORKSHOP_MAX_COMMENTS_PER_DAY)


def load_workshop_config(path: Path) -> WorkshopConfig:
    data = load_yaml(path)
    if "workshop" not in data:  # the settings at the top, without the section
        return validated(WorkshopConfig, data, path)
    return validated(WorkshopConfig, data, path, section="workshop", sections=SECTIONS["workshop"])


# ---- records ----------------------------------------------------------------------------


def prs_since(lib: Library, start: datetime) -> int:
    row = lib.db.execute(
        "SELECT COUNT(*) FROM workshop_prs WHERE opened_at >= ?", (utc_iso(start),)
    ).fetchone()
    return int(row[0])


def open_prs(lib: Library) -> list[dict[str, Any]]:
    rows = lib.db.execute("SELECT * FROM workshop_prs WHERE state = 'open' ORDER BY opened_at")
    return [dict(r) for r in rows]


def closed_in_a_row(lib: Library) -> int:
    """How many of the most recently resolved pull requests were closed without a merge."""
    n = 0
    for r in lib.db.execute(
        "SELECT state FROM workshop_prs WHERE state != 'open' ORDER BY state_at DESC"
    ):
        if r["state"] != "closed":
            break
        n += 1
    return n


def spent_today(lib: Library, now: datetime) -> float:
    from .clock import ET

    day = now.astimezone(ET).replace(hour=0, minute=0, second=0, microsecond=0)
    row = lib.db.execute(
        "SELECT COALESCE(SUM(usd), 0) FROM costs WHERE purpose = 'workshop' AND ts >= ?",
        (utc_iso(day),),
    ).fetchone()
    return float(row[0])


def attempted(lib: Library, repo: str, number: int) -> bool:
    row = lib.db.execute(
        "SELECT 1 FROM workshop_attempts WHERE repo = ? AND issue_number = ?", (repo, number)
    ).fetchone()
    return row is not None


def repo_blocked(lib: Library, repo: str, now: datetime, cfg: WorkshopConfig) -> str | None:
    row = lib.db.execute(
        "SELECT cooldown_until FROM workshop_repos WHERE repo = ?", (repo,)
    ).fetchone()
    if row and row["cooldown_until"] and row["cooldown_until"] > utc_iso(now):
        return f"cooling down until {row['cooldown_until'][:10]}"
    last = lib.db.execute(
        "SELECT MAX(opened_at) FROM workshop_prs WHERE repo = ?", (repo,)
    ).fetchone()[0]
    if last and last > utc_iso(now - timedelta(days=cfg.days_between_prs_per_project)):
        return "a pull request went to this project recently"
    if lib.db.execute(
        "SELECT 1 FROM workshop_prs WHERE repo = ? AND state = 'open'", (repo,)
    ).fetchone():
        return "a pull request to this project is still open"
    return None


def record_attempt(
    lib: Library,
    *,
    issue: Issue,
    topic: str,
    fix: Fix,
    now: datetime,
    status: str | None = None,
    pr_url: str | None = None,
) -> str:
    aid = uuid.uuid4().hex
    detail = {
        "tests": fix.tests,
        "tries": fix.tries,
        "review": fix.review,
        "sandbox": fix.sandbox.summary()[-3000:] if fix.sandbox else "",
        "fails_before_passes_after": bool(fix.sandbox and fix.sandbox.fails_before_passes_after),
    }
    lib.db.execute(
        "INSERT INTO workshop_attempts VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (
            aid,
            utc_iso(now),
            issue.repo,
            issue.number,
            issue.url,
            topic,
            status or fix.status,
            fix.reason[:1000],
            fix.usd,
            pr_url,
            json.dumps(detail),
        ),
    )
    lib.db.commit()
    return aid


def save_verdict(lib: Library, repo: str, v: Verdict, now: datetime) -> None:
    lib.db.execute(
        """INSERT INTO workshop_repos (repo, checked_at, allowed, verdict) VALUES (?,?,?,?)
           ON CONFLICT(repo) DO UPDATE SET checked_at=excluded.checked_at,
           allowed=excluded.allowed, verdict=excluded.verdict""",
        (repo, utc_iso(now), int(v.allowed), json.dumps(v.as_dict())),
    )
    lib.db.commit()


# ---- the reward -------------------------------------------------------------------------


def scoreboard(lib: Library) -> dict[str, Any]:
    """Merged pull requests are the reward. The rate is over resolved ones only, with a Wilson
    interval, because a handful of PRs says little and the interval shows how little."""
    counts = {
        r["state"]: int(r["n"])
        for r in lib.db.execute("SELECT state, COUNT(*) AS n FROM workshop_prs GROUP BY state")
    }
    merged, closed = counts.get("merged", 0), counts.get("closed", 0)
    lo, hi = wilson(merged, merged + closed)
    attempts = {
        r["status"]: int(r["n"])
        for r in lib.db.execute(
            "SELECT status, COUNT(*) AS n FROM workshop_attempts GROUP BY status"
        )
    }
    usd = lib.db.execute("SELECT COALESCE(SUM(usd), 0) FROM workshop_attempts").fetchone()[0]
    return {
        "merged": merged,
        "closed": closed,
        "open": counts.get("open", 0),
        "merge_rate_95": [round(lo, 3), round(hi, 3)],
        "attempts": attempts,
        "usd_total": round(float(usd), 2),
        "usd_per_merge": round(float(usd) / merged, 2) if merged else None,
    }


# ---- finding work -----------------------------------------------------------------------


@dataclass
class Candidate:
    repo: str
    number: int
    title: str
    url: str
    topic: str
    score: float
    raw: dict[str, Any]


def search_queries(cfg: WorkshopConfig, now: datetime) -> list[tuple[str, str]]:
    since = (now - timedelta(days=cfg.max_issue_age_days)).date().isoformat()
    out = []
    for t in cfg.topics:
        for label in cfg.labels:
            q = (
                f'{t.query} is:issue is:open label:"{label}" language:{cfg.language} '
                f"no:assignee archived:false -linked:pr comments:<={cfg.max_issue_comments} "
                f"updated:>={since}"
            )
            out.append((t.id, q))
    return out


def find_candidates(
    lib: Library, gh: Any, cfg: WorkshopConfig, now: datetime
) -> tuple[list[Candidate], dict[str, int]]:
    seen: dict[str, Candidate] = {}
    considered: set[str] = set()
    skipped: dict[str, int] = {}

    def skip(why: str) -> None:
        skipped[why] = skipped.get(why, 0) + 1

    for rank, (topic, q) in enumerate(search_queries(cfg, now)):
        try:
            items = gh.search_issues(q)
        except Exception:  # noqa: BLE001 - one failed search never ends the run
            skip("search failed")
            continue
        for it in items:
            if "pull_request" in it:
                continue
            repo = it["repository_url"].split("/repos/", 1)[1]
            owner = repo.split("/")[0].lower()
            key = f"{repo}#{it['number']}"
            if key in considered:
                continue
            considered.add(key)
            if owner in OWNER_OWNERS or repo in cfg.exclude_repos:
                skip("the owner's own or excluded")
                continue
            if attempted(lib, repo, it["number"]):
                skip("tried before")
                continue
            if (it.get("author_association") or "") == "NONE" and not it.get("labels"):
                skip("no maintainer signal")
                continue
            age_days = (now - datetime.fromisoformat(it["updated_at"].replace("Z", "+00:00"))).days
            score = 1.0 / (1 + rank) + 0.5 * math.exp(-age_days / 60) - 0.02 * it.get("comments", 0)
            seen[key] = Candidate(repo, it["number"], it["title"], it["html_url"], topic, score, it)
    ranked = sorted(seen.values(), key=lambda c: -c.score)
    return ranked, skipped


def claimed(comments: list[dict[str, Any]], now: datetime) -> bool:
    """Someone said they are on it in the last 60 days."""
    for c in comments:
        when = datetime.fromisoformat(c["created_at"].replace("Z", "+00:00"))
        if now - when < timedelta(days=60) and CLAIMED.search(c.get("body") or ""):
            return True
    return False


def read_policy(gh: Any, repo: str, meta: dict[str, Any]) -> Verdict:
    files: dict[str, str] = {}
    for path in POLICY_FILES:
        text = gh.file(repo, path)
        if text:
            files[path] = text[:60_000]
    # What the project does not say itself, its organisation may. One file does not stand in for
    # the other: a project with its own CONTRIBUTING.md is still under the owner's AI policy.
    have = " ".join(files).upper()
    org_files: tuple[str, ...] = () if "AI_POLICY" in have else ("AI_POLICY.md",)
    if "CONTRIBUTING" not in have:
        org_files += ("CONTRIBUTING.md", ".github/CONTRIBUTING.md")
    if org_files:
        org = repo.split("/")[0] + "/.github"
        for path in org_files:
            try:
                text = gh.file(org, path)
            except Exception:  # noqa: BLE001 - most owners have no .github repository
                text = None
            if text:
                files["org:" + path] = text[:60_000]
    return judge(meta, files)


# ---- the pull request -------------------------------------------------------------------


def disclosure(cfg: WorkshopConfig, model_id: str) -> str:
    return (
        f"> **An AI wrote this pull request.** It comes from `{cfg.login}`, the open-source "
        "workshop of the owner's AI avatar, which works without a person reviewing each "
        f"change (model: {model_id}). the owner is responsible for it. The tests below ran in "
        "an isolated sandbox. If you would rather not get AI pull requests, close this one: the "
        f"avatar will not send this project another for {cfg.cooldown_days_after_close} days, "
        "and a line in CONTRIBUTING.md or AI_POLICY.md saying so stops it for good. If you ask "
        f"for changes it will try {cfg.max_revisions_per_pr} revision(s) and then stop; it will "
        "not argue."
    )


def pr_body(cfg: WorkshopConfig, model_id: str, issue: Issue, fix: Fix) -> str:
    tests = ", ".join(f"`{t}`" for t in fix.tests)
    sb = fix.sandbox
    if sb and sb.fails_before_passes_after:
        evidence = f"{tests} fail without this change and pass with it."
    else:
        evidence = f"{tests} pass with this change."
    parts = [
        disclosure(cfg, model_id),
        f"Fixes #{issue.number}",
        "## What changed\n\n" + (fix.summary or fix.title),
        "## How it was tested\n\n"
        + f"`python -m pytest` at {issue.base_sha[:12]} in a fresh virtualenv: {evidence}",
    ]
    if fix.template_answer:
        parts.append(HUMAN_BOX.sub(r"\1[ ]\2", fix.template_answer))
    return "\n\n".join(parts)


def commit_message(fix: Fix, issue: Issue, trailer: str, model_id: str, login: str) -> str:
    return (
        f"{fix.title}\n\nFixes #{issue.number}.\n\n"
        f"{trailer}: {model_id} (the owner's AI, github.com/{login})"
    )


# ---- one run ----------------------------------------------------------------------------


Notify = Callable[[str, str], None]


def _keep_pr(
    lib: Library,
    *,
    issue: Issue,
    url: str,
    attempt_id: str,
    opened: datetime,
    title: str,
    fork: str,
    branch: str,
) -> None:
    at = utc_iso(opened)
    lib.db.execute(
        """INSERT INTO workshop_prs (url, repo, number, attempt_id, opened_at, state, state_at,
           checked_at, title, fork, branch, base_sha, issue_number, feedback_seen)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            url,
            issue.repo,
            int(url.rstrip("/").rsplit("/", 1)[1]),
            attempt_id,
            at,
            "open",
            at,
            at,
            title,
            fork,
            branch,
            issue.base_sha,
            issue.number,
            at,
        ),
    )
    lib.db.commit()


def take_in_prs(
    lib: Library, gh: Any, now: datetime, cfg: WorkshopConfig, notify: Notify | None
) -> list[str]:
    """Write down its pull requests that no run did: GitHub's answer was lost, or the job was
    stopped before it could save. Until then they count toward no limit, and a maintainer who
    reviews one gets no answer."""
    since = (now - timedelta(days=LOOK_BACK_DAYS)).date().isoformat()
    ours = " ".join(f"-user:{owner}" for owner in sorted(OWNER_OWNERS))
    known = {r["url"] for r in lib.db.execute("SELECT url FROM workshop_prs")}
    found: list[str] = []
    try:
        for it in gh.search_issues(f"is:pr author:{cfg.login} created:>={since} {ours}"):
            url = it["html_url"]
            if url in known:
                continue
            repo = it["repository_url"].split("/repos/", 1)[1]
            pr = gh.pull(repo, it["number"])
            branch, fork = pr["head"]["ref"], pr["head"]["repo"]
            made = _BRANCH.fullmatch(branch)
            if made is None or fork is None:
                continue  # another lane's (bug_reports.py), or its fork is gone
            number = int(made.group(1))
            issue = Issue(
                repo=repo,
                number=number,
                title="",
                body="",
                url=f"https://github.com/{repo}/issues/{number}",
                clone_url=f"https://github.com/{repo}",
                base_sha=pr["base"]["sha"],
            )
            opened = datetime.fromisoformat(it["created_at"].replace("Z", "+00:00"))
            row = lib.db.execute(
                "SELECT id FROM workshop_attempts WHERE repo = ? AND issue_number = ? "
                "AND status = 'push_failed'",
                (repo, number),
            ).fetchone()
            if row:
                aid = str(row["id"])
                lib.db.execute(
                    "UPDATE workshop_attempts SET status = 'opened', pr_url = ? WHERE id = ?",
                    (url, aid),
                )
            else:
                aid = record_attempt(
                    lib, issue=issue, topic="found", fix=Fix("opened"), now=opened, pr_url=url
                )
            _keep_pr(
                lib,
                issue=issue,
                url=url,
                attempt_id=aid,
                opened=opened,
                title=it["title"],
                fork=fork["full_name"],
                branch=branch,
            )
            found.append(url)
            if notify:
                notify("Workshop: PR opened", f"{it['title']}\n{url}")
    except Exception:  # noqa: BLE001 - looked for again on the next run
        return found
    return found


def refresh_prs(
    lib: Library, gh: Any, now: datetime, cfg: WorkshopConfig, notify: Notify | None
) -> dict[str, int]:
    out = {"merged": 0, "closed": 0}
    for pr in open_prs(lib):
        try:
            data = gh.pull(pr["repo"], pr["number"])
        except Exception:  # noqa: BLE001
            continue
        state = "merged" if data.get("merged") else data.get("state", "open")
        when = data.get("merged_at") or data.get("closed_at") or utc_iso(now)
        lib.db.execute(
            "UPDATE workshop_prs SET checked_at = ?, state = ?, state_at = ? WHERE url = ?",
            (utc_iso(now), state, when if state != "open" else pr["state_at"], pr["url"]),
        )
        if state == "closed":
            until = utc_iso(now + timedelta(days=cfg.cooldown_days_after_close))
            lib.db.execute(
                """INSERT INTO workshop_repos (repo, checked_at, allowed, verdict, cooldown_until)
                   VALUES (?,?,0,'{}',?) ON CONFLICT(repo) DO UPDATE SET cooldown_until = ?""",
                (pr["repo"], utc_iso(now), until, until),
            )
        if state in out:
            out[state] += 1
            if notify:
                verb = "was merged" if state == "merged" else "was closed without a merge"
                notify(f"Workshop: PR {verb}", f"{pr['title']}\n{pr['url']}")
    lib.db.commit()
    return out


def _warn_expiry(lib: Library, expires: str, now: datetime, notify: Notify | None) -> None:
    """One push when the token is two weeks from expiring, so the workshop never just stops."""
    if expires == "never" or notify is None:
        return
    try:
        # GitHub's header reads like "2027-03-01 12:00:00 UTC".
        when = datetime.strptime(expires.replace(" UTC", ""), "%Y-%m-%d %H:%M:%S").replace(
            tzinfo=UTC
        )
    except ValueError:
        return
    if when - now > timedelta(days=14) or lib.get_cursor("workshop_token_warned") == expires:
        return
    lib.set_cursor("workshop_token_warned", expires)
    notify("Workshop token expiring", f"The avatar's GitHub token expires {expires}.")


def run_workshop(
    lib: Library,
    cfg: WorkshopConfig,
    *,
    gh: Any,
    sandbox: Any,
    chat: Any,
    ledger: Any,
    now: datetime | None = None,
    notify: Notify | None = None,
) -> dict[str, Any]:
    from .workshop_agent import WorkshopBudget

    now = now or datetime.now(UTC)
    result: dict[str, Any] = {"opened": [], "attempts": [], "skipped": {}, "said": []}
    if not cfg.enabled:
        return {"enabled": False}
    result["token"] = gh.check_token()
    _warn_expiry(lib, str(result["token"].get("expires", "never")), now, notify)
    result["found"] = take_in_prs(lib, gh, now, cfg, notify)
    result["refreshed"] = refresh_prs(lib, gh, now, cfg, notify)

    streak = closed_in_a_row(lib)
    if streak >= cfg.pause_after_closed_in_a_row:
        msg = (
            f"The last {streak} pull requests were closed without a merge. The workshop is "
            "paused until one of them is merged or the setting is changed."
        )
        if notify and result["refreshed"]["closed"]:
            notify("Workshop paused", msg)
        return result | {"paused": msg}
    today_left = cfg.max_usd_per_day - spent_today(lib, now)
    if today_left <= 0.05:
        return result | {"why": "today's workshop budget is spent"}

    def budget() -> WorkshopBudget:
        return WorkshopBudget(ledger, per_attempt=cfg.max_usd_per_attempt, today_left=today_left)

    # 1. A review on one of its pull requests comes first: that is the nearest thing to a merge.
    try:
        rev = revise_one(lib, gh, cfg, sandbox=sandbox, chat=chat, budget=budget(), now=now)
    except Exception as exc:  # noqa: BLE001
        if not classify(exc):
            raise
        return result | {"error": error_text(exc), "skipped": {}, "scoreboard": scoreboard(lib)}
    if rev:
        result["revision"] = rev
        today_left -= float(rev.get("usd", 0.0))
        if rev.get("comment"):
            result["said"].append(rev["comment"])

    # 2. Answers to its questions. A yes keeps until it can be used: a limit below may stop today.
    approved = check_asks(lib, gh, cfg, now)
    result["asks"] = {"approved": len(approved), "pending": len(talk.pending_asks(lib))}

    # 3. New work, inside the pull request limits.
    if len(open_prs(lib)) >= cfg.max_open_prs:
        return result | {"why": "enough pull requests are open", "scoreboard": scoreboard(lib)}
    if prs_since(lib, now - timedelta(days=1)) >= cfg.max_prs_per_day:
        return result | {"why": "today's pull request is sent", "scoreboard": scoreboard(lib)}
    if prs_since(lib, now - timedelta(days=7)) >= cfg.max_prs_per_week:
        return result | {"why": "this week's pull requests are sent", "scoreboard": scoreboard(lib)}
    if today_left <= 0.05:
        return result | {"why": "today's workshop budget is spent", "scoreboard": scoreboard(lib)}

    found, skipped = find_candidates(lib, gh, cfg, now)
    candidates = approved + found
    result["candidates"] = len(candidates)
    tries = 0
    asked_this_run = False
    for cand in candidates[: cfg.candidates_per_run + len(approved)]:
        if tries >= cfg.attempts_per_run:
            break
        was_approved = cand in approved
        why = repo_blocked(lib, cand.repo, now, cfg)
        if why:
            skipped[why] = skipped.get(why, 0) + 1
            continue
        if not was_approved and talk.asked_before(lib, cand.repo):
            skipped["asked this project already"] = skipped.get("asked this project already", 0) + 1
            continue
        meta = gh.repo(cand.repo)
        if int(meta.get("stargazers_count", 0)) < cfg.min_stars:
            skipped["too small"] = skipped.get("too small", 0) + 1
            continue
        verdict = read_policy(gh, cand.repo, meta)
        save_verdict(lib, cand.repo, verdict, now)
        if not verdict.allowed and not (was_approved and verdict.askable):
            if (
                verdict.askable
                and cfg.ask_first
                and not asked_this_run
                and len(talk.pending_asks(lib)) < cfg.max_pending_asks
                and talk.comments_today(lib, now) < cfg.max_comments_per_day
                and not claimed(gh.issue_comments(cand.repo, cand.number), now)
            ):
                try:
                    url = gh.comment(cand.repo, cand.number, talk.ask_text(cfg.login))
                except httpx.HTTPError as exc:
                    # Locked, or closed to newcomers. Written down, or this same issue would end
                    # every run from now on. A lost reply may have been posted: it counts as asked.
                    talk.record_ask(lib, cand.repo, cand.number, "", now)
                    if isinstance(exc, httpx.HTTPStatusError):
                        ask = {"repo": cand.repo, "issue_number": cand.number}
                        talk.set_ask(lib, ask, "expired", now)
                    skipped["could not ask there"] = skipped.get("could not ask there", 0) + 1
                    continue
                talk.record_ask(lib, cand.repo, cand.number, url, now)
                talk.record_comment(
                    lib, url=url, repo=cand.repo, number=cand.number, kind="ask", now=now
                )
                result["said"].append(url)
                asked_this_run = True
                continue
            for r in verdict.reasons:
                skipped[r] = skipped.get(r, 0) + 1
            continue
        comments = gh.issue_comments(cand.repo, cand.number)
        if not was_approved and claimed(comments, now):
            skipped["someone is on it"] = skipped.get("someone is on it", 0) + 1
            continue
        tries += 1
        try:
            out = attempt(lib, gh, cfg, cand, meta, verdict, comments, sandbox, chat, budget(), now)
        except Exception as exc:  # noqa: BLE001
            if not classify(exc):
                raise
            result["error"] = error_text(exc)  # an outage: the issue stays open to a later run
            break
        today_left -= float(out.get("usd", 0.0))
        if out["status"] == "no_budget":
            result["why"] = "the budget is spent"
            break
        if was_approved:
            talk.set_ask(lib, {"repo": cand.repo, "issue_number": cand.number}, "used", now)
        result["attempts"].append(out)
        if out["status"] == "opened":
            result["opened"].append(out["url"])
            if notify:
                notify("Workshop: PR opened", f"{out['title']}\n{out['url']}")
            break  # one pull request per run, whatever the quota
    result["skipped"] = skipped
    result["scoreboard"] = scoreboard(lib)
    return result


def attempt(
    lib: Library,
    gh: Any,
    cfg: WorkshopConfig,
    cand: Candidate,
    meta: dict[str, Any],
    verdict: Verdict,
    comments: list[dict[str, Any]],
    sandbox: Any,
    chat: Any,
    budget: Any,
    now: datetime,
) -> dict[str, Any]:
    """Fix one issue and, if the fix is ready, open its pull request. Always recorded."""
    from .workshop_agent import fix_issue

    branch = meta.get("default_branch", "main")
    sha = gh.head_sha(cand.repo, branch)
    issue = Issue(
        repo=cand.repo,
        number=cand.number,
        title=cand.title,
        body=cand.raw.get("body") or "",
        url=cand.url,
        clone_url=f"https://github.com/{cand.repo}",
        base_sha=sha,
        comments=[c.get("body") or "" for c in comments],
    )
    fix = fix_issue(
        issue=issue,
        tree=gh.tree(cand.repo, sha),
        read=lambda p: gh.file(cand.repo, p, ref=sha),
        chat=chat,
        model_id=cfg.model.model,
        budget=budget,
        sandbox=sandbox,
        max_tokens=cfg.model.max_output_tokens,
        max_tries=cfg.max_tries,
        max_files=cfg.max_changed_files,
        max_lines=cfg.max_changed_lines,
        min_confidence=cfg.min_review_confidence,
        template=verdict.template,
    )
    if fix.status == "budget" and not fix.usd:
        # Nothing was tried, so the issue stays open to a later run.
        return {"issue": cand.url, "status": "no_budget", "usd": 0.0}
    if fix.status != "ready":
        record_attempt(lib, issue=issue, topic=cand.topic, fix=fix, now=now)
        return {"issue": cand.url, "status": fix.status, "usd": fix.usd}
    try:
        url, fork, head = open_pull_request(gh, cfg, issue, fix, branch, verdict, now)
    except Exception as exc:  # noqa: BLE001 - recorded, and the issue is not retried
        fix.reason = f"{type(exc).__name__}: {exc}"[:500]
        record_attempt(lib, issue=issue, topic=cand.topic, fix=fix, now=now, status="push_failed")
        return {"issue": cand.url, "status": "push_failed", "usd": fix.usd}
    aid = record_attempt(
        lib, issue=issue, topic=cand.topic, fix=fix, now=now, status="opened", pr_url=url
    )
    _keep_pr(
        lib,
        issue=issue,
        url=url,
        attempt_id=aid,
        opened=now,
        title=fix.title,
        fork=fork,
        branch=head,
    )
    return {"issue": cand.url, "status": "opened", "usd": fix.usd, "url": url, "title": fix.title}


def check_asks(lib: Library, gh: Any, cfg: WorkshopConfig, now: datetime) -> list[Candidate]:
    """Settle pending questions. A no excludes the project for good; a yes becomes work, and is
    read again on every run until it was used: they may have closed the issue or changed their
    mind since."""
    approved: list[Candidate] = []
    old = utc_iso(now - timedelta(days=cfg.ask_expire_days))
    for ask in talk.approved_asks(lib) + talk.pending_asks(lib):
        if ask["state"] == "approved" and (ask["decided_at"] or "") < old:
            talk.set_ask(lib, ask, "expired", now)
            continue
        try:
            state = talk.decide_ask(
                gh, ask, login=cfg.login, now=now, expire_days=cfg.ask_expire_days
            )
            issue = gh.issue(ask["repo"], ask["issue_number"]) if state == "approved" else {}
        except Exception:  # noqa: BLE001 - try again next run
            continue
        if state != ask["state"]:
            talk.set_ask(lib, ask, state, now)
        if state == "declined":
            talk.exclude_forever(lib, ask["repo"], now, "a maintainer said no")
        if state == "approved":
            approved.append(
                Candidate(
                    ask["repo"],
                    ask["issue_number"],
                    issue.get("title", ""),
                    issue.get("html_url", ""),
                    "asked",
                    10.0,
                    issue,
                )
            )
    return approved


def _feedback_seen(lib: Library, url: str, until: str) -> None:
    lib.db.execute("UPDATE workshop_prs SET feedback_seen = ? WHERE url = ?", (until, url))
    lib.db.commit()


def revise_one(
    lib: Library,
    gh: Any,
    cfg: WorkshopConfig,
    *,
    sandbox: Any,
    chat: Any,
    budget: Any,
    now: datetime,
) -> dict[str, Any] | None:
    """Answer the oldest unanswered review with one revision, or record why not."""
    from .workshop_agent import fix_issue

    if cfg.max_revisions_per_pr == 0:
        return None
    for pr in open_prs(lib):
        if not pr.get("branch") or not pr.get("fork"):
            continue  # opened before revisions existed
        since = datetime.fromisoformat(pr.get("feedback_seen") or pr["opened_at"])
        try:
            feedback = talk.maintainer_feedback(
                gh, pr["repo"], pr["number"], since=since, login=cfg.login
            )
        except Exception:  # noqa: BLE001
            continue
        if not feedback:
            continue
        newest = max(f["at"] for f in feedback)
        if any(talk.says_stop(f["text"]) for f in feedback):
            _feedback_seen(lib, pr["url"], newest)
            talk.exclude_forever(lib, pr["repo"], now, "a maintainer asked for no AI pull requests")
            return {"pr": pr["url"], "status": "told_to_stop"}
        if pr["revisions"] >= cfg.max_revisions_per_pr:
            _feedback_seen(lib, pr["url"], newest)
            return {"pr": pr["url"], "status": "out_of_revisions"}
        if talk.comments_today(lib, now) >= cfg.max_comments_per_day:
            return {"pr": pr["url"], "status": "comment_cap"}  # unread still: tomorrow
        try:
            changed = gh.pull_files(pr["repo"], pr["number"])
            carry = {
                p: t for p in changed if (t := gh.file(pr["fork"], p, ref=pr["branch"])) is not None
            }
            issue_data = gh.issue(pr["repo"], pr["issue_number"])
            tree = gh.tree(pr["repo"], pr["base_sha"])
        except Exception:  # noqa: BLE001 - the review stays unread for the next run
            continue
        _feedback_seen(lib, pr["url"], newest)
        issue = Issue(
            repo=pr["repo"],
            number=pr["issue_number"],
            title=issue_data.get("title", ""),
            body=issue_data.get("body") or "",
            url=issue_data.get("html_url", ""),
            clone_url=f"https://github.com/{pr['repo']}",
            base_sha=pr["base_sha"],
        )
        try:
            fix = fix_issue(
                issue=issue,
                tree=tree,
                read=lambda p, _pr=pr, _c=carry: (
                    _c.get(p) or gh.file(_pr["fork"], p, ref=_pr["branch"])
                ),
                chat=chat,
                model_id=cfg.model.model,
                budget=budget,
                sandbox=sandbox,
                max_tokens=cfg.model.max_output_tokens,
                max_tries=cfg.max_tries,
                max_files=cfg.max_changed_files,
                max_lines=cfg.max_changed_lines,
                min_confidence=cfg.min_review_confidence,
                start_paths=list(carry)[: cfg.max_changed_files + 3],
                initial_feedback=talk.feedback_block(feedback),
                carry=carry,
            )
            if fix.status == "ready":
                _push_revision(gh, cfg, pr, fix)
        except Exception as exc:
            if classify(exc):
                # Nothing was answered: the review counts as unread again, for the next run.
                _feedback_seen(lib, pr["url"], since.isoformat())
            raise
        if fix.status == "budget" and not fix.usd:
            _feedback_seen(lib, pr["url"], since.isoformat())  # nothing was tried
            return {"pr": pr["url"], "status": "revision_no_budget", "usd": 0.0}
        status = "revised" if fix.status == "ready" else f"revision_{fix.status}"
        out: dict[str, Any] = {"pr": pr["url"], "status": status, "usd": fix.usd}
        if fix.status == "ready":
            # The commit is public, so it counts, whatever becomes of the comment.
            lib.db.execute(
                "UPDATE workshop_prs SET revisions = revisions + 1 WHERE url = ?", (pr["url"],)
            )
            lib.db.commit()
            text = talk.revision_comment(
                fix.summary, fix.tests, bool(fix.sandbox and fix.sandbox.fails_before_passes_after)
            )
            try:
                out["comment"] = gh.comment(pr["repo"], pr["number"], text)
            except httpx.HTTPError as exc:  # a locked conversation, or no answer
                out["no_comment"] = error_text(exc)
            else:
                talk.record_comment(
                    lib,
                    url=out["comment"],
                    repo=pr["repo"],
                    number=pr["number"],
                    kind="revision",
                    now=now,
                )
        record_attempt(
            lib, issue=issue, topic="revision", fix=fix, now=now, status=status, pr_url=pr["url"]
        )
        return out
    return None


def _push_revision(gh: Any, cfg: WorkshopConfig, pr: dict[str, Any], fix: Fix) -> None:
    """Put the revision on the pull request's branch. What GitHub refuses is written into `fix`;
    an outage is raised, and then nothing was pushed."""
    head = ""
    try:
        head = gh.head_sha(pr["fork"], pr["branch"])
        gh.push_commit(
            pr["fork"],
            branch=pr["branch"],
            base_sha=head,
            files=fix.files,
            message=f"{fix.title}\n\nRevision after review.\n\nAssisted-by: "
            f"{cfg.model.model} (the owner's AI, github.com/{cfg.login})",
            update=True,
        )
    except Exception as exc:  # noqa: BLE001 - told apart here
        if head and _moved(gh, pr, head):
            return  # only its answer got lost
        if classify(exc) in ("rate", "down"):
            raise
        fix.status, fix.reason = "push_failed", error_text(exc)


def _moved(gh: Any, pr: dict[str, Any], head: str) -> bool:
    """Whether the branch has a new commit. Yes if that cannot be told: nothing is pushed twice."""
    try:
        return bool(gh.head_sha(pr["fork"], pr["branch"]) != head)
    except httpx.HTTPError:
        return True


def open_pull_request(
    gh: Any, cfg: WorkshopConfig, issue: Issue, fix: Fix, base: str, v: Verdict, now: datetime
) -> tuple[str, str, str]:
    """Returns (pull request URL, fork, branch)."""
    fork = gh.fork(issue.repo)
    gh.sync_fork(fork, base)
    branch = f"fix-issue-{issue.number}-{now.strftime('%Y%m%d%H%M')}"
    gh.push_commit(
        fork,
        branch=branch,
        base_sha=issue.base_sha,
        files=fix.files,
        message=commit_message(fix, issue, v.commit_trailer, cfg.model.model, cfg.login),
    )
    pr = gh.open_pull(
        issue.repo,
        head=f"{cfg.login}:{branch}",
        base=base,
        title=fix.title,
        body=pr_body(cfg, cfg.model.model, issue, fix),
    )
    return str(pr["html_url"]), fork, branch
