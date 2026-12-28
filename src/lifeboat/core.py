"""Watchdog decision and safe-mode capture. Standard library only."""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

HEARTBEAT = "heartbeat.json"
STOP = "STOP"
STATE = "lifeboat/state.json"
MAX_AGE = timedelta(hours=36)  # a daily scout may be late; a day and a half is dead
OVERLAP = timedelta(days=1)
MAX_LOOKBACK = timedelta(days=14)
ARXIV_PAGE = 200
# 10,000 papers, the most arXiv pages through. Two weeks had 8,000 in December 2026.
ARXIV_MAX_PAGES = 50
ATOM = {"a": "http://www.w3.org/2005/Atom"}

Fetch = Callable[[str], bytes]


class Store(Protocol):
    def read(self, name: str) -> bytes | None: ...
    def write(self, name: str, data: bytes) -> None: ...


@dataclass
class Result:
    state: str  # stopped | never_ran | alive | dead
    exit_code: int
    detail: dict[str, Any] = field(default_factory=dict)


def http_get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "research-scout-lifeboat/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 - fixed https hosts
        return bytes(resp.read())


def _iso(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def fetch_arxiv(
    categories: list[str],
    since: datetime,
    fetch: Fetch,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    query = " OR ".join(f"cat:{c}" for c in categories)
    for page in range(ARXIV_MAX_PAGES):
        params = urllib.parse.urlencode(
            {
                "search_query": query,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
                "start": page * ARXIV_PAGE,
                "max_results": ARXIV_PAGE,
            }
        )
        root = ET.fromstring(fetch(f"https://export.arxiv.org/api/query?{params}"))
        entries = root.findall("a:entry", ATOM)
        reached_since = False
        for e in entries:

            def text(tag: str, e: ET.Element = e) -> str:
                el = e.find(tag, ATOM)
                return " ".join((el.text or "").split()) if el is not None else ""

            published = _iso(text("a:published"))
            if published < since:
                reached_since = True
                continue
            base_id = re.sub(r"v\d+$", "", text("a:id").rsplit("/abs/", 1)[-1])
            out.append(
                {
                    "id": f"arxiv:{base_id}",
                    "source": "arxiv",
                    "title": text("a:title"),
                    "abstract": text("a:summary"),
                    "authors": [
                        " ".join((n.text or "").split()) for n in e.findall("a:author/a:name", ATOM)
                    ],
                    "categories": [c.get("term", "") for c in e.findall("a:category", ATOM)],
                    "url": f"https://arxiv.org/abs/{base_id}",
                    "published": published.isoformat(),
                }
            )
        if reached_since or len(entries) < ARXIV_PAGE:
            return out
        sleep(3.0)  # arXiv asks for about 3 seconds between calls
    # Part of the gap must not be marked as captured: the next check tries again.
    raise RuntimeError(f"arXiv: {len(out)} papers did not reach back to {since.isoformat()}")


def fetch_github(queries: list[str], since: datetime, fetch: Fetch) -> list[dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    day = since.astimezone(UTC).date().isoformat()
    for q in queries:
        params = urllib.parse.urlencode(
            {"q": f"{q} created:>={day}", "sort": "stars", "order": "desc", "per_page": 30}
        )
        payload = json.loads(fetch(f"https://api.github.com/search/repositories?{params}"))
        for repo in payload.get("items", []):
            name, created = repo.get("full_name"), repo.get("created_at")
            if not name or not created or _iso(created) < since:
                continue
            found.setdefault(
                f"github:{name}",
                {
                    "id": f"github:{name}",
                    "source": "github",
                    "title": name,
                    "abstract": repo.get("description") or "",
                    "authors": [(repo.get("owner") or {}).get("login", "")],
                    "categories": list(repo.get("topics") or []),
                    "url": repo.get("html_url") or f"https://github.com/{name}",
                    "published": _iso(created).isoformat(),
                    "extra": {"stars": repo.get("stargazers_count", 0)},
                },
            )
    return list(found.values())


def run_watchdog(
    data: Store,
    control: Store,
    *,
    fetch: Fetch = http_get,
    now: datetime | None = None,
    max_age: timedelta = MAX_AGE,
    sleep: Callable[[float], None] = time.sleep,
) -> Result:
    now = now or datetime.now(UTC)

    # 1. the owner's stop switch beats everything, including this watchdog's reason to exist.
    if control.read(STOP) is not None:
        return Result("stopped", 0, {"note": "STOP is set; doing nothing"})

    # 2. Is the scout alive?
    raw = data.read(HEARTBEAT)
    if raw is None:
        return Result("never_ran", 0, {"note": "no heartbeat yet; nothing to recover"})
    try:
        hb = json.loads(raw)
        last = _iso(hb["ts"])
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        hb, last = {}, now - MAX_LOOKBACK
        problem: str | None = f"heartbeat unreadable: {type(exc).__name__}: {exc}"
    else:
        problem = None
        if now - last <= max_age:
            return Result("alive", 0, {"age_hours": round((now - last).total_seconds() / 3600, 1)})

    # 3. Dead. Capture what would otherwise scroll out of reach, from where we last captured.
    mark = data.read(STATE)
    try:
        resume = _iso(json.loads(mark)["captured_until"]) if mark else last
    except (ValueError, KeyError, TypeError, AttributeError):
        resume = last  # a damaged mark must not stop the capture
    since = max(resume - OVERLAP, now - MAX_LOOKBACK)
    captured: list[dict[str, Any]] = []
    errors: dict[str, str] = {}
    jobs: list[tuple[str, Callable[[], list[dict[str, Any]]]]] = [
        ("arxiv", lambda: fetch_arxiv(hb.get("arxiv_categories") or [], since, fetch, sleep)),
        ("github", lambda: fetch_github(hb.get("github_queries") or [], since, fetch)),
    ]
    counts: dict[str, int] = {}
    for name, job in jobs:
        try:
            items = job()
        except Exception as exc:  # noqa: BLE001 - one source failing must not sink the lifeboat
            errors[name] = f"{type(exc).__name__}: {exc}"
            continue
        counts[name] = len(items)
        captured.extend(items)

    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    if captured:
        body = "\n".join(json.dumps(i, sort_keys=True) for i in captured) + "\n"
        data.write(f"lifeboat/{stamp}.jsonl", body.encode())
    # Without a readable heartbeat nothing says what to watch, so nothing counts as captured.
    if counts and not errors and problem is None:
        data.write(STATE, json.dumps({"captured_until": now.isoformat()}).encode())

    detail: dict[str, Any] = {
        "detected_at": now.isoformat(),
        "last_heartbeat": hb.get("ts"),
        "age_hours": round((now - last).total_seconds() / 3600, 1),
        "last_run": {k: hb.get(k) for k in ("run_id", "status", "errors", "version")},
        "captured": counts,
        "capture_errors": errors,
        "problem": problem,
    }
    data.write(f"lifeboat/diagnosis-{stamp}.json", json.dumps(detail, indent=2).encode())
    # Non-zero on purpose: a dead scout must fail this job so the alert reaches the owner.
    return Result("dead", 1, detail)
