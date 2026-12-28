"""Who is behind an item: a looked-up record of the source, for the vetter.

the owner's rule is to vet the source as well as the work. From an abstract or a README alone the
vetter can say little about the source, and it is told not to guess reputations from names.
This gives it something checkable instead, for the few items that are escalated:

    an arXiv paper (or a post linking to one)   its authors' records in OpenAlex: how many
                                                works, how often cited, h-index, institution
    a repository (or a post linking to one)     its owner's GitHub account: age, followers,
                                                public repositories

OpenAlex is open data (CC0). Reading it needs no key: a filtered list call costs $0.0001
against a free daily allowance ($0.10 a day without a key, $1 with a free one; figures from
help.openalex.org, read 2026-12-19). A paper takes two calls. OPENALEX_API_KEY is used when
set, and is never required.

A record is evidence about the source, never about the work, and it can be wrong: OpenAlex
merges and splits authors by name, a new researcher has no record, and a preprint from
yesterday may not be indexed yet. So a missing record says nothing, and the prompt says so.
Failed lookups raise so callers can distinguish them from missing records.
"""

from __future__ import annotations

import os
import re
import time
from datetime import UTC, datetime
from typing import Any

import httpx

from .details import USER_AGENT, _repo, github_auth
from .failkind import ask_again_in
from .models import Item
from .papers import arxiv_id

OPENALEX = "https://api.openalex.org"
TRIES = 3
MAX_WAIT_S = 10.0
sleep = time.sleep  # tests put their own here
GITHUB_USER = "https://api.github.com/users/{login}"
MAX_AUTHORS = 6
MAX_CHARS = 1500


def _clean(text: object, limit: int = 80) -> str:
    """One short line of plain text: names come from strangers and end up in a prompt."""
    return re.sub(r"[<>\s]+", " ", str(text or "")).strip()[:limit]


class NoBudget(RuntimeError):
    """OpenAlex gives no more answers today."""


def ask_openalex(
    http: httpx.Client,
    url: str,
    params: dict[str, str] | None = None,
) -> httpx.Response:
    """One request to OpenAlex. "Too many in a second" is waited out. "The day's budget is spent"
    is not, since it comes back at midnight UTC, and is said in those words: without a key the
    budget belongs to the address, which on Cloud Run is shared with strangers."""
    key = os.environ.get("OPENALEX_API_KEY", "")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    for left in reversed(range(TRIES)):
        resp = http.get(url, params=params, headers=headers)
        if resp.status_code != 429:
            return resp
        wait = ask_again_in(httpx.HTTPStatusError("", request=resp.request, response=resp), 0, 1e6)
        if wait > MAX_WAIT_S or "daily_budget" in resp.text:
            whose = "this key" if key else "this shared address (no OPENALEX_API_KEY is set)"
            raise NoBudget(f"OpenAlex: 429, the free budget of {whose} is spent until 0:00 UTC")
        if not wait or not left:
            break
        sleep(wait)
    return resp


def _get(
    http: httpx.Client, url: str, params: dict[str, str] | None = None
) -> dict[str, Any] | None:
    if url.startswith(OPENALEX):
        resp = ask_openalex(http, url, params)
    else:
        headers = github_auth() if url.startswith("https://api.github.com/") else {}
        resp = http.get(url, params=params, headers=headers)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, dict):
        raise ValueError("Expected a source record object")
    return data


def _results(data: dict[str, Any] | None) -> list[dict[str, Any]]:
    if data is None:
        return []
    results = data.get("results")
    if not isinstance(results, list) or not all(isinstance(r, dict) for r in results):
        raise ValueError("Invalid OpenAlex results")
    return results


def paper_record(paper: str, http: httpx.Client) -> str:
    """The authors' records for an arXiv paper, or "" when OpenAlex does not know it."""
    paper = re.sub(r"v\d+$", "", paper)
    found = _get(
        http,
        f"{OPENALEX}/works",
        {
            "filter": f"doi:10.48550/arxiv.{paper}",
            "select": "id,cited_by_count,is_retracted,authorships",
            "per_page": "1",
        },
    )
    works = _results(found)
    if not works:
        return ""
    work = works[0]
    authorships = work["authorships"]
    if not isinstance(authorships, list):
        raise ValueError("Invalid OpenAlex authorships")
    ids = []
    for a in authorships[:MAX_AUTHORS]:
        aid = str(((a or {}).get("author") or {}).get("id") or "").rsplit("/", 1)[-1]
        if re.fullmatch(r"A\d+", aid):
            ids.append(aid)
    lines = []
    if work.get("is_retracted"):
        lines.append("OpenAlex marks this work as RETRACTED.")
    if ids:
        got = _get(
            http,
            f"{OPENALEX}/authors",
            {
                "filter": "openalex:" + "|".join(ids),
                "select": "id,display_name,works_count,cited_by_count,summary_stats,"
                "last_known_institutions",
                "per_page": "100",
            },
        )
        by_id = {str(a["id"]).rsplit("/", 1)[-1]: a for a in _results(got)}
        for aid in ids:  # in the paper's author order
            a = by_id.get(aid)
            if a is None:
                continue
            inst = (a.get("last_known_institutions") or [{}])[0] or {}
            h = (a.get("summary_stats") or {}).get("h_index")
            parts = [
                f"{int(a.get('works_count') or 0)} works",
                f"cited {int(a.get('cited_by_count') or 0)} times",
            ]
            if isinstance(h, int):
                parts.append(f"h-index {h}")
            if inst.get("display_name"):
                parts.append(f"last known at {_clean(inst['display_name'])}")
            lines.append(f"- {_clean(a.get('display_name'))}: " + ", ".join(parts))
    if not lines:
        return ""
    total = len(authorships)
    head = f"Authors' records in OpenAlex (first {len(ids)} of {total}; matched by name, can err):"
    return "\n".join([head, *lines])[:MAX_CHARS]


def owner_record(full_name: str, http: httpx.Client, now: datetime | None = None) -> str:
    """The GitHub account that owns a repository, or "" when GitHub does not know it."""
    login = full_name.split("/", 1)[0]
    if not re.fullmatch(r"[\w.-]{1,60}", login):
        raise ValueError("Invalid GitHub login")
    u = _get(http, GITHUB_USER.format(login=login))
    if u is None:
        return ""
    created = datetime.fromisoformat(str(u["created_at"]).replace("Z", "+00:00"))
    years = ((now or datetime.now(UTC)) - created).days / 365.25
    kind = "organisation" if u.get("type") == "Organization" else "user"
    parts = [
        f"{kind} account created {created.date().isoformat()} ({years:.1f} years ago)",
        f"{int(u.get('followers') or 0)} followers",
        f"{int(u.get('public_repos') or 0)} public repositories",
    ]
    if u.get("company"):
        parts.append(f"states company {_clean(u['company'])} (self-reported)")
    return (f"Repository owner on GitHub, {_clean(login)}: " + ", ".join(parts))[:MAX_CHARS]


class TrackRecord:
    """One looker-up for a whole run. Call it with an item; it returns text or ""."""

    def __init__(self, client: httpx.Client | None = None) -> None:
        self._http = client

    def __call__(self, item: Item) -> str:
        full_name = _repo(item)
        paper = arxiv_id(item) if full_name is None else None
        if full_name is None and paper is None:
            return ""
        if self._http is None:
            self._http = httpx.Client(timeout=20.0, headers={"User-Agent": USER_AGENT})
        if full_name is not None:
            return owner_record(full_name, self._http)
        assert paper is not None
        return paper_record(paper, self._http)
