"""GitHub source: public repositories matching the interest model's queries, found two ways.

    new      created since the last run, with at least `github_min_stars` stars
    rising   created in the last `github_rising_days` days, pushed since the last run, with at
             least `github_rising_min_stars` stars

The first search alone brought almost nothing worth reading: a repository a day or two old is
usually a name, a one-line description and no README, and the best of a day's crop had one to
three stars. A tool worth trying is more often a few weeks old, has a README and has been
picked up by some people, and it only shows up in a search that looks further back than the
last run. A rising repository is reported once (the library knows it afterwards), unless its
description changes.

Uses the public repository search API (10 searches a minute without credentials, 30 with the
avatar's token, which is sent when AVATAR_GITHUB_TOKEN is set: Cloud Run shares its outgoing
addresses, so the limit without one is shared with strangers). Stars are kept in `extra` as a
weak popularity signal; they are not evidence of merit, and a judge should treat them that way.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta

import httpx

from ..interests import InterestModel
from ..models import Item
from .base import register

API_URL = "https://api.github.com/search/repositories"


def auth_headers() -> dict[str, str]:
    """The avatar's token for reading public GitHub data, when the job has one."""
    token = os.environ.get("AVATAR_GITHUB_TOKEN", "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


def parse_repos(payload: dict[str, object], found_by: str = "new") -> list[Item]:
    items: list[Item] = []
    raw = payload.get("items")
    for repo in raw if isinstance(raw, list) else []:
        full_name = repo.get("full_name")
        created = repo.get("created_at")
        if not full_name or not created:
            continue
        owner = repo.get("owner") or {}
        items.append(
            Item(
                id=f"github:{full_name}",
                source="github",
                title=full_name,
                abstract=repo.get("description") or "",
                authors=[owner.get("login", "")] if owner.get("login") else [],
                categories=list(repo.get("topics") or []),
                url=repo.get("html_url") or f"https://github.com/{full_name}",
                published=datetime.fromisoformat(created.replace("Z", "+00:00")),
                extra={
                    "stars": repo.get("stargazers_count", 0),
                    "language": repo.get("language"),
                    "pushed_at": repo.get("pushed_at"),
                    "found_by": found_by,
                },
            )
        )
    return items


@register
class GithubSource:
    name = "github"
    version = "1"

    def __init__(self, client: httpx.Client | None = None, per_query: int = 30) -> None:
        self._client = client
        self.per_query = per_query
        # A failed "rising" search is reported here and the new repositories are still
        # returned (pipeline.py lists these as errors of the run).
        self.warnings: dict[str, str] = {}

    def fetch(self, since: datetime, interests: InterestModel) -> list[Item]:
        if not interests.github_queries:
            return []
        since = since.astimezone(UTC)
        day = since.date().isoformat()
        searches = [("new", f"created:>={day}", interests.github_min_stars)]
        if interests.github_rising_days > 0:
            born = (since - timedelta(days=interests.github_rising_days)).date().isoformat()
            searches.append(
                (
                    "rising",
                    f"created:>={born} pushed:>={day} stars:>={interests.github_rising_min_stars}",
                    interests.github_rising_min_stars,
                )
            )
        own = self._client is None
        http = self._client or httpx.Client(
            timeout=30.0,
            headers={
                "User-Agent": "research-scout/0.1",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                **auth_headers(),
            },
        )
        found: dict[str, Item] = {}
        self.warnings = {}
        try:
            for found_by, window, min_stars in searches:
                for q in interests.github_queries:
                    try:
                        resp = http.get(
                            API_URL,
                            params={
                                "q": f"{q} {window}",
                                "sort": "stars",
                                "order": "desc",
                                "per_page": self.per_query,
                            },
                        )
                        resp.raise_for_status()
                    except httpx.HTTPError as exc:
                        if found_by == "new":
                            raise
                        self.warnings[found_by] = f"{type(exc).__name__}: {exc}"[:200]
                        break
                    for item in parse_repos(resp.json(), found_by):
                        if found_by == "new" and item.published < since:
                            continue
                        if int(item.extra.get("stars") or 0) < min_stars:
                            continue
                        found.setdefault(item.id, item)
        finally:
            if own:
                http.close()
        return list(found.values())
