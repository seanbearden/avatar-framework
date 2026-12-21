"""GitHub source: recently created public repositories matching the interest model's queries.

Uses the public repository search API without credentials (10 searches a minute, plenty for a
handful of queries per run). Stars are kept in `extra` as a weak popularity signal; they are not
evidence of merit, and a judge should treat them that way.
"""

from __future__ import annotations

from datetime import UTC, datetime

import httpx

from ..interests import InterestModel
from ..models import Item
from .base import register

API_URL = "https://api.github.com/search/repositories"


def parse_repos(payload: dict[str, object]) -> list[Item]:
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

    def fetch(self, since: datetime, interests: InterestModel) -> list[Item]:
        if not interests.github_queries:
            return []
        day = since.astimezone(UTC).date().isoformat()
        own = self._client is None
        http = self._client or httpx.Client(
            timeout=30.0,
            headers={
                "User-Agent": "research-scout/0.1",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
        found: dict[str, Item] = {}
        try:
            for q in interests.github_queries:
                resp = http.get(
                    API_URL,
                    params={
                        "q": f"{q} created:>={day}",
                        "sort": "stars",
                        "order": "desc",
                        "per_page": self.per_query,
                    },
                )
                resp.raise_for_status()
                for item in parse_repos(resp.json()):
                    found.setdefault(item.id, item)
        finally:
            if own:
                http.close()
        return [i for i in found.values() if i.published >= since]
