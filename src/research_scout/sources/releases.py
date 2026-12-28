"""Releases source: new versions of a short list of GitHub projects, with the project's own notes.

A search finds a project once. What it does afterwards shows in its releases, and nothing else
here reads those: github.com's robots.txt asks programs not to read its release feeds, so they are
read from GitHub's public API, one call a project.

Only the newest release since the last run is taken, and no drafts or pre-releases. A project
that publishes none costs one call a night and brings nothing.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import httpx

from ..details import REPO_URL
from ..errtext import error_text
from ..interests import InterestModel
from ..models import Item
from .base import BAD_ENTRY, register
from .github import auth_headers

RELEASES = 10  # enough to look past a few pre-releases
NOTES_CHARS = 6_000


def _release(repo: str, raw: Any) -> Item | None:
    if raw.get("draft") or raw.get("prerelease") or not raw.get("published_at"):
        return None
    tag = raw["tag_name"]
    name = " ".join(str(raw.get("name") or "").split())
    title = f"{repo} {tag}" + (f": {name}" if name and name != tag else "")
    return Item(
        id=f"release:{repo}@{tag}",
        source=ReleasesSource.name,
        title=title[:300],
        abstract=str(raw.get("body") or "")[:NOTES_CHARS],
        authors=[repo.split("/")[0]],
        categories=["release"],
        url=raw["html_url"],
        published=datetime.fromisoformat(raw["published_at"].replace("Z", "+00:00")),
    )


@register
class ReleasesSource:
    name = "releases"
    version = "1"

    def __init__(self, client: httpx.Client | None = None) -> None:
        self._client = client
        self.warnings: dict[str, str] = {}
        self.notes: dict[str, str] = {}

    def fetch(self, since: datetime, interests: InterestModel) -> list[Item]:
        self.warnings, self.notes = {}, {}
        if not interests.github_releases:
            return []
        own = self._client is None
        http = self._client or httpx.Client(
            timeout=30.0, headers={"User-Agent": "research-scout/0.1"}, follow_redirects=True
        )
        items: list[Item] = []
        answered = False
        try:
            for repo in interests.github_releases:
                try:
                    resp = http.get(
                        REPO_URL.format(full_name=repo) + "/releases",
                        params={"per_page": RELEASES},
                        headers=auth_headers(),
                    )
                    if resp.status_code == 404:
                        self.notes[repo] = "GitHub has no such repository"
                        continue
                    resp.raise_for_status()
                    rows = resp.json()
                    if not isinstance(rows, list):
                        raise ValueError("GitHub did not answer with a list")
                    read = [_release(repo, raw) for raw in rows]
                except httpx.HTTPError as exc:
                    # Down or refusing: the others would fare the same, and tomorrow is soon.
                    self.warnings["github"] = f"{repo}: {error_text(exc, 200)}"[:200]
                    break
                except BAD_ENTRY as exc:
                    self.notes[repo] = f"unreadable: {type(exc).__name__}"
                    continue
                answered = True
                # A version with no notes is a number: nothing to judge.
                new = [i for i in read if i and i.published > since and i.abstract.strip()]
                if new:
                    items.append(max(new, key=lambda i: i.published))
        finally:
            if own:
                http.close()
        if not answered:
            raise RuntimeError(f"no project could be read: {self.warnings or self.notes}")
        return items
