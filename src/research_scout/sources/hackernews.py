"""Hacker News source: where new tools are shown before they are mainstream.

Two feeds, both through the public HN Search API (Algolia; no key, 10,000 requests an hour):

- every "Show HN" post, which is where people launch things they built;
- stories matching the interest model's `hackernews_queries`.

Both are filtered to `hackernews_min_points`. Points are a noisy popularity signal and not
evidence of merit (a judge should treat them like GitHub stars), but they are the cheapest way
to drop the many posts nobody looked at.

One wrinkle: a post earns its points over a day or two, so a post that was below the bar when a
run first saw its hour would never be seen again if the source only looked forward from the
cursor. It therefore always re-reads the last `REVISIT` days; the library de-duplicates.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from ..interests import InterestModel
from ..models import Item
from .base import BAD_ENTRY, register, skipped_note

API_URL = "https://hn.algolia.com/api/v1/search_by_date"
ITEM_URL = "https://news.ycombinator.com/item?id={id}"
REVISIT = timedelta(days=3)
_TAG = re.compile(r"<[^>]+>")


def _text(raw: object) -> str:
    """HN story text is HTML; keep the words."""
    if not isinstance(raw, str):
        return ""
    return " ".join(html.unescape(_TAG.sub(" ", raw)).split())


def parse_hits(payload: dict[str, object], skipped: list[int] | None = None) -> list[Item]:
    items: list[Item] = []
    hits = payload.get("hits")
    if not isinstance(hits, list):
        raise ValueError("Hacker News did not answer with hits")
    lost = 0
    for hit in hits:
        try:
            item = _hit(hit)
        except BAD_ENTRY:
            lost += 1
            continue
        if item is not None:
            items.append(item)
    if lost and skipped is not None:
        skipped.append(lost)
    return items


def _hit(hit: Any) -> Item | None:
    oid, title, ts = hit.get("objectID"), hit.get("title"), hit.get("created_at_i")
    if not oid or not title or not isinstance(ts, int):
        return None
    discussion = ITEM_URL.format(id=oid)
    tags = hit.get("_tags") or []
    return Item(
        id=f"hn:{oid}",
        source="hackernews",
        title=str(title),
        abstract=_text(hit.get("story_text")),
        authors=[hit["author"]] if hit.get("author") else [],
        categories=["show_hn"] if "show_hn" in tags else [],
        url=hit.get("url") or discussion,
        published=datetime.fromtimestamp(ts, tz=UTC),
        extra={
            "points": hit.get("points") or 0,
            "comments": hit.get("num_comments") or 0,
            "discussion": discussion,
        },
    )


@register
class HackerNewsSource:
    name = "hackernews"
    version = "1"

    def __init__(
        self,
        client: httpx.Client | None = None,
        per_query: int = 100,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._client = client
        self.per_query = per_query
        self._now = now
        self.notes: dict[str, str] = {}  # read, but imperfectly; not a failure

    def fetch(self, since: datetime, interests: InterestModel) -> list[Item]:
        since = min(since, self._now() - REVISIT)
        filters = f"created_at_i>{int(since.timestamp())},points>={interests.hackernews_min_points}"
        searches: list[dict[str, str | int]] = []
        if interests.hackernews_show_hn:
            searches.append({"tags": "show_hn"})
        searches += [{"tags": "story", "query": q} for q in interests.hackernews_queries]
        if not searches:
            return []
        own = self._client is None
        http = self._client or httpx.Client(
            timeout=30.0, headers={"User-Agent": "research-scout/0.1"}
        )
        found: dict[str, Item] = {}
        skipped: list[int] = []
        self.notes = {}
        try:
            for params in searches:
                resp = http.get(
                    API_URL,
                    params={**params, "numericFilters": filters, "hitsPerPage": self.per_query},
                )
                resp.raise_for_status()
                for item in parse_hits(resp.json(), skipped):
                    found.setdefault(item.id, item)
        finally:
            if own:
                http.close()
        if skipped:
            self.notes["hits"] = skipped_note(skipped)
        return [i for i in found.values() if i.published >= since]
