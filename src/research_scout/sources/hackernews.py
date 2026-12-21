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

import httpx

from ..interests import InterestModel
from ..models import Item
from .base import register

API_URL = "https://hn.algolia.com/api/v1/search_by_date"
ITEM_URL = "https://news.ycombinator.com/item?id={id}"
REVISIT = timedelta(days=3)
_TAG = re.compile(r"<[^>]+>")


def _text(raw: object) -> str:
    """HN story text is HTML; keep the words."""
    if not isinstance(raw, str):
        return ""
    return " ".join(html.unescape(_TAG.sub(" ", raw)).split())


def parse_hits(payload: dict[str, object]) -> list[Item]:
    items: list[Item] = []
    hits = payload.get("hits")
    for hit in hits if isinstance(hits, list) else []:
        oid, title, ts = hit.get("objectID"), hit.get("title"), hit.get("created_at_i")
        if not oid or not title or not isinstance(ts, int):
            continue
        discussion = ITEM_URL.format(id=oid)
        tags = hit.get("_tags") or []
        items.append(
            Item(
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
        )
    return items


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
        try:
            for params in searches:
                resp = http.get(
                    API_URL,
                    params={**params, "numericFilters": filters, "hitsPerPage": self.per_query},
                )
                resp.raise_for_status()
                for item in parse_hits(resp.json()):
                    found.setdefault(item.id, item)
        finally:
            if own:
                http.close()
        return [i for i in found.values() if i.published >= since]
