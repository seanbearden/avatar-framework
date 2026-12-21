"""arXiv source via the public Atom API (export.arxiv.org).

arXiv asks API users to wait about 3 seconds between calls and to make one call per category
batch, not per paper; `fetch_recent` makes a single request per run. Parsing is split from
fetching so the parser can be tested on a saved response.
"""

from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from datetime import datetime

import httpx

from ..interests import InterestModel
from ..models import Item
from .base import register

API_URL = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def _text(el: ET.Element | None) -> str:
    return " ".join((el.text or "").split()) if el is not None else ""


def parse_feed(xml_text: str) -> list[Item]:
    root = ET.fromstring(xml_text)
    items: list[Item] = []
    for entry in root.findall("a:entry", NS):
        raw_id = _text(entry.find("a:id", NS))  # http://arxiv.org/abs/2612.01234v1
        if not raw_id:
            continue
        arxiv_id = raw_id.rsplit("/abs/", 1)[-1]
        base_id = re.sub(r"v\d+$", "", arxiv_id)
        items.append(
            Item(
                id=f"arxiv:{base_id}",
                source="arxiv",
                title=_text(entry.find("a:title", NS)),
                abstract=_text(entry.find("a:summary", NS)),
                authors=[_text(a.find("a:name", NS)) for a in entry.findall("a:author", NS)],
                categories=[c.get("term", "") for c in entry.findall("a:category", NS)],
                url=f"https://arxiv.org/abs/{base_id}",
                published=datetime.fromisoformat(
                    _text(entry.find("a:published", NS)).replace("Z", "+00:00")
                ),
            )
        )
    return items


@register
class ArxivSource:
    name = "arxiv"
    version = "1"

    def __init__(
        self,
        client: httpx.Client | None = None,
        max_results: int = 200,
        max_pages: int = 10,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client = client
        self.max_results = max_results
        self.max_pages = max_pages
        self._sleep = sleep

    def fetch(self, since: datetime, interests: InterestModel) -> list[Item]:
        """Submissions in the interest model's categories published after `since`.

        Newest first, page by page, until a page reaches back past `since`. After a normal day
        that is one request. After an outage it keeps paging so nothing in the gap is lost, up
        to `max_pages` (2,000 papers by default); hitting that limit raises, because silently
        returning a truncated window would look like success.
        """
        if not interests.arxiv_categories:
            return []
        query = " OR ".join(f"cat:{c}" for c in interests.arxiv_categories)
        own = self._client is None
        http = self._client or httpx.Client(
            timeout=30.0, headers={"User-Agent": "research-scout/0.1"}
        )
        found: dict[str, Item] = {}
        try:
            for page in range(self.max_pages):
                if page:
                    self._sleep(3.0)  # arXiv asks for about 3 seconds between calls
                params: dict[str, str | int] = {
                    "search_query": query,
                    "sortBy": "submittedDate",
                    "sortOrder": "descending",
                    "start": page * self.max_results,
                    "max_results": self.max_results,
                }
                resp = http.get(API_URL, params=params)
                resp.raise_for_status()
                items = parse_feed(resp.text)
                for i in items:
                    if i.published >= since:
                        found.setdefault(i.id, i)
                if len(items) < self.max_results or any(i.published < since for i in items):
                    return list(found.values())
        finally:
            if own:
                http.close()
        raise RuntimeError(
            f"arXiv: {self.max_pages} pages did not reach back to {since.isoformat()}; "
            "the gap is larger than one run can cover"
        )
