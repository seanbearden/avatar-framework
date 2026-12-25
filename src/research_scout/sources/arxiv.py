"""arXiv source via the public Atom API (export.arxiv.org).

arXiv asks API users to wait about 3 seconds between calls and to make one call per category
batch, not per paper; after a normal day `fetch` makes a single request per run. Parsing is
split from fetching so the parser can be tested on a saved response.

The API is sometimes slow or briefly refuses. A call that times out, loses its connection or is
answered "try later" is made again after a pause, at most twice in a run (`RETRY_WAITS_S`),
because a run that gives up on the first bad minute brings no new papers until the next day's
run pages back over the gap.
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
from .base import BAD_ENTRY, register, skipped_note

API_URL = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
# Pauses before a second try. A run has this many second tries in all, however many pages it
# reads, so with the 30 second timeout they add at most about a minute and a half to it. Both
# pauses are longer than the 3 seconds arXiv asks for between calls.
RETRY_WAITS_S = (5.0, 20.0)
# Answers that mean "not now": asked too fast, or the server is in trouble. Any other error
# status (a 400 for a bad query, say) would be the same on a second try, so it is not repeated.
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})


def _text(el: ET.Element | None) -> str:
    return " ".join((el.text or "").split()) if el is not None else ""


def parse_feed(xml_text: str, skipped: list[int] | None = None) -> list[Item]:
    root = ET.fromstring(xml_text)
    if root.tag != f"{{{NS['a']}}}feed":  # a web page is not a day with no papers
        raise ValueError("arXiv did not answer with a feed")
    items: list[Item] = []
    lost = 0
    for entry in root.findall("a:entry", NS):
        try:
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
        except BAD_ENTRY:  # a date in year 0, say: that entry, not the page
            lost += 1
    if lost and skipped is not None:
        skipped.append(lost)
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
        self.notes: dict[str, str] = {}  # read, but imperfectly; not a failure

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
        waits = list(RETRY_WAITS_S)  # shared by every page of this run
        skipped: list[int] = []
        self.notes = {}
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
                before = sum(skipped)
                items = parse_feed(self._get(http, params, waits).text, skipped)
                for i in items:
                    if i.published >= since:
                        found.setdefault(i.id, i)
                if skipped:
                    self.notes["entries"] = skipped_note(skipped)
                read = len(items) + sum(skipped) - before  # a skipped entry still fills the page
                if read < self.max_results or any(i.published < since for i in items):
                    return list(found.values())
        finally:
            if own:
                http.close()
        raise RuntimeError(
            f"arXiv: {self.max_pages} pages did not reach back to {since.isoformat()}; "
            "the gap is larger than one run can cover"
        )

    def _get(
        self, http: httpx.Client, params: dict[str, str | int], waits: list[float]
    ) -> httpx.Response:
        """One page of results, asked for again after a pause when a try fails in passing.

        `waits` holds the pauses this run still has and loses one for each second try. Once it
        is empty the failure is raised as it came, so the run reports the real cause.
        """
        while True:
            try:
                resp = http.get(API_URL, params=params)
                if resp.status_code not in RETRY_STATUS or not waits:
                    resp.raise_for_status()
                    return resp
            except httpx.TransportError:  # a timeout or a lost connection, not an error status
                if not waits:
                    raise
            self._sleep(waits.pop(0))
