"""arXiv source via the public Atom API (export.arxiv.org).

arXiv asks API users to wait about 3 seconds between calls and to make one call per category
batch, not per paper. Parsing is split from fetching so the parser can be tested on a saved
response.

New papers are read oldest first, from a day before the newest one the library has, 200 to a
request. A Tuesday has the most, everything sent in since Thursday afternoon: 2,127 papers in
December 2026, and twice as many as a year before. A run reads up to 6,000; when there are more,
or the list breaks off, the next run goes on where this one stopped.

The API is sometimes slow or briefly refuses. A call that times out, loses its connection or is
answered "try later" is made again after a pause, at most twice in a run (`RETRY_WAITS_S`),
because a run that gives up on the first bad minute brings no new papers until the next day's
run reads over the gap.

About two papers in a hundred are held back for a check, most for a day or two and some for two
weeks (183 of 10,000 in December 2026). They come out under the date they were sent in, among
papers read long ago. So a run also reads the days of `LATE_DAYS` once more and brings what the
library does not have yet: about ten more requests, 45 seconds.
"""

from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta

import httpx

from ..errtext import error_text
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
# How many days back a whole day of papers is read once more. A paper that was held back is found
# at the first of these after it came out.
LATE_DAYS = (3, 7, 14)
# How many papers a list has in all, as every page of it says.
TOTAL = re.compile(r"totalResults[^>]*>(\d+)<")
NO_END = datetime(2999, 12, 31, tzinfo=UTC)


def late_days(now: datetime) -> list[date]:
    """The days, in arXiv's own time (UTC), that the run of `now` reads once more."""
    return [(now.astimezone(UTC) - timedelta(days=n)).date() for n in LATE_DAYS]


def _minute(at: datetime) -> str:
    return f"{at.astimezone(UTC):%Y%m%d%H%M}"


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
                    authors=[
                        name
                        for a in entry.findall("a:author", NS)  # "The X Collaboration", ":", "Y"
                        if re.search(r"\w", name := _text(a.find("a:name", NS)))
                    ],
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
        max_pages: int = 30,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client = client
        self.max_results = max_results
        self.max_pages = max_pages
        self._sleep = sleep
        self.notes: dict[str, str] = {}  # read, but imperfectly; not a failure
        # The days to read once more, each with the papers of it that the library has. Set by
        # pipeline.py for the days that the library has read before.
        self.again: dict[date, frozenset[str]] = {}

    def fetch(self, since: datetime, interests: InterestModel) -> list[Item]:
        """Submissions in the interest model's categories sent in after `since`, and those of the
        days in `again` that the library does not have.

        A page that cannot be read raises, so that the run reports the source as failed. A list
        longer than `max_pages` does not, or one long gap would stop the source for good: the
        oldest papers are returned, the cursor moves up to them, and `notes` says that the rest
        is still to come. A day of `again` that cannot be read is no failure either.
        """
        if not interests.arxiv_categories:
            return []
        query = " OR ".join(f"cat:{c}" for c in interests.arxiv_categories)
        own = self._client is None
        http = self._client or httpx.Client(
            timeout=30.0, headers={"User-Agent": "research-scout/0.1"}
        )
        waits = list(RETRY_WAITS_S)  # shared by every page of this run
        skipped: list[int] = []
        self.notes = {}
        try:
            found, whole = self._listed(http, query, since, NO_END, waits, skipped)
            if not whole:
                upto = max((i.published for i in found.values()), default=since)
                self.notes["new"] = (
                    f"the list went on after the papers of {upto:%b} {upto.day}; the next run reads on"
                )
            for day, known in self.again.items():
                start = datetime(day.year, day.month, day.day, tzinfo=UTC)
                if start >= since:
                    continue  # it was in the list just read
                self._sleep(3.0)
                try:
                    late, _ = self._listed(
                        http, query, start, start + timedelta(days=1), waits, skipped
                    )
                except Exception as exc:  # noqa: BLE001 - the new papers are here
                    self.notes["again"] = (
                        f"the papers of {day:%b} {day.day} could not be read again: {error_text(exc)}"
                    )
                    break
                for i, item in late.items():
                    if i not in known:
                        found.setdefault(i, item)
        finally:
            if own:
                http.close()
        if skipped:
            self.notes["entries"] = skipped_note(skipped)
        return list(found.values())

    def _listed(
        self,
        http: httpx.Client,
        categories: str,
        start: datetime,
        end: datetime,
        waits: list[float],
        skipped: list[int],
    ) -> tuple[dict[str, Item], bool]:
        """The papers sent in from `start` to `end`, oldest first, and whether these are all."""
        found: dict[str, Item] = {}
        read = 0
        for page in range(self.max_pages):
            if page:
                self._sleep(3.0)  # arXiv asks for about 3 seconds between calls
            params: dict[str, str | int] = {
                "search_query": f"({categories}) AND submittedDate:[{_minute(start)} TO {_minute(end)}]",
                "sortBy": "submittedDate",
                "sortOrder": "ascending",
                "start": page * self.max_results,
                "max_results": self.max_results,
            }
            lost = sum(skipped)
            answer = self._get(http, params, waits).text
            items = parse_feed(answer, skipped)
            for i in items:
                if start <= i.published <= end:
                    found.setdefault(i.id, i)
            here = len(items) + sum(skipped) - lost  # a skipped entry still fills the page
            read += here
            total = TOTAL.search(answer)
            if here < self.max_results:  # the last page, or an answer that broke off
                return found, total is None or read >= int(total[1])
            if total and read >= int(total[1]):
                return found, True
        return found, False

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
