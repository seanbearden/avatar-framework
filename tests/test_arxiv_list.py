"""The scout's arXiv list, against a stand-in that behaves as the real one did on 2026-12-28.

Papers come out in batches, hours to days after they were sent in, and the list knows only the day
they were sent in. A Tuesday has over 2,000 of them, about one in fifty comes out days after its
neighbours, and now and then a page comes back empty although the list goes on.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta

import httpx
import pytest

from research_scout.interests import InterestModel
from research_scout.library import Library
from research_scout.models import Item
from research_scout.pipeline import run_scout
from research_scout.sources.arxiv import LATE_DAYS, ArxivSource, late_days

NOW = datetime(2026, 12, 22, 11, 0, tzinfo=UTC)  # a Tuesday, 6 AM in New York
ENTRY = """<entry><id>http://arxiv.org/abs/{id}v1</id><published>{sent:%Y-%m-%dT%H:%M:%SZ}</published>
<title>Paper {id}</title><summary>About spin glasses.</summary>
<author><name>A</name></author><category term="cs.CC"/></entry>"""
DAY = timedelta(days=1)
RANGE = re.compile(r"submittedDate:\[(\d{12}) TO (\d{12})\]")


class Arxiv:
    """Papers by id: when each was sent in and when it came out. `at` is the time of asking."""

    def __init__(self, papers: dict[str, tuple[datetime, datetime]], at: datetime = NOW) -> None:
        self.papers = papers
        self.at = at
        self.asked: list[
            tuple[str, int]
        ] = []  # the first day of the list, and where the page began
        self.refuse: set[str] = set()  # lists that begin on these days are answered with an error
        self.blank: set[int] = set()  # these requests, counted from 0, get an empty page

    def __call__(self, req: httpx.Request) -> httpx.Response:
        q = req.url.params
        assert "cat:cs.CC" in q["search_query"]
        m = RANGE.search(q["search_query"])
        low, high = (m[1], m[2]) if m else ("0", "9")
        rows = sorted(
            ((sent, i) for i, (sent, out) in self.papers.items() if out <= self.at),
            reverse=q["sortOrder"] == "descending",
        )
        rows = [(sent, i) for sent, i in rows if low <= f"{sent:%Y%m%d%H%M}" <= high]
        start, size = int(q["start"]), int(q["max_results"])
        self.asked.append((low[4:8], start))
        if low[4:8] in self.refuse:
            return httpx.Response(400)
        page = [] if len(self.asked) - 1 in self.blank else rows[start : start + size]
        return httpx.Response(
            200,
            text='<feed xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/" '
            'xmlns="http://www.w3.org/2005/Atom">'
            f"<opensearch:totalResults>{len(rows)}</opensearch:totalResults>"
            + "".join(ENTRY.format(id=i, sent=sent) for sent, i in page)
            + "</feed>",
        )


def source(site: Arxiv, naps: list[float] | None = None, **kw: int) -> ArxivSource:
    client = httpx.Client(transport=httpx.MockTransport(site))
    return ArxivSource(client=client, sleep=(naps if naps is not None else []).append, **kw)


def interests() -> InterestModel:
    return InterestModel(problems=[], arxiv_categories=["cs.CC"])


@pytest.fixture
def lib() -> Iterator[Library]:
    library = Library(":memory:")
    yield library
    library.close()


def morning(lib: Library, site: Arxiv, at: datetime, **kw: int) -> dict[str, object]:
    site.at = at
    return run_scout(lib, [source(site, **kw)], [], interests(), now=at)


def ids(lib: Library) -> set[str]:
    return {i.id.removeprefix("arxiv:") for i in lib.items()}


def steady(first: datetime, days: int, each: int = 1) -> dict[str, tuple[datetime, datetime]]:
    """So many papers a day, out the next morning at 5 AM UTC, before the scout's run at 11."""
    out = {}
    for d in range(days):
        for n in range(each):
            sent = first + d * DAY + timedelta(minutes=n)
            out[f"{sent:%m%d}.{n:05d}"] = (sent, sent.replace(hour=5, minute=0) + DAY)
    return out


def test_a_tuesday_with_more_than_two_thousand_papers_is_read_whole(lib: Library) -> None:
    # What the 13 categories had from Thursday, December 17, 2 PM in New York to Monday, 2 PM.
    first = datetime(2026, 12, 17, 19, 0, tzinfo=UTC)
    out = NOW.replace(hour=5)
    papers = {f"2612.{n:05d}": (first + timedelta(seconds=162 * n), out) for n in range(2127)}
    lib.set_cursor("arxiv", (first + DAY).isoformat())  # Friday, 2 PM: the last batch before
    r = morning(lib, Arxiv(papers), NOW)
    assert r["status"] == "ok", r["errors"]
    assert len(ids(lib)) == 2127 and r["notes"] == {}
    assert lib.get_cursor("arxiv") == max(s for s, _ in papers.values()).isoformat()


def test_a_gap_that_one_run_cannot_read_is_read_over_the_next_ones(lib: Library) -> None:
    papers = steady(NOW - 12 * DAY, 12, each=3)
    lib.set_cursor("arxiv", (NOW - 12 * DAY).isoformat())
    site, left = Arxiv(papers), []
    for n in range(6):
        at = NOW + n * DAY
        r = morning(lib, site, at, max_results=5, max_pages=3)  # 15 papers a run
        assert r["status"] == "ok", r["errors"]
        left.append(len(papers) - len(ids(lib)))
        assert ("arxiv:new" in r["notes"]) == (n < 2), (n, r["notes"])  # type: ignore[operator]
    assert left == [21, 10, 0, 0, 0, 0]  # each run begins a day before where the last one stopped
    # It says how far it came, so that the log shows a gap closing and not a source standing still.
    again = Library(":memory:")
    again.set_cursor("arxiv", (NOW - 12 * DAY).isoformat())
    r = morning(again, site, NOW, max_results=5, max_pages=3)
    again.close()
    assert r["notes"] == {
        "arxiv:new": "the list went on after the papers of Dec 14; the next run reads on"
    }


def test_a_list_that_ends_with_a_full_page_is_all_there_is(lib: Library) -> None:
    papers = steady(NOW - 2 * DAY, 1, each=6)
    lib.set_cursor("arxiv", (NOW - 2 * DAY).isoformat())
    site = Arxiv(papers)
    r = morning(lib, site, NOW, max_results=3, max_pages=2)
    assert len(ids(lib)) == 6 and r["notes"] == {}
    assert site.asked == [("1219", 0), ("1219", 3)]  # no third request to find nothing


def test_an_empty_page_in_the_middle_is_not_taken_for_the_end(lib: Library) -> None:
    papers = steady(NOW - 3 * DAY, 2, each=4)
    lib.set_cursor("arxiv", (NOW - 3 * DAY).isoformat())
    site = Arxiv(papers)
    site.blank = {1}
    r = morning(lib, site, NOW, max_results=3)
    assert len(ids(lib)) == 3 and "arxiv:new" in r["notes"]  # type: ignore[operator]
    r = morning(lib, site, NOW + DAY, max_results=3)
    assert ids(lib) == set(papers) and r["notes"] == {}


@pytest.mark.parametrize(("held", "found"), [(2, 2), (3, 3), (4, 7), (7, 7), (9, 14), (14, 14)])
def test_a_paper_that_comes_out_late_is_found_at_the_next_look(
    lib: Library, held: int, found: int
) -> None:
    # Two days late is still in the list of new papers, which begins a day before the last one.
    sent = datetime(2026, 12, 1, 15, 0, tzinfo=UTC)
    papers = steady(sent - 3 * DAY, 24)
    papers["late"] = (sent, sent.replace(hour=5) + held * DAY)
    site = Arxiv(papers)
    came = None
    for n in range(-1, 20):
        at = sent.replace(hour=11) + n * DAY
        morning(lib, site, at)
        if came is None and "late" in ids(lib):
            came = n
    assert came == found
    assert max(LATE_DAYS) == 14 and ids(lib) >= {"late", "1128.00000", "1215.00000"}


def test_the_second_look_brings_only_what_the_library_does_not_have(lib: Library) -> None:
    papers = steady(NOW - 20 * DAY, 20, each=2)
    site = Arxiv(papers)
    for n in range(-15, 0):
        morning(lib, site, NOW + n * DAY)
    papers["late"] = (NOW - 7 * DAY, NOW - timedelta(hours=1))
    rows = "SELECT COUNT(*) FROM sightings"
    before = lib.db.execute(rows).fetchone()[0]
    site.asked = []
    r = morning(lib, site, NOW)
    new = {"late", "1221.00000", "1221.00001"}
    assert ids(lib) >= new and r["counts"]["arxiv"]["new"] == 3  # type: ignore[index]
    # The five in the list of new ones and the late one: no row for each old paper read again.
    assert lib.db.execute(rows).fetchone()[0] - before == 6
    assert site.asked == [("1219", 0), ("1219", 0), ("1215", 0), ("1208", 0)]


def test_a_day_the_library_never_read_is_not_filled_in(lib: Library) -> None:
    # A new library starts with the last three days. The days before stay out of it.
    papers = steady(NOW - 30 * DAY, 30)
    site = Arxiv(papers)
    morning(lib, site, NOW)
    assert len(site.asked) == 1 and len(ids(lib)) == 3
    # A paper that another source brought does not make its day one that was read.
    at = datetime(2026, 12, 9, 9, 0, tzinfo=UTC)
    paper = Item(
        id="arxiv:x", source="huggingface", title="T", abstract="A", url="https://x", published=at
    )
    run = lib.start_run("scout", {})
    lib.add_sighting(paper, run)
    lib.finish_run(run, "ok", {})
    assert lib.papers_of([at.date()]) == {}
    site.asked = []
    morning(lib, site, NOW + DAY)
    assert [d for d, _ in site.asked] == ["1220", "1220"] and "1209.00000" not in ids(lib)


def test_a_paper_another_source_brought_first_stays_as_it_is(lib: Library) -> None:
    papers = steady(NOW - 9 * DAY, 9)
    site = Arxiv(papers)
    for n in range(-7, 0):
        morning(lib, site, NOW + n * DAY)
    papers["late"] = (NOW - 7 * DAY, NOW - DAY)
    paper = Item(
        id="arxiv:late", source="huggingface", title="Its words", abstract="A",
        url="https://x", published=NOW - 7 * DAY,
    )  # fmt: skip
    run = lib.start_run("scout", {})
    lib.add_sighting(paper, run)
    lib.finish_run(run, "ok", {})
    morning(lib, site, NOW)
    kept = lib.get_item("arxiv:late")
    assert kept is not None and (kept.source, kept.title) == ("huggingface", "Its words")


def test_a_day_that_cannot_be_read_again_loses_nothing_new(lib: Library) -> None:
    papers = steady(NOW - 9 * DAY, 9)
    site = Arxiv(papers)
    for n in range(-7, 0):
        morning(lib, site, NOW + n * DAY)
    site.refuse, site.asked = {"1215"}, []
    r = morning(lib, site, NOW)
    assert r["status"] == "ok" and "1221.00000" in ids(lib)
    note = r["notes"]["arxiv:again"]  # type: ignore[index]
    assert note.startswith("the papers of Dec 15 could not be read again: HTTPStatusError")
    # The refused list was the one of December 15; the days after it are not asked for either.
    assert [d for d, _ in site.asked] == ["1219", "1219", "1215"]


def test_days_that_the_new_papers_reach_back_over_are_not_read_twice(lib: Library) -> None:
    papers = steady(NOW - 20 * DAY, 20)
    site = Arxiv(papers)
    for n in range(-15, -5):
        morning(lib, site, NOW + n * DAY)
    site.asked = []  # five days without a run: the list of new papers begins on December 14
    morning(lib, site, NOW)
    assert site.asked == [("1214", 0), ("1208", 0)]
    assert ids(lib) >= {i for i in papers if i >= "1204"}


def test_it_waits_three_seconds_between_any_two_requests() -> None:
    papers = steady(NOW - 20 * DAY, 20, each=4)
    naps: list[float] = []
    src = source(Arxiv(papers), naps, max_results=3)
    src.again = {NOW.date() - 7 * DAY: frozenset(), NOW.date() - 14 * DAY: frozenset()}
    got = src.fetch(NOW - DAY, interests())
    assert len(got) == 4 + 4 + 4 and naps == [3.0] * 5


def test_the_days_are_counted_in_arxivs_own_time() -> None:
    evening = datetime.fromisoformat("2026-12-21T20:00:00-05:00")  # already the 22nd in UTC
    assert late_days(evening) == [date(2026, 12, 19), date(2026, 12, 15), date(2026, 12, 8)]
