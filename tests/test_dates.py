"""The dates beside a find (dates.py)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from research_scout import dates
from research_scout.clock import ET
from research_scout.details import NO_DATE, NONE, Evidence
from research_scout.library import Library
from research_scout.models import Item

NOW = datetime(2026, 12, 30, 20, tzinfo=UTC)
README = Evidence("Install it with one command and run it.", "readme")
FLAG = " · " + dates.FLAG


@pytest.fixture
def lib(tmp_path: Path) -> Library:
    return Library(tmp_path / "lib.db")


def it(id_: str = "arxiv:1", source: str = "arxiv", days: float = 3, **kw: object) -> Item:
    fields = {"title": "T", "abstract": "A", "url": "https://example.org/x"} | kw
    return Item(id=id_, source=source, published=NOW - timedelta(days=days), **fields)  # type: ignore[arg-type]


def see(lib: Library, item: Item, at: datetime, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("research_scout.library._now", lambda: at.isoformat())
    lib.add_sighting(item, lib.start_run("scout", {}))


def said(lib: Library, item: Item, now: datetime = NOW) -> str:
    return dates.line(lib, item, now, ET)


def test_found_fetched_and_age(lib: Library, monkeypatch: pytest.MonkeyPatch) -> None:
    a = it()
    see(lib, a, NOW - timedelta(days=2), monkeypatch)
    assert said(lib, a) == "Found and fetched Dec 28 · source 3 days old"
    dates.note_read(lib, a, README, NOW)
    assert said(lib, a) == "Found Dec 28 · fetched Dec 30 · source 3 days old"
    # a year later the days carry their year
    assert said(lib, a, NOW + timedelta(days=30)).startswith("Found Dec 28, 2026 · fetched Dec 30,")


def test_a_failed_fetch_is_no_fetch(lib: Library, monkeypatch: pytest.MonkeyPatch) -> None:
    a = it()
    see(lib, a, NOW - timedelta(days=2), monkeypatch)
    before = said(lib, a)
    for nothing in (
        NONE,
        "",
        Evidence("", "readme_unreachable"),
        Evidence("no", "page_unreachable"),
    ):
        dates.note_read(lib, a, nothing, NOW)
    assert said(lib, a) == before


def test_an_item_from_before_the_dates_were_kept_says_no_more_than_it_knows(
    lib: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = it(days=900)
    see(lib, old, NOW - timedelta(days=2), monkeypatch)
    lib.db.execute("DELETE FROM item_fetches")
    assert said(lib, old) == "Found Dec 28 · source 2 years old"  # not fetched, so not flagged


def test_an_old_source_is_flagged_until_something_changes(
    lib: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = it(days=400)
    see(lib, old, NOW, monkeypatch)
    dates.note_read(lib, old, README, NOW)
    dates.note_read(lib, old, README, NOW)
    # the same paper read as a PDF has other words, and has not changed
    dates.note_read(lib, old, Evidence("other words", "paper_pdf"), NOW)
    assert said(lib, old).endswith("source 13 months old" + FLAG)
    dates.note_read(lib, old, Evidence("new words", "paper_pdf"), NOW)
    assert FLAG not in said(lib, old)
    assert FLAG in said(lib, old, NOW + timedelta(days=dates.OLD_DAYS))
    # just inside the bar, and just at it
    for n, flagged in ((dates.OLD_DAYS - 1, False), (dates.OLD_DAYS, True)):
        b = it(f"arxiv:{n}", days=n)
        see(lib, b, NOW, monkeypatch)
        assert (FLAG in said(lib, b)) is flagged


def test_a_changed_listing_counts_as_a_change(
    lib: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    see(lib, it(days=400), NOW - timedelta(days=5), monkeypatch)
    v2 = it(days=400, abstract="A second version")
    see(lib, v2, NOW, monkeypatch)
    assert FLAG not in said(lib, v2)


def test_a_repository_goes_by_its_last_push_as_last_seen(
    lib: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    def repo(pushed: str) -> Item:
        return it("github:a/b", "github", days=800, extra={"pushed_at": pushed})

    first = repo("2026-01-05T10:00:00Z")
    see(lib, first, NOW - timedelta(days=9), monkeypatch)
    assert said(lib, first).endswith("source 2 years old, updated Jan 5" + FLAG)
    # the library keeps the item as it first read it; the new push is known all the same
    see(lib, repo("2026-12-29T10:00:00Z"), NOW, monkeypatch)
    kept = lib.get_item("github:a/b")
    assert kept is not None and kept.extra["pushed_at"].startswith("2026-01")
    assert said(lib, kept) == ("Found Dec 21 · fetched Dec 30 · source 2 years old, updated Dec 29")


def test_another_agents_word_is_neither_a_fetch_nor_a_date(
    lib: Library, monkeypatch: pytest.MonkeyPatch
) -> None:
    link = it("peer:1", "peers", days=0)
    page = it("scouting:1", "scouting", days=400, abstract=f"A note. {NO_DATE} The note: x")
    dated = it("scouting:2", "scouting", days=400, abstract="A note. The note: x")
    for i in (link, page, dated):
        see(lib, i, NOW, monkeypatch)
    assert said(lib, link) == said(lib, page) == "Found Dec 30 · source gives no date"
    assert said(lib, dated) == "Found Dec 30 · source 13 months old"
    dates.note_read(lib, dated, Evidence("the page", "page"), NOW)
    assert said(lib, dated) == "Found and fetched Dec 30 · source 13 months old" + FLAG
    # a round pointing at a paper that is here already did not fetch it
    paper = it()
    see(lib, paper, NOW - timedelta(days=2), monkeypatch)
    see(lib, it(source="scouting"), NOW, monkeypatch)
    assert said(lib, paper).startswith("Found and fetched Dec 28")


def test_a_date_ahead_and_a_broken_library(lib: Library, monkeypatch: pytest.MonkeyPatch) -> None:
    a = it(days=-10)
    see(lib, a, NOW, monkeypatch)
    assert said(lib, a).endswith("source dated Jan 9, 2027")
    lib.db.execute("DROP TABLE item_fetches")
    assert said(lib, a) == ""
