"""One broken or hostile entry in a source's answer costs that entry, never the round.

Each source is driven through `run_scout` with a fake HTTP server and a real `Library`, twice:
the second round must not stop at the same entry again.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from research_scout.interests import InterestModel, Problem
from research_scout.judges.keyword import KeywordJudge
from research_scout.library import Library
from research_scout.models import Item
from research_scout.pipeline import run_scout
from research_scout.sources.arxiv import ArxivSource
from research_scout.sources.federalregister import FederalRegisterSource
from research_scout.sources.github import GithubSource
from research_scout.sources.hackernews import HackerNewsSource

NOW = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)
BIG = "x" * 1_000_000
UNSHOWABLE = re.compile("[\\ud800-\\udfff\\x00\\u202a-\\u202e\\u2066-\\u2069]")

# What a stranger can put in one entry, as (field, value); None as a field means "drop the
# field named by value".
BAD: dict[str, tuple[str | None, Any]] = {
    "half a character": ("title", "hi \ud83d"),
    "a NUL": ("title", "hi\x00there"),
    "a direction override": ("title", "evil\u202etxt.exe"),
    "1 MB": ("abstract", BIG),
    "a number for text": ("abstract", 7),
    "null for text": ("abstract", None),
    "a list for text": ("abstract", ["a", "b"]),
    "a number for a link": ("url", 7),
    "a missing title": (None, "title"),
    "year 0": ("date", "0000-01-01"),
    "year 99999": ("date", "99999-01-01"),
    "an id already seen": ("id", "good"),
}


def model(**kw: object) -> InterestModel:
    base: dict[str, object] = {
        "problems": [Problem(id="mem", statement="agent memory", keywords=["agent memory"])],
    }
    return InterestModel.model_validate(base | kw)


def broken(entry: dict[str, Any], how: tuple[str | None, Any], names: dict[str, str]) -> None:
    field, value = how
    if field is None:
        entry.pop(names[value], None)
    elif field == "date" and names["date"] == "created_at_i":  # Hacker News: a Unix time
        year = int(value.split("-")[0])
        entry["created_at_i"] = -62_200_000_000 if year == 0 else 3_093_527_980_800
    elif field == "id":
        entry[names["id"]] = value
    else:
        entry[names[field]] = value


def hn(how: tuple[str | None, Any]) -> tuple[Callable[[], Any], InterestModel, str]:
    def hit(oid: str) -> dict[str, Any]:
        return {
            "objectID": oid,
            "title": "agent memory",
            "story_text": "about agent memory",
            "url": f"https://example.org/{oid}",
            "created_at_i": int((NOW - timedelta(hours=2)).timestamp()),
            "author": "pg",
            "points": 50,
            "_tags": ["story"],
        }

    bad = hit("bad")
    names = {"title": "title", "abstract": "story_text", "url": "url", "id": "objectID"}
    broken(bad, how, names | {"date": "created_at_i"})
    body = json.dumps({"hits": [bad, hit("good")]}).encode()  # ASCII: half a character survives
    src = HackerNewsSource(
        httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=body))),
        now=lambda: NOW,
    )
    return (lambda: src), model(hackernews_queries=["agent memory"]), "hn:good"


def github(how: tuple[str | None, Any]) -> tuple[Callable[[], Any], InterestModel, str]:
    def repo(name: str) -> dict[str, Any]:
        return {
            "full_name": f"o/{name}",
            "description": "agent memory",
            "html_url": f"https://github.com/o/{name}",
            "created_at": "2026-12-16T00:00:00Z",
            "owner": {"login": "o"},
            "stargazers_count": 42,
        }

    bad = repo("bad")
    names = {"title": "full_name", "abstract": "description", "url": "html_url", "id": "full_name"}
    if how[0] == "id":
        how = ("id", "o/good")
    if how[0] == "title":  # the title is the name, which is also the id
        bad["owner"] = {"login": how[1]}
    else:
        broken(bad, how, names | {"date": "created_at"})
    body = json.dumps({"items": [bad, repo("good")]}).encode()
    src = GithubSource(
        httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=body)))
    )
    return (lambda: src), model(github_queries=["agent memory"]), "github:o/good"


def federal(how: tuple[str | None, Any]) -> tuple[Callable[[], Any], InterestModel, str]:
    def doc(number: str) -> dict[str, Any]:
        return {
            "document_number": number,
            "title": "agent memory",
            "abstract": "about agent memory",
            "html_url": f"https://www.federalregister.gov/d/{number}",
            "publication_date": "2026-12-17",
            "agencies": [{"name": "SEC"}],
        }

    bad = doc("bad")
    names = {"title": "title", "abstract": "abstract", "url": "html_url", "id": "document_number"}
    broken(bad, how, names | {"date": "publication_date"})
    body = json.dumps({"results": [bad, doc("good")]}).encode()
    src = FederalRegisterSource(
        httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=body)))
    )
    terms = [{"agency": "securities-and-exchange-commission", "term": "agent"}]
    return (lambda: src), model(federal_register=terms), "fr:good"


def arxiv(how: tuple[str | None, Any]) -> tuple[Callable[[], Any], InterestModel, str]:
    """XML cannot carry half a character or a NUL at all; the rest is tried."""
    field, value = how

    def entry(oid: str, bad: bool) -> str:
        parts = {
            "id": f"<id>http://arxiv.org/abs/{oid}v1</id>",
            "title": "<title>agent memory</title>",
            "summary": "<summary>about agent memory</summary>",
            "published": "<published>2026-12-17T00:00:00Z</published>",
        }
        if bad and field == "date":
            parts["published"] = f"<published>{value}T00:00:00Z</published>"
        elif bad and field == "title" and isinstance(value, str) and "\u202e" in value:
            parts["title"] = f"<title>{value}</title>"
        elif bad and field == "abstract" and value == BIG:
            parts["summary"] = f"<summary>{BIG}</summary>"
        elif bad and field == "id":
            parts["id"] = "<id>http://arxiv.org/abs/2612.00002v1</id>"
        elif bad and field is None:
            parts["id"] = "<id></id>"
        return f"<entry>{''.join(parts.values())}</entry>"

    feed = (
        '<feed xmlns="http://www.w3.org/2005/Atom">'
        f"{entry('2612.00001', True)}{entry('2612.00002', False)}</feed>"
    )
    src = ArxivSource(
        httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, text=feed))),
        sleep=lambda s: None,
    )
    return (lambda: src), model(arxiv_categories=["cs.AI"]), "arxiv:2612.00002"


@pytest.mark.parametrize("source", [hn, github, federal, arxiv])
@pytest.mark.parametrize("bad", BAD.values(), ids=list(BAD))
def test_one_bad_entry_costs_that_entry_and_not_the_round(
    source: Callable[[tuple[str | None, Any]], tuple[Callable[[], Any], InterestModel, str]],
    bad: tuple[str | None, Any],
) -> None:
    lib = Library(":memory:")
    make, interests, good = source(bad)
    for when in (NOW, NOW + timedelta(hours=6)):  # the next round does not stop at it either
        src = make()
        out = run_scout(lib, [src], [KeywordJudge()], interests, now=when)
        assert out["errors"] == {} and out["status"] == "ok", out
        assert lib.db.execute("SELECT 1 FROM items WHERE id=?", (good,)).fetchone()
        assert lib.get_cursor(src.name) is not None
    for row in lib.db.execute("SELECT id, title, abstract, url, authors, extra FROM items"):
        assert not any(UNSHOWABLE.search(str(v)) for v in row), row


@pytest.mark.parametrize("source", [hn, github, federal])
@pytest.mark.parametrize("bad", ["a number for a link", "year 99999"])
def test_a_skipped_entry_is_counted(
    source: Callable[[tuple[str | None, Any]], tuple[Callable[[], Any], InterestModel, str]],
    bad: str,
) -> None:
    make, interests, _ = source(BAD[bad])
    out = run_scout(Library(":memory:"), [make()], [KeywordJudge()], interests, now=NOW)
    assert any("1 entr(ies) unreadable and skipped" in n for n in out["notes"].values()), out


def test_text_is_made_storable_and_showable_where_it_enters() -> None:
    it = Item(
        id="x:\ud83d",
        source="x",
        title="a\x00b\u202ec\u2066",
        abstract="hi \ud83d",
        authors=["\u202dme"],
        url="https://example.org/",
        published=datetime(2026, 12, 17),  # no zone: read as UTC
        extra={"note": ["\ud83d"], "n": 3},
    )
    assert (it.id, it.title, it.abstract, it.authors) == ("x:?", "abc", "hi ?", ["me"])
    assert it.extra == {"note": ["?"], "n": 3} and it.published.tzinfo is not None
    assert it.content_hash()  # half a character made this raise
