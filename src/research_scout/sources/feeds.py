"""Feed source: RSS 2.0 and Atom feeds named in the interest model.

This is how sources that are not research get in: a regulator's warnings, an agency's programme
announcements, a blog. Adding one is a line in the interest file, not code.

A feed is marked `official` when it is a government or regulator feed. That is recorded on each
item and shown to the vetter, because for anything about money the first question is who is
speaking.

One broken feed must not silence the rest, so each feed fails alone: its error is kept in
`warnings` (the run reports it and is marked partial) and the others are still read. The source
as a whole fails only when every feed did.
"""

from __future__ import annotations

import hashlib
import html
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime

import httpx

from ..errtext import error_text
from ..interests import Feed, InterestModel
from ..models import Item
from .base import register

ATOM = "{http://www.w3.org/2005/Atom}"
CONTENT = "{http://purl.org/rss/1.0/modules/content/}encoded"
_TAG = re.compile(r"<[^>]+>")


def _clean(raw: str | None) -> str:
    return " ".join(html.unescape(_TAG.sub(" ", raw or "")).split())


def _when(raw: str | None) -> datetime | None:
    if not raw:
        return None
    raw = raw.strip()
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))  # Atom
    except ValueError:
        try:
            dt = parsedate_to_datetime(raw)  # RSS (RFC 822)
        except (TypeError, ValueError):
            return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


_ENTRY = re.compile(r"<(item|entry)\b.*?</\1\s*>", re.S)
_XMLNS = re.compile(r"""xmlns(?::[\w.-]+)?\s*=\s*(?:"[^"]*"|'[^']*')""")
_HTML = re.compile(r"\s*(?:<!--.*?-->\s*)*<(?:!doctype\s+html|html)\b", re.I | re.S)
_PAGE_TITLE = re.compile(r"<title[^>]*>(.*?)</title>", re.I | re.S)


class NotAFeed(ET.ParseError):
    """The server answered with something that is not a feed, usually an HTML page."""


def _salvage(xml_text: str, why: ET.ParseError) -> tuple[ET.Element, int]:
    """What can be read of a feed that is not well-formed XML: each entry parsed by itself,
    so one bad entry (a stray `<` in a title, say) costs that entry and not the feed.
    Returns a root holding the readable entries, and how many were not readable."""
    if _HTML.match(xml_text):
        title = _PAGE_TITLE.search(xml_text)
        about = f' titled "{_clean(title.group(1))[:80]}"' if title else ""
        raise NotAFeed(f"the server sent an HTML page{about}, not a feed") from None
    blocks = [m.group(0) for m in _ENTRY.finditer(xml_text)]
    if not blocks:
        raise why
    # The entries use prefixes declared on the document's root element.
    declared = " ".join(dict.fromkeys(_XMLNS.findall(xml_text[: xml_text.find(blocks[0])])))
    root = ET.Element("salvaged")
    lost = 0
    for block in blocks:
        try:
            root.extend(ET.fromstring(f"<w {declared}>{block}</w>"))
        except ET.ParseError:
            lost += 1
    if lost == len(blocks):
        raise why
    return root, lost


def parse_feed(xml_text: str, feed: Feed, skipped: list[int] | None = None) -> list[Item]:
    """Entries of an RSS or Atom document. Entries without a title, link or date are skipped.
    If the document is not well-formed, the entries that are get read anyway and the number
    that are not is appended to `skipped`."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        root, lost = _salvage(xml_text, exc)
        if skipped is not None:
            skipped.append(lost)
    if root.tag.rsplit("}", 1)[-1].lower() == "html":  # well-formed, and still a web page
        raise NotAFeed("the server sent an HTML page, not a feed")
    rows: list[tuple[str, str, str, str | None, str]] = []  # title, link, text, date, guid
    for it in root.iter("item"):  # RSS
        rows.append(
            (
                it.findtext("title") or "",
                (it.findtext("link") or "").strip(),
                it.findtext("description") or it.findtext(CONTENT) or "",
                it.findtext("pubDate") or it.findtext("{http://purl.org/dc/elements/1.1/}date"),
                it.findtext("guid") or "",
            )
        )
    for en in root.iter(f"{ATOM}entry"):
        links = en.findall(f"{ATOM}link")
        link = next(
            (x.get("href", "") for x in links if x.get("rel", "alternate") == "alternate"),
            links[0].get("href", "") if links else "",
        )
        rows.append(
            (
                en.findtext(f"{ATOM}title") or "",
                link,
                en.findtext(f"{ATOM}summary") or en.findtext(f"{ATOM}content") or "",
                en.findtext(f"{ATOM}published") or en.findtext(f"{ATOM}updated"),
                en.findtext(f"{ATOM}id") or "",
            )
        )
    items: list[Item] = []
    for title, link, text, date, guid in rows:
        published = _when(date)
        if not _clean(title) or not link.startswith("http") or published is None:
            continue
        key = hashlib.sha256((guid or link).encode()).hexdigest()[:12]
        items.append(
            Item(
                id=f"feed:{feed.name}:{key}",
                source="feeds",
                title=_clean(title),
                abstract=_clean(text)[:4000],
                categories=[feed.name],
                url=link,
                published=published,
                extra={"feed": feed.name, "official": feed.official}
                | ({"open_page": True} if feed.open_pages else {}),
            )
        )
    return items


# All feeds share one cursor, and the feeds that answer move it on. One that was down for a few days,
# or that dates a post back, would lose its posts, so the last week is read again every time (a feed
# is one page whatever we ask for, and the library de-duplicates).
REVISIT = timedelta(days=7)


@register
class FeedSource:
    name = "feeds"
    version = "1"

    def __init__(
        self,
        client: httpx.Client | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._client = client
        self._now = now
        self.warnings: dict[str, str] = {}
        self.notes: dict[str, str] = {}  # read, but imperfectly; not a failure

    def fetch(self, since: datetime, interests: InterestModel) -> list[Item]:
        self.warnings, self.notes = {}, {}
        if not interests.feeds:
            return []
        since = min(since, self._now() - REVISIT)
        own = self._client is None
        http = self._client or httpx.Client(
            timeout=30.0,
            headers={
                "User-Agent": "research-scout/0.1",
                # Some servers answer a request that does not ask for a feed with a web page.
                "Accept": "application/rss+xml, application/atom+xml, application/xml;q=0.9, "
                "text/xml;q=0.8, */*;q=0.1",
            },
            follow_redirects=True,
        )
        found: dict[str, Item] = {}
        try:
            for feed in interests.feeds:
                try:
                    resp = http.get(feed.url)
                    resp.raise_for_status()
                    skipped: list[int] = []
                    entries = parse_feed(resp.text, feed, skipped)
                    if skipped:
                        self.notes[feed.name] = (
                            f"not well-formed XML: {skipped[0]} entr(ies) unreadable, "
                            f"{len(entries)} read"
                        )
                except (httpx.HTTPError, ET.ParseError) as exc:
                    self.warnings[feed.name] = error_text(exc, 200)
                    continue
                for item in entries:
                    if item.published >= since:
                        found.setdefault(item.id, item)
        finally:
            if own:
                http.close()
        if len(self.warnings) == len(interests.feeds):
            raise RuntimeError(f"every feed failed: {self.warnings}")
        return list(found.values())
