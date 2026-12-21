"""Extra evidence for vetting, fetched only for the few items that are escalated.

    a repository, or a post that links straight to one   its README
    an arXiv paper, or a post that links to one          its full text, cut down (papers.py)
    a link another agent sent (source "peers")           the linked page itself, opened safely
    anything else                                        nothing

When nothing comes back the vetter works from the abstract. Either way the verdict records
what was read (`evidence`: readme, paper_html, paper_pdf or abstract_only), so a verdict is
never taken as better informed than it was.

A link from another agent arrives with nothing but that agent's words about it, so without the
page the vetter would only be judging the sales pitch. The page is opened the way the peers lane
opens anything (https, public addresses only, each redirect checked, small), and a link that
does not open says so in the evidence, which is itself a finding.
"""

from __future__ import annotations

import html
import re
from email.message import Message

import httpx

from .models import Item
from .papers import PaperReader, arxiv_id
from .safeurl import UnsafeAddress, check_url, resolve

README_URL = "https://api.github.com/repos/{full_name}/readme"
README_CHARS = 12_000
USER_AGENT = "research-scout/0.1"
PEERS = "peers"  # peers.SOURCE; not imported, so this module loads without the peers lane


_GITHUB_REPO = re.compile(r"^https://github\.com/([\w.-]+/[\w.-]+?)(?:\.git)?/?$")


class Evidence(str):
    """Evidence text that also says what kind it is. A plain string still works wherever
    evidence is expected (its kind is then just "detail")."""

    kind: str

    def __new__(cls, text: str, kind: str) -> Evidence:
        obj = super().__new__(cls, text)
        obj.kind = kind
        return obj


NONE = Evidence("", "abstract_only")


def kind_of(detail: str) -> str:
    if not detail:
        return "abstract_only"
    return getattr(detail, "kind", "detail")


def basis(kind: object) -> str:
    """What the vetter read, in words, for digests and notifications. "detail" is what
    judgements made before papers were read call a README."""
    if kind in ("detail", "readme"):
        return "the README"
    if kind in ("paper_html", "paper_pdf"):
        return "the paper's text"
    if kind == "page":
        return "the linked page"
    if kind == "page_unreachable":
        return "a failed attempt to open the link"
    return "the abstract only"


def _repo(item: Item) -> str | None:
    """The GitHub repository this item is, or links straight to (a Show HN post often does)."""
    if item.source == "github":
        return item.id.removeprefix("github:")
    m = _GITHUB_REPO.match(item.url)
    return m.group(1) if m else None


def _readme(full_name: str, http: httpx.Client) -> Evidence:
    try:
        resp = http.get(
            README_URL.format(full_name=full_name),
            headers={
                "Accept": "application/vnd.github.raw+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
    except httpx.HTTPError:
        return NONE
    if resp.status_code != 200 or not resp.text:
        return NONE
    return Evidence(resp.text[:README_CHARS], "readme")


PAGE_CHARS = 12_000
PAGE_BYTES = 512 * 1024
MAX_REDIRECTS = 3
_TAG = re.compile(r"<(script|style|noscript|svg)[^>]*>.*?</\1>|<[^>]+>", re.S | re.I)
_TITLE = re.compile(r"<title[^>]*>(.*?)</title>", re.S | re.I)
_TEXTUAL = ("text/", "application/json", "application/xml", "application/xhtml")


def _unreachable(url: str, why: str) -> Evidence:
    return Evidence(
        f"The avatar tried to open this link ({url[:300]}) and could not: {why}. Nothing on "
        "the page was read.",
        "page_unreachable",
    )


def read_page(url: str, http: httpx.Client, resolver: object | None = None) -> Evidence:
    """The page a link points to, as text, or a note that it could not be opened.

    Same rules as everything else the peers lane opens: https on port 443, every address the
    host resolves to must be public, at most three redirects (each checked again), at most
    512 KB read. Never raises."""
    res = resolver or resolve
    current = url
    try:
        for _ in range(MAX_REDIRECTS + 1):
            check_url(current, res)  # type: ignore[arg-type]
            with http.stream("GET", current, follow_redirects=False) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    nxt = resp.headers.get("location", "")
                    if not nxt:
                        return _unreachable(url, f"HTTP {resp.status_code} with no location")
                    current = str(resp.url.join(nxt))
                    continue
                if resp.status_code == 402:
                    return _unreachable(url, "the site asked for payment (HTTP 402)")
                if resp.status_code != 200:
                    return _unreachable(url, f"HTTP {resp.status_code}")
                msg = Message()
                msg["content-type"] = resp.headers.get("content-type", "text/html")
                ctype = msg.get_content_type()
                if not ctype.startswith(_TEXTUAL):
                    return _unreachable(url, f"it is a {ctype} file, not a page")
                body = b""
                for chunk in resp.iter_bytes():
                    body += chunk
                    if len(body) > PAGE_BYTES:
                        body = body[:PAGE_BYTES]
                        break
                raw = body.decode(msg.get_content_charset() or "utf-8", errors="replace")
                break
        else:
            return _unreachable(url, f"more than {MAX_REDIRECTS} redirects")
    except UnsafeAddress as exc:
        return _unreachable(url, f"not opened for safety ({exc})")
    except httpx.HTTPError as exc:
        return _unreachable(url, type(exc).__name__)
    title = ""
    if "html" in ctype:
        m = _TITLE.search(raw)
        title = " ".join(html.unescape(m.group(1)).split())[:200] if m else ""
        text = " ".join(html.unescape(_TAG.sub(" ", raw)).split())
    else:
        text = raw.strip()
    if not text:
        return _unreachable(url, "the page is empty")
    where = f" (after redirects: {current[:300]})" if current != url else ""
    head = f"The linked page, opened by the avatar{where}. Title: {title or '(none)'}.\n"
    return Evidence(head + text[:PAGE_CHARS], "page")


def fetch_detail(
    item: Item, client: httpx.Client | None = None, papers: PaperReader | None = None
) -> Evidence:
    """Return more text about the item, or "" when there is none. Never raises on HTTP errors:
    missing evidence is a normal case, and the verdict says what it was based on."""
    full_name = _repo(item)
    paper = arxiv_id(item) if full_name is None else None
    if full_name is None and paper is None:
        return NONE
    own = client is None
    http = client or httpx.Client(timeout=30.0, headers={"User-Agent": USER_AGENT})
    try:
        if full_name is not None:
            return _readme(full_name, http)
        assert paper is not None
        text, kind = (papers or PaperReader(http)).read(paper)
        return Evidence(text, kind) if text else NONE
    finally:
        if own:
            http.close()


class DetailFetcher:
    """One fetcher for a whole run: one connection, and one clock for arXiv's pacing, shared
    by every item vetted in the run."""

    def __init__(
        self,
        *,
        readmes: bool = True,
        papers: bool = True,
        pages: bool = True,
        resolver: object | None = None,
    ) -> None:
        self.readmes = readmes
        self.papers = papers
        self.pages = pages
        self._resolver = resolver
        self._http: httpx.Client | None = None
        self._reader: PaperReader | None = None

    def _client(self) -> httpx.Client:
        if self._http is None:
            self._http = httpx.Client(timeout=30.0, headers={"User-Agent": USER_AGENT})
            self._reader = PaperReader(self._http)
        return self._http

    def __call__(self, item: Item) -> Evidence:
        is_repo = _repo(item) is not None
        if item.source == PEERS and not is_repo and arxiv_id(item) is None:
            return read_page(item.url, self._client(), self._resolver) if self.pages else NONE
        if (is_repo and not self.readmes) or (not is_repo and not self.papers):
            return NONE
        if not is_repo and arxiv_id(item) is None:
            return NONE
        return fetch_detail(item, self._client(), self._reader)
