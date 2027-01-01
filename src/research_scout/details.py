"""Extra evidence for vetting, fetched only for the few items that are escalated.

    a repository, or a post that links straight to one   its README
    an arXiv paper, or a post that links to one          its full text, cut down (papers.py)
    a Hugging Face model, dataset or Space               its card
    a Hugging Face blog post                             the post
    a link another agent sent (source "peers")           the linked page itself, opened safely
    a page a scouting round found (source "scouting")    the same
    anything else                                        nothing

When nothing comes back the vetter works from the abstract. Either way the verdict records
what was read (`evidence`: readme, paper_html, paper_pdf or abstract_only), so a verdict is
never taken as better informed than it was.

Nothing came back has three causes, and they are kept apart (`MISSING`), because the vetter
used to be told "no evidence" for all three and then marked a repository down for having no
README when GitHub had only refused the call:

    no_readme            GitHub says the repository has none (404)
    readme_unreachable   the call failed or was refused (a rate limit, most often)
    paper_unreachable    no text, and arXiv did not answer for the page or for the PDF

An item whose evidence is missing waits a run or two before it is vetted (pipeline.py).

A link from another agent arrives with nothing but that agent's words about it, so without the
page the vetter would only be judging the sales pitch. The page is opened the way the peers lane
opens anything (https, public addresses only, each redirect checked, small), and a link that
does not open says so in the evidence, which is itself a finding.
"""

from __future__ import annotations

import codecs
import hashlib
import html
import os
import re
import unicodedata
from collections.abc import Sequence
from email.message import Message

import httpx

from .models import Item
from .papers import KeptPages, PaperReader, arxiv_id
from .safeurl import ACCEPT_ENCODING, UnsafeAddress, check_url, read_up_to, resolve, within

REPO_URL = "https://api.github.com/repos/{full_name}"
README_URL = REPO_URL + "/readme"
README_CHARS = 12_000
USER_AGENT = "research-scout/0.1"
PEERS = "peers"  # peers.SOURCE; not imported, so this module loads without the peers lane
FEEDS = "feeds"
SCOUTING = "scouting"
# What a scouting find says of a page that carries no date (sources/scouting.py).
NO_DATE = "It gives no date."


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
# Evidence that should be there and is not. Each is an empty text with its own kind.
MISSING = frozenset({"no_readme", "readme_unreachable", "paper_unreachable"})


def kind_of(detail: str) -> str:
    if not detail:
        kind = getattr(detail, "kind", "")
        return kind if kind in MISSING else "abstract_only"
    return getattr(detail, "kind", "detail")


# Kinds that say nothing beyond the abstract was read.
UNREAD = frozenset({"", "abstract_only", "page_unreachable"}) | MISSING
SKETCH_SIZE = 128
_WORD = re.compile(r"[^\W_]+")


def _words(detail: str) -> list[str]:
    """The evidence as words: letters and digits of any script, compatibility forms folded
    (the "fi" ligature a PDF gives is two letters) and case ignored. Spacing, punctuation and
    markup do not count, so the same text rendered again is the same words."""
    return _WORD.findall(unicodedata.normalize("NFKC", detail).casefold())


def fingerprint(detail: str) -> str:
    """A short hash of evidence text, to tell later whether the evidence changed (held.py).
    "" when there is no text, or when the text is only a note that a link did not open."""
    if kind_of(detail) in UNREAD:
        return ""
    text = "".join(_words(detail))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16] if text else ""


def sketch(detail: str) -> list[int]:
    """The SKETCH_SIZE smallest hashes of the evidence's three-word phrases: a bottom-k
    MinHash sketch. Two of them say about how much two texts share (`overlap`) without either
    text being kept. [] where `fingerprint` is ""."""
    return sorted(_phrases(detail))[:SKETCH_SIZE]


def _phrases(detail: str) -> set[int]:
    words = [] if kind_of(detail) in UNREAD else _words(detail)
    if not words:
        return set()
    phrases = {" ".join(words[n : n + 3]) for n in range(max(1, len(words) - 2))}
    return {
        int.from_bytes(hashlib.blake2b(p.encode("utf-8"), digest_size=6).digest(), "big")
        for p in phrases
    }


def still_there(marks: Sequence[int], detail: str) -> float:
    """The share of an earlier text's three-word phrases that stand in this one, estimated from
    the earlier text's sketch, which is a uniform sample of them."""
    now = _phrases(detail)
    return sum(1 for h in marks if h in now) / len(marks) if marks else 0.0


def overlap(a: Sequence[int], b: Sequence[int]) -> float | None:
    """The share of three-word phrases two texts have in common, out of all the phrases in
    either (their Jaccard overlap), estimated from their sketches. None when one is missing.

    The k smallest hashes of the two sketches together are the k smallest of all the phrases
    in either text, which is a uniform sample of those phrases, and a sampled phrase is in
    both texts exactly when it is in both sketches. So the share of the sample found in both
    estimates the overlap without bias, with a standard error of about
    sqrt(J * (1 - J) / k): 0.02 near J = 0.95 for k = 128, never over 0.045, and exact when
    the two texts together have fewer than k phrases."""
    if not a or not b:
        return None
    in_a, in_b = set(a), set(b)
    sample = sorted(in_a | in_b)[:SKETCH_SIZE]
    return sum(1 for h in sample if h in in_a and h in in_b) / len(sample)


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
    if kind == "no_readme":
        return "the description only (the repository has no README)"
    if kind == "readme_unreachable":
        return "the description only (the README could not be fetched)"
    if kind == "paper_unreachable":
        return "the abstract only (the paper's text could not be fetched)"
    return "the abstract only"


def _repo(item: Item) -> str | None:
    """The GitHub repository this item is, or links straight to (a Show HN post often does)."""
    if item.source == "github":
        return item.id.removeprefix("github:")
    m = _GITHUB_REPO.match(item.url)
    return m.group(1) if m else None


def github_auth() -> dict[str, str]:
    """The avatar's token for reading a public README, when the job has one. Without it the
    limit is 60 calls an hour for the whole address, and Cloud Run shares its addresses."""
    token = os.environ.get("AVATAR_GITHUB_TOKEN", "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


# Badges and pictures, and the address behind a link: noise at the top of most READMEs.
_MD_IMAGE = re.compile(r"!\[[^\[\]]{0,300}\]\([^()\s]{0,500}\)")
_MD_LINK = re.compile(r"\[([^\[\]]{0,300})\]\([^()\s]{0,500}\)")
README_START_CHARS = 1_500


def readme_start(full_name: str, http: httpx.Client) -> str:
    """The first words of a repository's README, without badges and markup: what an abstract is
    to a paper. "" when there is none or it could not be read."""
    return plain_start(str(_readme(full_name, http)))


def plain_start(markdown: str) -> str:
    text = _page_text(markdown[: 8 * README_START_CHARS])
    text = _MD_LINK.sub(r"\1", _MD_IMAGE.sub("", text))
    return " ".join(text.split())[:README_START_CHARS]


HF = "hf:"
HF_POST = "hf:posts/"
_FRONT_MATTER = re.compile(r"\A---\r?\n.*?\n---[ \t]*(?:\r?\n|\Z)", re.S)
_POST_BODY = '<div class="blog-content'


def hf_card(item: Item, http: httpx.Client) -> Evidence:
    """The card (README) of a Hugging Face model, dataset or Space, without its settings."""
    try:
        resp = http.get(f"{item.url}/resolve/main/README.md", follow_redirects=True)
    except httpx.HTTPError:
        return Evidence("", "readme_unreachable")
    if resp.status_code == 404:
        return Evidence("", "no_readme")
    if resp.status_code != 200:
        return Evidence("", "readme_unreachable")
    if resp.headers.get("content-type", "").startswith(("text/html", "application/json")):
        return Evidence("", "readme_unreachable")
    text = _FRONT_MATTER.sub("", resp.text).strip()
    return Evidence(text[:README_CHARS], "readme") if text else Evidence("", "no_readme")


def hf_post(item: Item, http: httpx.Client) -> Evidence:
    """The words of a post on the Hugging Face blog, without the site around them."""
    try:
        resp = http.get(item.url, follow_redirects=True)
    except httpx.HTTPError:
        return Evidence("", "page_unreachable")
    start = resp.text.find(_POST_BODY) if resp.status_code == 200 else -1
    if start < 0:
        return Evidence("", "page_unreachable")
    # Buttons, the title, the authors and the contents come before the first paragraph.
    first = resp.text.find("<p>", start)
    text = _page_text(resp.text[first if first >= 0 else start :])
    return Evidence(text[:PAGE_CHARS], "page") if text else Evidence("", "page_unreachable")


def _private(about: httpx.Response) -> bool:
    try:
        return bool(about.json().get("private"))
    except (ValueError, AttributeError):
        return False


def _readme(full_name: str, http: httpx.Client) -> Evidence:
    auth = github_auth()
    try:
        resp = http.get(
            README_URL.format(full_name=full_name),
            headers={
                "Accept": "application/vnd.github.raw+json",
                "X-GitHub-Api-Version": "2022-11-28",
                **auth,
            },
            follow_redirects=True,  # a renamed repository answers 301 with its new address
        )
        if auth and resp.status_code == 200:
            # The token can also read the avatar's private repositories. A link to one of
            # those gets what anyone else would get.
            about = http.get(REPO_URL.format(full_name=full_name), headers=auth)
            if about.status_code != 200:
                return Evidence("", "readme_unreachable")
            if _private(about):
                return Evidence("", "no_readme")
    except httpx.HTTPError:
        return Evidence("", "readme_unreachable")
    if resp.status_code == 200 and not resp.text.strip():
        if resp.headers.get("content-type", "").startswith("application/json"):
            return Evidence("", "readme_unreachable")
    if resp.status_code == 404 or (resp.status_code == 200 and not resp.text.strip()):
        return Evidence("", "no_readme")
    if resp.status_code != 200:
        return Evidence("", "readme_unreachable")
    kind = resp.headers.get("content-type", "")
    if kind.startswith(("text/html", "application/json")):  # a raw README is neither
        return Evidence("", "readme_unreachable")
    return Evidence(resp.text[:README_CHARS], "readme")


PAGE_CHARS = 12_000
PAGE_BYTES = 512 * 1024
PAGE_SECONDS = 60.0
MAX_REDIRECTS = 3
# No pattern here may scan past the next "<": a page of nothing but "<" would take minutes.
_TAG = re.compile(r"<(?:(script|style|noscript|svg)\b[^<>]*|[^<>]+)>", re.I)
_TITLE = re.compile(r"<title\b[^<>]*>([^<]*)", re.I)
_TEXTUAL = ("text/", "application/json", "application/xml", "application/xhtml")


def _page_text(raw: str) -> str:
    """An HTML page without its tags, scripts, styles and drawings, in one pass."""
    out: list[str] = []
    pos = 0
    unclosed: set[str] = set()
    while m := _TAG.search(raw, pos):
        out.append(raw[pos : m.start()])
        pos = m.end()
        name = (m.group(1) or "").lower()
        if name and name not in unclosed:
            if end := re.compile(f"</{name}", re.I).search(raw, pos):
                pos = end.start()
            else:
                unclosed.add(name)
    return " ".join(html.unescape(" ".join([*out, raw[pos:]])).split())


def _charset(name: str | None) -> str:
    try:
        found = codecs.lookup(name or "utf-8").name
    except LookupError:
        return "utf-8"
    return "utf-8" if found == "punycode" else found  # punycode takes a minute for 512 KB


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
    512 KB read, and a minute for all of it. Never raises."""
    try:
        return within(PAGE_SECONDS, lambda: _read_page(url, http, resolver))
    except httpx.HTTPError as exc:
        return _unreachable(url, type(exc).__name__)


def _read_page(url: str, http: httpx.Client, resolver: object | None) -> Evidence:
    res = resolver or resolve
    current = url
    try:
        for _ in range(MAX_REDIRECTS + 1):
            check_url(current, res)  # type: ignore[arg-type]
            with http.stream(
                "GET", current, headers=ACCEPT_ENCODING, follow_redirects=False
            ) as resp:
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
                body = read_up_to(resp, PAGE_BYTES)
                raw = body.decode(_charset(msg.get_content_charset()), errors="replace")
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
        text = _page_text(raw)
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
        if text:
            return Evidence(text, kind)
        return Evidence("", kind) if kind in MISSING else NONE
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
        kept: KeptPages | None = None,
    ) -> None:
        self._kept = kept
        self.readmes = readmes
        self.papers = papers
        self.pages = pages
        self._resolver = resolver
        self._http: httpx.Client | None = None
        self._reader: PaperReader | None = None

    def _client(self) -> httpx.Client:
        if self._http is None:
            self._http = httpx.Client(timeout=30.0, headers={"User-Agent": USER_AGENT})
            self._reader = PaperReader(self._http, kept=self._kept)
        return self._http

    def __call__(self, item: Item) -> Evidence:
        is_repo = _repo(item) is not None
        if item.source == PEERS and not is_repo and arxiv_id(item) is None:
            return read_page(item.url, self._client(), self._resolver) if self.pages else NONE
        if item.source in (FEEDS, SCOUTING) and item.extra.get("open_page"):
            return read_page(item.url, self._client(), self._resolver) if self.pages else NONE
        if item.id.startswith(HF_POST):
            return hf_post(item, self._client()) if self.pages else NONE
        if item.id.startswith(HF):
            return hf_card(item, self._client()) if self.readmes else NONE
        if (is_repo and not self.readmes) or (not is_repo and not self.papers):
            return NONE
        if not is_repo and arxiv_id(item) is None:
            return NONE
        return fetch_detail(item, self._client(), self._reader)
