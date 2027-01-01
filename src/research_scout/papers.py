"""Full text of an arXiv paper, cut down to the parts a sceptical reader needs.

The vetter used to judge a paper from its abstract, which is the authors' own summary of
their own work. Whether the claims follow from what is shown is in the body: the experiments,
the baselines, the limitations. This module fetches that body for the few papers that are
escalated, and nothing else.

Where the text comes from, in order:

    1. arXiv's HTML rendering (arxiv.org/html/<id>), which exists for most papers submitted
       as TeX since late 2023 and keeps the section structure.
    2. The PDF (export.arxiv.org/pdf/<id>), read with pypdf when that package is installed.
       PDF text has no reliable structure, so the cut is cruder.

A paper runs to 50,000 characters and more. Sending all of it to the vetting model for every
escalated paper would cost several times what the rest of the prompt does, and most of it
(derivations, related work, references, appendices) does not bear on credibility. So the text
is cut to a fixed budget: the sections that carry claims and evidence get most of it, the
rest get a short look, references and appendices get none. Every cut is marked, so the model
knows it is reading an excerpt and what was left out.

arXiv asks automated readers to go slowly; calls here are spaced three seconds apart, and a
run reads at most as many papers as it vets (about ten).
"""

from __future__ import annotations

import io
import re
import time
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from html.parser import HTMLParser

import httpx

from .models import Item

HTML_URL = "https://arxiv.org/html/{arxiv_id}"
PDF_URL = "https://export.arxiv.org/pdf/{arxiv_id}"

PAPER_BUDGET_CHARS = 24_000
KEY_SECTION_CHARS = 5_000
OTHER_SECTION_CHARS = 1_200
MIN_USEFUL_CHARS = 3_000  # less than this is an error page or a stub, not a paper
MAX_PDF_BYTES = 20_000_000
MAX_PDF_PAGES = 40
ARXIV_DELAY_SECONDS = 3.0
CUT = " [... cut ...]"

# Sections that say what is claimed and what supports it.
_KEY = re.compile(
    r"introduction|experiment|evaluation|result|benchmark|numerical|simulation|empirical|"
    r"ablation|limitation|threat|discussion|conclusion|summary",
    re.I,
)
# Sections that do not bear on whether the claims hold. Everything from the references on is
# dropped too: appendices come after them.
_SKIP = re.compile(
    r"acknowledg|funding|author contribution|ethics statement|impact statement", re.I
)
_END = re.compile(r"^\W*(?:[\dIVX]+\W+)?(?:references|bibliography|appendix|appendices)\b", re.I)


@dataclass(frozen=True)
class Section:
    heading: str
    text: str


class _Sections(HTMLParser):
    """Split a page into sections at its h1/h2 headings.

    Formulas are kept as their TeX source (the `alttext` LaTeXML writes on each <math>), since
    the MathML inside is unreadable as text. Scripts, styles, navigation and the reference
    list's markup are skipped.
    """

    _SKIP_TAGS = frozenset({"head", "script", "style", "nav", "header", "footer", "button", "svg"})
    _BREAK_TAGS = frozenset(
        {"p", "div", "section", "li", "tr", "figcaption", "h3", "h4", "h5", "br"}
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.sections: list[Section] = []
        self._heading = ""
        self._buf: list[str] = []
        self._in_heading = False
        self._head_buf: list[str] = []
        self._skip_depth = 0
        self._math_depth = 0

    def _flush(self) -> None:
        text = re.sub(r"[ \t\r\f\v]+", " ", "".join(self._buf))
        text = re.sub(r" ?\n[ \n]*", "\n", text).strip()
        if text or self._heading:
            self.sections.append(Section(self._heading, text))
        self._buf = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._math_depth:
            if tag == "math":
                self._math_depth += 1
            return
        if self._skip_depth:
            if tag in self._SKIP_TAGS:
                self._skip_depth += 1
            return
        if tag in self._SKIP_TAGS:
            self._skip_depth = 1
        elif tag == "math":
            self._math_depth = 1
            alt = dict(attrs).get("alttext") or ""
            (self._head_buf if self._in_heading else self._buf).append(f" {alt} ")
        elif tag in ("h1", "h2"):
            self._flush()
            self._in_heading, self._head_buf = True, []
        elif tag in self._BREAK_TAGS:
            self._buf.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self._math_depth:
            if tag == "math":
                self._math_depth -= 1
            return
        if self._skip_depth:
            if tag in self._SKIP_TAGS:
                self._skip_depth -= 1
            return
        if tag in ("h1", "h2") and self._in_heading:
            self._heading = " ".join("".join(self._head_buf).split())
            self._in_heading = False
        elif tag in self._BREAK_TAGS:
            self._buf.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth or self._math_depth:
            return
        (self._head_buf if self._in_heading else self._buf).append(data)

    def close(self) -> None:
        super().close()
        self._flush()


def html_sections(html: str) -> list[Section]:
    parser = _Sections()
    parser.feed(html)
    parser.close()
    return parser.sections


def select(sections: list[Section], budget: int = PAPER_BUDGET_CHARS) -> str:
    """Cut a paper to `budget` characters, in reading order, spending most of it on the
    sections that carry claims and evidence.

    Each kept section gets up to an allowance (large for key sections, small for the rest).
    The allowances are raised or lowered together until the text fills the budget: short
    sections stay whole and only the long ones give up room, so a paper with many sections
    still shows something of each key one, and one that fits is there in full.
    """
    kept: list[tuple[Section, int]] = []
    for s in sections:
        if _END.search(s.heading):
            break
        if not s.text or _SKIP.search(s.heading):
            continue
        kept.append((s, KEY_SECTION_CHARS if _KEY.search(s.heading) else OTHER_SECTION_CHARS))
    if not kept:
        return ""
    overhead = sum(len(s.heading) + 6 + len(CUT) for s, _ in kept)
    room = max(budget - overhead, 0)

    def used(level: float) -> int:
        return sum(min(len(s.text), int(cap * level)) for s, cap in kept)

    level = float(max(-(-len(s.text) // cap) for s, cap in kept))  # every section whole
    if used(level) > room:
        lo, hi = 0.0, level
        for _ in range(30):  # bisection on the allowance level; used() is monotone in it
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if used(mid) <= room else (lo, mid)
        level = lo
    parts: list[str] = []
    for s, cap in kept:
        take = min(len(s.text), int(cap * level))
        body = s.text[:take] + (CUT if take < len(s.text) else "")
        parts.append(f"## {s.heading}\n{body}" if s.heading else body)
    return "\n\n".join(parts)[:budget]


def whole(sections: list[Section], budget: int) -> str:
    """The body of a paper, every section in reading order, for the few papers that are read in
    full. Only a paper longer than `budget` is cut, in the middle."""
    parts = []
    for s in sections:
        if _END.search(s.heading):
            break
        if s.text and not _SKIP.search(s.heading):
            parts.append(f"## {s.heading}\n{s.text}" if s.heading else s.text)
    return cut_plain("\n\n".join(parts), budget)


def cut_plain(text: str, budget: int = PAPER_BUDGET_CHARS) -> str:
    """Cut unstructured text (from a PDF): the opening, which holds the claims, and the end of
    the body before the references, which holds results, limitations and conclusions."""
    text = re.sub(r"[ \t]+", " ", text).strip()
    refs = [m.start() for m in re.finditer(r"\n\s*(?:references|bibliography)\s*\n", text, re.I)]
    # The last such heading past the first third; an earlier one is a table of contents.
    late = [i for i in refs if i > len(text) // 3]
    if late:
        text = text[: late[-1]]
    if len(text) <= budget:
        return text
    head = budget * 2 // 5
    tail = budget - head - len(CUT) - 1
    return f"{text[:head]}{CUT}\n{text[-tail:]}"


def pdf_text(data: bytes) -> str:
    """Text of a PDF's first pages, or "" when pypdf is not installed or cannot read it."""
    try:
        from pypdf import PdfReader
    except ImportError:
        return ""
    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [reader.pages[i] for i in range(min(len(reader.pages), MAX_PDF_PAGES))]
        return "\n".join(p.extract_text() or "" for p in pages)
    except Exception:  # noqa: BLE001 - a malformed PDF is a missing-evidence case, not a crash
        return ""


def arxiv_id(item: Item) -> str | None:
    """The arXiv identifier this item is, or links to (a post can link to a paper)."""
    if item.source == "arxiv":
        return item.id.removeprefix("arxiv:")
    m = re.match(
        r"^https?://(?:www\.)?arxiv\.org/(?:abs|pdf|html)/([\w.\-/]+?)(?:v\d+)?(?:\.pdf)?/?$",
        item.url,
    )
    return m.group(1) if m else None


# Answers that mean "not now", as opposed to "this paper has no such page".
TRY_LATER = frozenset({401, 403, 429, 500, 502, 503, 504})


class KeptPages:
    """The HTML pages of papers opened in one run, compressed, so that the step that prepares
    the cards (briefs.py) reads what the vetter's step fetched and arXiv is asked once."""

    def __init__(self, most: int = 60) -> None:
        self._most = most
        self._pages: dict[str, tuple[bytes, str]] = {}

    def keep(self, paper_id: str, html: str, url: str) -> None:
        if len(self._pages) < self._most:
            self._pages[paper_id] = (zlib.compress(html.encode("utf-8", "replace")), url)

    def take(self, paper_id: str) -> tuple[str, str] | None:
        """(the page, the address it came from), once: it is let go when it is taken."""
        found = self._pages.pop(paper_id, None)
        return (zlib.decompress(found[0]).decode("utf-8"), found[1]) if found else None


class PaperReader:
    """Fetches paper text, keeping arXiv's requested gap between calls."""

    def __init__(
        self,
        client: httpx.Client,
        *,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        kept: KeptPages | None = None,
    ) -> None:
        self._kept = kept
        self._http = client
        self._sleep = sleep
        self._clock = clock
        self._last: float | None = None

    def _get(self, url: str) -> httpx.Response | None:
        if self._last is not None:
            wait = ARXIV_DELAY_SECONDS - (self._clock() - self._last)
            if wait > 0:
                self._sleep(wait)
        try:
            return self._http.get(url, follow_redirects=True)
        except httpx.HTTPError:
            return None
        finally:
            self._last = self._clock()

    def read(self, paper_id: str, full: int = 0) -> tuple[str, str]:
        """(text, kind): kind is "paper_html", "paper_pdf", or "" when nothing usable came back.
        `full` asks for the whole body, up to that many characters, instead of the excerpt.
        With no text, kind is "paper_unreachable" when arXiv did not answer for one of the forms
        (no connection, or a "try later" status), which is not the paper's fault and may be
        different tomorrow. One is enough: many papers have no HTML form, so a PDF that did not
        answer is all there was to read."""
        down = False
        resp = self._get(HTML_URL.format(arxiv_id=paper_id))
        if resp is not None and resp.status_code == 200:
            sections = html_sections(resp.text)
            text = whole(sections, full) if full else select(sections)
            if len(text) >= MIN_USEFUL_CHARS:
                if self._kept is not None:
                    self._kept.keep(paper_id, resp.text, str(resp.url))
                return text, "paper_html"
        down = resp is None or resp.status_code in TRY_LATER
        resp = self._get(PDF_URL.format(arxiv_id=paper_id))
        if resp is not None and resp.status_code == 200 and not resp.content.startswith(b"%PDF"):
            resp = None  # a web page where the PDF should be: not the paper's fault
        if resp is not None and resp.status_code == 200 and len(resp.content) <= MAX_PDF_BYTES:
            text = cut_plain(pdf_text(resp.content), full or PAPER_BUDGET_CHARS)
            if len(text) >= MIN_USEFUL_CHARS:
                return text, "paper_pdf"
        down = down or resp is None or resp.status_code in TRY_LATER
        return "", "paper_unreachable" if down else ""
