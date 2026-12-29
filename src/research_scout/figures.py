"""A picture on the card: the paper's own key figure, by its address.

the owner asked for a hook in short form, "a video GIF or something". For research the honest
picture is the work's own: the figure the paper itself leans on. arXiv's HTML rendering of a
paper (arxiv.org/html/<id>) holds every figure as an image with its caption, so nothing has to
be drawn or guessed.

Which figure is the key one is decided by the paper, not by a model: the figure its text
points at most often (LaTeXML writes each "Figure 3" in the text as a link to the figure), the
earlier one on a tie, and figures after the reference list (appendices) only when the body has
none. That is a rule a reader can check against the page.

What is kept is the figure's address and its caption, never the image. The card hands the
address to Telegram, whose servers fetch the image from arXiv to show it in the owner's private
chat. The avatar's public surfaces do not use this table: a public post may carry only the
avatar's own plots, or a figure whose licence allows reuse.

An address is kept only if it is an https address of an image under arxiv.org/html/, so
nothing a page's markup says can point the card anywhere else.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from html.parser import HTMLParser
from typing import TYPE_CHECKING
from urllib.parse import urljoin, urlparse

if TYPE_CHECKING:
    from .library import Library

MAX_CAPTION_CHARS = 300
MIN_SIDE_PX = 120  # smaller than this is an icon or a rule, not a figure
_IMAGE = re.compile(r"\.(?:png|jpe?g|gif|webp)$", re.I)
_TAG = re.compile(r"^\s*(Figure|Fig\.?)\s*([\w.\-]+)\s*[:.]?\s*", re.I)


@dataclass(frozen=True)
class Figure:
    url: str
    caption: str
    number: str  # "Figure 3", or "" when the paper does not tag it
    refs: int


@dataclass
class _Found:
    id: str
    src: str = ""
    caption: str = ""
    late: bool = False
    small: bool = False


class _Figures(HTMLParser):
    """Collect the top-level figures of a LaTeXML page: the first image of each, its caption,
    whether it comes after the reference list, and how often the text links to it."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.base = ""
        self.figures: list[_Found] = []
        self.links: dict[str, int] = {}
        self._depth = 0  # nesting of <figure> (a figure with panels holds figures)
        self._caption_depth = 0
        self._late = False
        self._panel_of: dict[str, str] = {}  # a panel's id -> its figure's

    def refs(self, figure_id: str) -> int:
        """How often the text links to a figure, "Figure 1(b)" counted for Figure 1."""
        ids = [figure_id, *(p for p, whole in self._panel_of.items() if whole == figure_id)]
        return sum(self.links.get(i, 0) for i in ids)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: (v or "") for k, v in attrs}
        classes = a.get("class", "").split()
        if tag == "base" and a.get("href") and not self.base:
            self.base = a["href"]
        elif tag == "section" and (
            "ltx_bibliography" in classes or "ltx_appendix" in classes or "ltx_index" in classes
        ):
            self._late = True
        elif tag == "figure":
            self._depth += 1
            if self._depth == 1 and ("ltx_figure" in classes or not classes):
                self.figures.append(_Found(a.get("id", ""), late=self._late))
            elif self._depth == 1:
                self.figures.append(_Found("", late=self._late, small=True))  # a table, a listing
            elif a.get("id") and self.figures[-1].id:
                self._panel_of[a["id"]] = self.figures[-1].id
        elif tag == "img" and self._depth and self.figures:
            fig = self.figures[-1]
            if not fig.src and a.get("src"):
                fig.src = a["src"]
                sides = [int(a[k]) for k in ("width", "height") if a.get(k, "").isdigit()]
                fig.small = fig.small or any(s < MIN_SIDE_PX for s in sides)
        elif tag == "figcaption" and self._depth:
            self._caption_depth += 1
        elif tag == "a" and not self._depth:
            href = a.get("href", "")
            if "#" in href:
                target = href.rsplit("#", 1)[1]
                self.links[target] = self.links.get(target, 0) + 1

    def handle_endtag(self, tag: str) -> None:
        if tag == "figure" and self._depth:
            self._depth -= 1
        elif tag == "figcaption" and self._caption_depth:
            self._caption_depth -= 1

    def handle_data(self, data: str) -> None:
        # The caption of the figure itself: a panel's own caption (depth 2) is not it.
        if self._caption_depth and self._depth == 1 and self.figures:
            self.figures[-1].caption += data


def allowed(url: str) -> bool:
    """Is this an image under arxiv.org/html/, over https? Nothing else goes on a card."""
    parts = urlparse(url)
    return (
        parts.scheme == "https"
        and parts.hostname == "arxiv.org"
        and parts.port is None
        and not parts.username
        and parts.path.startswith("/html/")
        and bool(_IMAGE.search(parts.path))
    )


def key_figure(html: str, page_url: str) -> Figure | None:
    """The figure this page's own text points at most, or None when it has no usable one.
    `page_url` is the address the page came from, after redirects."""
    parser = _Figures()
    try:
        parser.feed(html)
        parser.close()
    except Exception:  # noqa: BLE001 - a page the parser chokes on has no figure for us
        return None
    # As a browser resolves it. arXiv serves a page at /html/<id> and writes its images as
    # "<id>v1/x1.png", so the page's own address must not be read as a folder.
    base = urljoin(page_url, parser.base) if parser.base else page_url
    best: tuple[tuple[bool, int, int], Figure] | None = None
    for place, fig in enumerate(parser.figures):
        if not fig.src or fig.small:
            continue
        url = urljoin(base, fig.src)
        if not allowed(url):
            continue
        refs = parser.refs(fig.id) if fig.id else 0
        caption = " ".join(fig.caption.split())
        number = ""
        if m := _TAG.match(caption):
            number = f"Figure {m.group(2).rstrip('.:')}"
            caption = caption[m.end() :]
        key = (fig.late, -refs, place)  # the body before the appendix, then the most cited
        if best is None or key < best[0]:
            best = (key, Figure(url, caption[:MAX_CAPTION_CHARS], number, refs))
    return best[1] if best else None


# ---- the library's side -------------------------------------------------------------------------


def looked(lib: Library, item_id: str) -> bool:
    row = lib.db.execute("SELECT 1 FROM figures WHERE item_id = ?", (item_id,)).fetchone()
    return row is not None


def remember(lib: Library, item_id: str, fig: Figure | None, now: datetime | None = None) -> None:
    """Keep what a look at the page found; no figure is kept too, as an empty address."""
    f = fig or Figure("", "", "", 0)
    with lib.db:
        lib.db.execute(
            "INSERT OR REPLACE INTO figures (item_id, url, caption, number, refs, found_at) "
            "VALUES (?,?,?,?,?,?)",
            (item_id, f.url, f.caption, f.number, f.refs, (now or datetime.now(UTC)).isoformat()),
        )


def figure_for(lib: Library, item_id: str) -> Figure | None:
    row = lib.db.execute(
        "SELECT url, caption, number, refs FROM figures WHERE item_id = ?", (item_id,)
    ).fetchone()
    if row is None or not row["url"] or not allowed(str(row["url"])):
        return None
    return Figure(str(row["url"]), str(row["caption"]), str(row["number"]), int(row["refs"]))


def caption_line(fig: Figure) -> str:
    """One line for under the picture: whose it is and what it shows."""
    head = f"{fig.number} of the paper" if fig.number else "A figure of the paper"
    return f"{head}: {fig.caption}" if fig.caption else f"{head}."
