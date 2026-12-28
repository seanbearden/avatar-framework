"""Hugging Face source: what its community picked out, made or wrote, read from its public Hub API.

    papers   Daily Papers of the last few days with at least `min_upvotes`: papers members put
             forward by hand, often in fields the arXiv categories leave out
    repos    the trending lists of models, datasets and Spaces (small running apps), and any
             model carrying one of `model_tags`: at most `days` old, with enough likes
    posts    the blog, where Hugging Face and the labs on it explain what they built

A paper is stored under its arXiv id, so one that the arXiv source also brings is one item with
two sightings (library.py), never two cards. Being picked here gives it a triage place of its
own (`Library.picked_ids`), which matters more than finding it: arXiv brings hundreds a day and
most are never read.

Repositories come the way popular GitHub ones do (github.py): what the library already has is
left out (`known`), the lists take turns, and at most `per_run` are taken. Most trending models
are the same model packed again in another file format, so a packed copy that carries its base
model's name is skipped; the original is what there is to read about. The start of each card
comes along in `extra["readme"]` for the first reader.

No key. Without one the Hub allows an address 500 API calls in five minutes, and a run makes
about a dozen. Cloud Run shares its addresses with strangers, so the count can be used up before
the first call. The refusal says when the count starts again: once a run, the source waits for
that and asks again. Upvotes and likes are a weak popularity signal, not evidence of merit: they
decide what is read, never a score.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from itertools import zip_longest
from typing import Any

import httpx

from ..details import README_START_CHARS, hf_card, hf_post, plain_start
from ..errtext import error_text
from ..interests import HuggingFace, InterestModel
from ..models import Item
from .base import BAD_ENTRY, register, skipped_note

HUB = "https://huggingface.co"
KINDS = ("models", "datasets", "spaces")
PAGE = 100
PAUSE_S = 0.5
MAX_WAIT_S = 300.0  # the Hub counts calls in windows of five minutes
_RESET = re.compile(r"\bt=(\d{1,4})\b")  # RateLimit: "api";r=0;t=71
# A paper collects its upvotes over a few days, so the days before are read again.
PAPER_DAYS = 4
MAX_PAPER_DAYS = 14  # after an outage: no further back than this
POST_DAYS = 7


def _when(raw: str) -> datetime:
    return datetime.fromisoformat(raw.replace("Z", "+00:00"))


def _paper(entry: Any, min_upvotes: int) -> Item | None:
    paper = entry["paper"]
    if int(paper.get("upvotes") or 0) < min_upvotes:
        return None
    return Item(
        id=f"arxiv:{paper['id']}",
        source=HuggingFaceSource.name,
        title=" ".join(paper["title"].split()),
        abstract=" ".join((paper.get("summary") or "").split()),
        authors=[a["name"] for a in paper.get("authors") or [] if a.get("name")],
        categories=["daily-papers"],
        url=f"https://arxiv.org/abs/{paper['id']}",
        published=_when(paper["publishedAt"]),
        extra={
            "found_by": "papers",
            "upvotes": int(paper.get("upvotes") or 0),
            "discussion": f"{HUB}/papers/{paper['id']}",
            "code": paper.get("githubRepo"),
        },
    )


def _repackaged(repo: Any) -> bool:
    """A model packed again in another format under its base model's name."""
    name = repo["id"].rsplit("/", 1)[-1].lower()
    bases = [t for t in repo.get("tags") or [] if t.startswith("base_model:quantized:")]
    return any(base.rsplit("/", 1)[-1].lower() in name for base in bases)


def _repo(kind: str, repo: Any, min_likes: int, born: datetime) -> Item | None:
    created, tags = _when(repo["createdAt"]), list(repo.get("tags") or [])
    if created < born or int(repo.get("likes") or 0) < min_likes:
        return None
    if _repackaged(repo) or "not-for-all-audiences" in tags:
        return None
    card = repo.get("cardData") or {}
    task = repo.get("pipeline_tag")
    about = str(card.get("short_description") or repo.get("description") or "")
    noun = "Space" if kind == "spaces" else kind[:-1]
    what = f"A Hugging Face {noun}" + (f" for {task}" if task else "")
    path = repo["id"] if kind == "models" else f"{kind}/{repo['id']}"
    return Item(
        id=f"hf:{kind}/{repo['id']}",
        source=HuggingFaceSource.name,
        title=repo["id"],
        abstract=" ".join(f"{what}. {about}".split())[:1000],
        authors=[repo["author"]] if repo.get("author") else [],
        categories=[t for t in tags if ":" not in t][:20],
        url=f"{HUB}/{path}",
        published=created,
        extra={"found_by": kind, "likes": int(repo.get("likes") or 0)},
    )


def _post(entry: Any) -> Item | None:
    path = entry["url"]
    if not path.startswith("/blog/"):
        return None
    return Item(
        id=f"hf:posts/{path.removeprefix('/blog/')}",
        source=HuggingFaceSource.name,
        title=entry["title"],
        abstract="",
        authors=[a["fullname"] for a in entry.get("authorsData") or [] if a.get("fullname")],
        categories=["blog"],
        url=f"{HUB}{path}",
        published=_when(entry["publishedAt"]),
        extra={"found_by": "posts", "upvotes": int(entry.get("upvotes") or 0)},
    )


@register
class HuggingFaceSource:
    name = "huggingface"
    version = "1"

    def __init__(
        self,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._client = client
        self._sleep = sleep
        self._now = now
        # What the library already has from here, by id (set by pipeline.py).
        self.known: dict[str, tuple[int | None, str]] = {}
        # One part failing is reported here and the others are still returned.
        self.warnings: dict[str, str] = {}
        self.notes: dict[str, str] = {}  # read, but imperfectly; not a failure
        self._skipped: list[int] = []
        self._waited = False  # a run waits for the Hub's next window once

    def fetch(self, since: datetime, interests: InterestModel) -> list[Item]:
        self.warnings, self.notes, self._skipped, self._waited = {}, {}, [], False
        want = interests.huggingface
        if want is None:
            return []
        since = since.astimezone(UTC)
        own = self._client is None
        http = self._client or httpx.Client(
            timeout=30.0, headers={"User-Agent": "research-scout/0.1"}, follow_redirects=True
        )
        parts: dict[str, Callable[[], list[Item]]] = {
            "papers": lambda: self._papers(http, since, want),
            "repos": lambda: self._repos(http, want),
            "posts": lambda: self._posts(http, since),
        }
        found: dict[str, Item] = {}
        try:
            for part, read in parts.items():
                try:
                    items = read()
                except (httpx.HTTPError, ValueError) as exc:
                    self.warnings[part] = error_text(exc, 200)
                    continue
                for item in items:
                    found.setdefault(item.id, item)
        finally:
            if own:
                http.close()
        if self._skipped:
            self.notes["entries"] = skipped_note(self._skipped)
        if len(self.warnings) == len(parts):
            raise RuntimeError(f"nothing on Hugging Face could be read: {self.warnings}")
        return list(found.values())

    def _get(self, http: httpx.Client, path: str, **params: str | int) -> Any:
        self._sleep(PAUSE_S)
        resp = http.get(f"{HUB}/api/{path}", params=params)
        reset = _RESET.search(resp.headers.get("ratelimit", ""))
        if resp.status_code == 429 and reset and not self._waited:
            self._waited = True
            self._sleep(min(int(reset[1]) + 1.0, MAX_WAIT_S))
            resp = http.get(f"{HUB}/api/{path}", params=params)
        resp.raise_for_status()
        return resp.json()

    def _entries(self, rows: Any, read: Callable[[Any], Item | None]) -> list[Item]:
        if not isinstance(rows, list):
            raise ValueError("Hugging Face did not answer with a list")
        items: list[Item] = []
        lost = 0
        for row in rows:
            try:
                item = read(row)
            except BAD_ENTRY:  # that entry only
                lost += 1
                continue
            if item is not None:
                items.append(item)
        if lost:
            self._skipped.append(lost)
        return items

    def _papers(self, http: httpx.Client, since: datetime, want: HuggingFace) -> list[Item]:
        today = self._now().astimezone(UTC).date()
        back = min(max((today - since.date()).days, PAPER_DAYS), MAX_PAPER_DAYS)
        items: list[Item] = []
        # Today's page is left for tomorrow: early in the day the Hub refuses its date.
        for days in range(1, back + 1):
            day = (today - timedelta(days=days)).isoformat()
            rows = self._get(http, "daily_papers", date=day, limit=PAGE)
            items += self._entries(rows, lambda e: _paper(e, want.min_upvotes))
        return items

    def _repos(self, http: httpx.Client, want: HuggingFace) -> list[Item]:
        born = self._now() - timedelta(days=want.days)
        searches: list[tuple[str, dict[str, str], int]] = [
            (kind, {}, want.min_likes) for kind in KINDS
        ]
        searches += [("models", {"filter": t}, n) for t, n in want.model_tags.items()]
        lists: list[list[Item]] = []
        for kind, extra, likes in searches:
            rows = self._get(http, kind, sort="trendingScore", limit=PAGE, full="true", **extra)
            read = self._entries(rows, lambda r, k=kind, n=likes: _repo(k, r, n, born))  # type: ignore[misc]
            lists.append([i for i in read if i.id not in self.known])
        turns = (i for turn in zip_longest(*lists) for i in turn if i is not None)
        chosen = list({i.id: i for i in turns}.values())[: want.per_run]
        for item in chosen:
            if start := plain_start(hf_card(item, http)):
                item.extra["readme"] = start
        return chosen

    def _posts(self, http: httpx.Client, since: datetime) -> list[Item]:
        since = min(since, self._now() - timedelta(days=POST_DAYS))
        answer = self._get(http, "blog")
        rows = answer.get("allBlogs") if isinstance(answer, dict) else None
        items = [
            i for i in self._entries(rows, _post) if i.published >= since and i.id not in self.known
        ]
        for item in items:
            item.abstract = str(hf_post(item, http))[:README_START_CHARS]
        # Without its text a post is a title. It is new again tomorrow, so it can wait.
        unread = [i for i in items if not i.abstract]
        if unread:
            self.notes["posts"] = f"{len(unread)} post(s) could not be opened; asked again next run"
        return [i for i in items if i.abstract]
