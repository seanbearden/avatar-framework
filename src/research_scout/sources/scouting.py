"""Scouting source: what the scouting rounds of an expedition found, a few each night.

Separate Claude agents searched the web on his interests (docs/expedition.md, "The scouting
rounds") and came back with finds that nothing here had read. Those worth a second look are
listed by hand in config/scouting_finds.yaml. This source passes them on like anything else that
is new, so they are read by triage and by the vetter before one can reach a card.

    a paper on arXiv       its own title and abstract, from arXiv
    a GitHub repository    its own description, and the start of its README, from GitHub
    any other page         the round's note about it; the vetter opens the page itself

The note is what another model says a page says. The item says so in plain words, and the
vetter's quotes are not looked for in it (judges/vet.py), so a page that does not open can be
held but never surfaced on the strength of the note.

At most `per_run` are taken a run, from the top of the file. A find goes in under the id its own
source would use, or under the id of an item the library already has at that address, so nothing
is on two cards. What was taken once (`brought`, set by pipeline.py) is never taken again.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from datetime import UTC, date, datetime, time
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict, Field

from ..details import NO_DATE, REPO_URL, readme_start
from ..errtext import error_text
from ..interests import InterestModel
from ..models import Item
from ..settings import load_yaml, validated
from .arxiv import API_URL as ARXIV_API
from .arxiv import parse_feed
from .base import BAD_ENTRY, register
from .github import auth_headers, parse_repos

NAME = "scouting"
_ARXIV = re.compile(r"https://arxiv\.org/abs/(\d{4}\.\d{4,5})(?:v\d+)?")
_REPO = re.compile(r"https://github\.com/([\w.-]+/[\w.-]+)")


class Find(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(pattern=r"^https://")
    title: str = Field(min_length=3)
    about: str = Field(default="", description="The round's note; for a page that is neither")
    published: date | None = None
    official: bool = False
    until: date | None = Field(default=None, description="Not taken after this day")

    @property
    def id(self) -> str:
        if m := _ARXIV.fullmatch(self.url):
            return f"arxiv:{m[1]}"
        if m := _REPO.fullmatch(self.url):
            return f"github:{m[1]}"
        return f"{NAME}:{hashlib.sha256(self.url.encode()).hexdigest()[:16]}"


class Finds(BaseModel):
    model_config = ConfigDict(extra="forbid")

    found_on: date
    finds: list[Find] = Field(default_factory=list)


def load_finds(path: Path) -> Finds:
    return validated(Finds, load_yaml(path), path)


def _page(find: Find, found_on: date) -> Item:
    dated = "" if find.published else f" {NO_DATE}"
    return Item(
        id=find.id,
        source=NAME,
        title=find.title,
        abstract=f"Another AI agent's note about this page, written on {found_on}; these are not "
        f"the page's own words.{dated} The note: {find.about}",
        url=find.url,
        published=datetime.combine(find.published or found_on, time(), UTC),
        extra={"open_page": True, "official": find.official},
    )


@register
class ScoutingSource:
    name = NAME
    version = "1"

    def __init__(
        self,
        client: httpx.Client | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._client = client
        self._now = now
        # Set by pipeline.py: the ids this source has brought, and the library's ids by address.
        self.brought: frozenset[str] = frozenset()
        self.at_url: dict[str, str] = {}
        self.warnings: dict[str, str] = {}  # one part failed; the rest is still returned
        self.notes: dict[str, str] = {}

    def fetch(self, since: datetime, interests: InterestModel) -> list[Item]:
        self.warnings, self.notes = {}, {}
        if interests.scouting is None:
            return []
        listed = load_finds(interests.scouting.file)
        today = self._now().astimezone(UTC).date()
        waiting = [
            f
            for f in listed.finds
            if self.at_url.get(f.url, f.id) not in self.brought
            and (f.until is None or today <= f.until)
        ][: interests.scouting.per_run]
        if not waiting:
            return []
        own = self._client is None
        http = self._client or httpx.Client(
            timeout=30.0, headers={"User-Agent": "research-scout/0.1"}, follow_redirects=True
        )
        try:
            found = self._papers(http, [f for f in waiting if f.id.startswith("arxiv:")])
            for find in waiting:
                if find.id.startswith("github:"):
                    if repo := self._repo(http, find):
                        found[find.id] = repo
                elif not find.id.startswith("arxiv:"):
                    found[find.id] = _page(find, listed.found_on)
        finally:
            if own:
                http.close()
        if self.warnings and not found:
            raise RuntimeError(f"none of tonight's finds could be read: {self.warnings}")
        items = []
        for find in waiting:
            if item := found.get(find.id):
                item.id = self.at_url.get(find.url, item.id)
                items.append(item)
        return items

    def _papers(self, http: httpx.Client, finds: list[Find]) -> dict[str, Item]:
        if not finds:
            return {}
        ids = [f.id.removeprefix("arxiv:") for f in finds]
        try:
            resp = http.get(ARXIV_API, params={"id_list": ",".join(ids), "max_results": len(ids)})
            resp.raise_for_status()
            papers = parse_feed(resp.text)
        except (httpx.HTTPError, ValueError, SyntaxError) as exc:  # asked again next run
            self.warnings["papers"] = error_text(exc, 200)
            return {}
        return {p.id: p.model_copy(update={"source": NAME}) for p in papers}

    def _repo(self, http: httpx.Client, find: Find) -> Item | None:
        if "repositories" in self.warnings:  # GitHub is refusing: the rest can wait a day
            return None
        name = find.id.removeprefix("github:")
        try:
            resp = http.get(REPO_URL.format(full_name=name), headers=auth_headers())
            if resp.status_code == 404:
                self.notes[name] = "GitHub has no such repository; take its line out of the file"
                return None
            resp.raise_for_status()
            repo = resp.json()
            # The avatar's token also opens its private repositories. Those are not finds.
            read = [] if repo.get("private") else parse_repos({"items": [repo]}, NAME)
        except (httpx.HTTPError, *BAD_ENTRY) as exc:
            self.warnings["repositories"] = error_text(exc, 200)
            return None
        if not read:
            return None
        item = read[0].model_copy(update={"source": NAME, "id": find.id})
        if start := readme_start(name, http):
            item.extra["readme"] = start
        return item
