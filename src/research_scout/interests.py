"""the owner's interest model: a YAML file he writes and edits in plain words.

The avatar may propose changes (as a pull request); only the owner merges them. Keywords drive the
free keyword judge and the GitHub queries; the statements are what an LLM judge will read later.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .settings import validated


class Problem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    statement: str = Field(description="The problem in the owner's own words")
    keywords: list[str] = Field(default_factory=list)
    weight: float = Field(default=1.0, gt=0.0)

    @field_validator("keywords")
    @classmethod
    def _clean(cls, v: list[str]) -> list[str]:
        return [k.lower().strip() for k in v if k.strip()]


class Parked(BaseModel):
    """An interest the owner stated that no current source can serve. Recorded, never judged."""

    model_config = ConfigDict(extra="forbid")

    id: str
    statement: str


class Feed(BaseModel):
    """An RSS or Atom feed to read. `official` marks a government or regulator feed.

    `every_entry` gives its new entries triage places of their own (pipeline.py), for a feed
    that is about one thing he asked to follow. `open_pages` lets the vetter read the page an
    entry links to, for a feed whose entries are a line or two."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[a-z0-9-]+$")
    url: str = Field(pattern=r"^https://")
    official: bool = False
    every_entry: bool = False
    open_pages: bool = False


class RegisterQuery(BaseModel):
    """A Federal Register search: an agency (its slug on federalregister.gov) and a term."""

    model_config = ConfigDict(extra="forbid")

    agency: str = Field(pattern=r"^[a-z0-9-]+$")
    term: str = Field(min_length=2)


class GithubPopular(BaseModel):
    """Popular repositories read whatever words they use, the way arXiv is read by category.

    Two groups, both only while they are being worked on: any repository up to `days` old with
    `min_stars` stars, on any subject, and any repository of any age that carries one of
    `topics` (GitHub's own labels) and has that topic's number of stars.
    """

    model_config = ConfigDict(extra="forbid")

    days: int = Field(default=120, ge=1, le=730)
    min_stars: int = Field(default=1000, ge=10)
    topics: dict[str, int] = Field(default_factory=dict, description="GitHub topic: stars needed")
    # At most this many repositories the library has not seen are taken each run. The young ones
    # and the topics take turns, each giving the ones gaining stars fastest for their age first.
    # The rest wait for a later run.
    per_run: int = Field(default=30, ge=1, le=200)
    # A repository the library has is read again once it has this many times the stars it had
    # when it was last read, and at least `min_stars` more. 0 turns it off.
    again_factor: float = Field(default=0, ge=0)

    @field_validator("again_factor")
    @classmethod
    def _factor(cls, v: float) -> float:
        if 0 < v < 1.5:
            raise ValueError("again_factor is 0 (off) or at least 1.5")
        return v

    @field_validator("topics")
    @classmethod
    def _topics(cls, v: dict[str, int]) -> dict[str, int]:
        for topic, stars in v.items():
            if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", topic) or stars < 10:
                raise ValueError(f"{topic}: a GitHub topic and at least 10 stars")
        return v


class GithubSmall(BaseModel):
    """Narrow searches for repositories that few people have seen, with no bar on stars.

    For a subject where the good work is days or weeks old and has no stars yet. What replaces
    the stars is a README to read: one without is left out.
    """

    model_config = ConfigDict(extra="forbid")

    queries: list[str] = Field(default_factory=list, description="GitHub search terms, narrow")
    days: int = Field(default=120, ge=1, le=730, description="Oldest repository")
    per_run: int = Field(default=10, ge=1, le=50, description="Most new ones taken in a run")


class HuggingFace(BaseModel):
    """What is read on Hugging Face (sources/huggingface.py): the papers its members put forward
    each day, the models, datasets and Spaces that are taking off, and its blog."""

    model_config = ConfigDict(extra="forbid")

    min_upvotes: int = Field(default=25, ge=1, description="Votes a daily paper needs")
    days: int = Field(default=120, ge=1, le=730, description="Oldest model, dataset or Space")
    min_likes: int = Field(default=100, ge=1, description="Likes one on a trending list needs")
    model_tags: dict[str, int] = Field(default_factory=dict, description="Tag: likes needed")
    # At most this many models, datasets and Spaces the library has not seen are taken each run.
    per_run: int = Field(default=10, ge=1, le=100)


class Scouting(BaseModel):
    """The finds of the scouting rounds (sources/scouting.py), taken a few at a time."""

    model_config = ConfigDict(extra="forbid")

    file: Path = Field(description="The list; a bare name is a file beside the interest file")
    per_run: int = Field(default=20, ge=1, le=100)


class InterestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    owner: str = "the owner"
    placeholder: bool = Field(
        default=False, description="True while the problems are guesses, not the owner's own words"
    )
    arxiv_categories: list[str] = Field(default_factory=list)
    github_queries: list[str] = Field(default_factory=list)
    # A repository created since the last run needs this many stars to be read at all.
    github_min_stars: int = Field(default=0, ge=0)
    # Also look this many days back for repositories that were pushed since the last run and
    # have at least `github_rising_min_stars` stars (sources/github.py). 0 turns it off.
    github_rising_days: int = Field(default=0, ge=0, le=730)
    github_rising_min_stars: int = Field(default=50, ge=1)
    github_popular: GithubPopular | None = None  # off unless the file asks
    github_small: GithubSmall | None = None  # the same
    # Problems whose finds are also kept for the owner's Claude projects (shared_finds.py).
    share: list[str] = Field(default_factory=list)
    huggingface: HuggingFace | None = None  # off unless the file asks
    scouting: Scouting | None = None  # off unless the file asks
    # Projects whose new versions are read, as "owner/name" (sources/releases.py).
    github_releases: list[str] = Field(default_factory=list)
    hackernews_queries: list[str] = Field(default_factory=list)
    hackernews_show_hn: bool = Field(default=False, description="Also read every Show HN post")
    hackernews_min_points: int = Field(default=20, ge=0)
    feeds: list[Feed] = Field(default_factory=list)
    federal_register: list[RegisterQuery] = Field(default_factory=list)
    problems: list[Problem]
    not_yet_sourced: list[Parked] = Field(default_factory=list)

    @field_validator("github_releases")
    @classmethod
    def _repos(cls, v: list[str]) -> list[str]:
        for name in v:
            if not re.fullmatch(r"[\w.-]+/[\w.-]+", name):
                raise ValueError(f"{name}: a GitHub repository is written owner/name")
        return v

    @field_validator("problems")
    @classmethod
    def _unique_ids(cls, v: list[Problem]) -> list[Problem]:
        ids = [p.id for p in v]
        if len(ids) != len(set(ids)):
            raise ValueError("problem ids must be unique")
        return v

    @model_validator(mode="after")
    def _shared_are_problems(self) -> InterestModel:
        if unknown := set(self.share) - {p.id for p in self.problems}:
            raise ValueError(f"share names no problem: {', '.join(sorted(unknown))}")
        return self

    def fingerprint(self) -> str:
        """Changes whenever the model changes, so judgements made under an older interest model
        are recognisably stale."""
        # Only what a judge scores against counts. Parked interests are not judged, and where
        # the scout looks (categories, search terms) changes which items arrive, not what an
        # item is worth, so neither may make every existing score stale.
        scored = self.model_dump_json(include={"owner", "placeholder", "problems"})
        return hashlib.sha256(scored.encode()).hexdigest()[:10]


def load_interests(path: Path) -> InterestModel:
    with path.open(encoding="utf-8") as fh:
        model = validated(InterestModel, yaml.safe_load(fh), path)
    if model.scouting is not None:
        model.scouting.file = path.parent / model.scouting.file
    return model
