"""the owner's interest model: a YAML file he writes and edits in plain words.

The avatar may propose changes (as a pull request); only the owner merges them. Keywords drive the
free keyword judge and the GitHub queries; the statements are what an LLM judge will read later.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator


class Problem(BaseModel):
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

    id: str
    statement: str


class Feed(BaseModel):
    """An RSS or Atom feed to read. `official` marks a government or regulator feed."""

    name: str = Field(pattern=r"^[a-z0-9-]+$")
    url: str = Field(pattern=r"^https://")
    official: bool = False


class RegisterQuery(BaseModel):
    """A Federal Register search: an agency (its slug on federalregister.gov) and a term."""

    agency: str = Field(pattern=r"^[a-z0-9-]+$")
    term: str = Field(min_length=2)


class InterestModel(BaseModel):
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
    hackernews_queries: list[str] = Field(default_factory=list)
    hackernews_show_hn: bool = Field(default=False, description="Also read every Show HN post")
    hackernews_min_points: int = Field(default=20, ge=0)
    feeds: list[Feed] = Field(default_factory=list)
    federal_register: list[RegisterQuery] = Field(default_factory=list)
    problems: list[Problem]
    not_yet_sourced: list[Parked] = Field(default_factory=list)

    @field_validator("problems")
    @classmethod
    def _unique_ids(cls, v: list[Problem]) -> list[Problem]:
        ids = [p.id for p in v]
        if len(ids) != len(set(ids)):
            raise ValueError("problem ids must be unique")
        return v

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
        return InterestModel.model_validate(yaml.safe_load(fh))
