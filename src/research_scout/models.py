"""Shared data types for the scout."""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator

# Half a character (a lone surrogate, legal in JSON) cannot be stored; a NUL or a direction
# override can be stored but not shown as written.
_HALF = re.compile("[\ud800-\udfff]")
_HIDDEN = re.compile("[\x00\u202a-\u202e\u2066-\u2069]")


def showable(value: Any) -> Any:
    """`value` with every string in it made storable and showable; anything else as it was."""
    if isinstance(value, str):
        return _HIDDEN.sub("", _HALF.sub("?", value))
    if isinstance(value, list):
        return [showable(v) for v in value]
    if isinstance(value, dict):
        return {showable(k): showable(v) for k, v in value.items()}
    return value


class Item(BaseModel):
    """One piece of work a source found: a paper, a repo, later a post or a talk."""

    id: str = Field(description="Stable source-qualified id, e.g. 'arxiv:2612.01234'")
    source: str
    title: str
    abstract: str
    authors: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    url: str
    published: datetime
    extra: dict[str, Any] = Field(default_factory=dict, description="Source-specific fields")

    @field_validator(
        "id", "title", "abstract", "authors", "categories", "url", "extra", mode="before"
    )
    @classmethod
    def _showable(cls, value: Any) -> Any:
        """Strangers' text enters the library here, from every source."""
        return showable(value)

    @field_validator("published")
    @classmethod
    def _dated(cls, value: datetime) -> datetime:
        """A date without a zone could not be compared with the run's: it is read as UTC."""
        return value if value.tzinfo else value.replace(tzinfo=UTC)

    def content_hash(self) -> str:
        """Changes when the substance changes (new arXiv version, edited README blurb), or when
        a source says the item is worth reading again (`extra["again"]`, sources/github.py)."""
        again = f"\n{self.extra['again']}" if self.extra.get("again") else ""
        h = hashlib.sha256(f"{self.title}\n{self.abstract}{again}".encode())
        return h.hexdigest()[:16]


class Judgement(BaseModel):
    """One component's verdict on one item. Never overwritten: a new verdict is a new row."""

    judge: str
    judge_version: str
    item_id: str
    score: float = Field(ge=0.0, le=1.0)
    problem_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    cost_usd: float = 0.0
