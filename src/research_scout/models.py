"""Shared data types for the scout."""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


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
