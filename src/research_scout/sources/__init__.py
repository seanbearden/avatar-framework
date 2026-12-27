"""Importing this package registers the built-in sources."""

from . import (  # noqa: F401
    arxiv,
    federalregister,
    feeds,
    github,
    hackernews,
    huggingface,
    releases,
    scouting,
)
from .base import SOURCES, Source, register

__all__ = ["SOURCES", "Source", "register"]
