"""Importing this package registers the built-in sources."""

from . import arxiv, federalregister, feeds, github, hackernews, huggingface  # noqa: F401
from .base import SOURCES, Source, register

__all__ = ["SOURCES", "Source", "register"]
