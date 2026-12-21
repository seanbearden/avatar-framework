"""Importing this package registers the built-in judges."""

from . import keyword  # noqa: F401
from .base import JUDGES, Judge, effective_version, register

__all__ = ["JUDGES", "Judge", "effective_version", "register"]
