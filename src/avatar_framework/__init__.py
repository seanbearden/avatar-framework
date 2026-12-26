"""The front door of the framework: a scout to run, and guards for an agent you already have.

from avatar_framework import Scout                    # scout.py
from avatar_framework.guards import SpendCap, FenceTools   # guards.py, needs langchain
from avatar_framework.holds import HoldTools                   # holds.py, needs langchain
"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .scout import Find, Scout

__all__ = ["Find", "Scout"]


def __getattr__(name: str) -> Any:
    # Loaded on first use: a subpackage that needs none of it should not pay for the scout's
    # graph library at import.
    if name in __all__:
        from . import scout

        return getattr(scout, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
