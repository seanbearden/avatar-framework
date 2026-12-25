"""The front door of the framework: a scout to run, and guards for an agent you already have.

from avatar_framework import Scout                    # scout.py
from avatar_framework.guards import SpendCap, FenceTools   # guards.py, needs langchain
from avatar_framework.holds import HoldTools                   # holds.py, needs langchain
"""

from .scout import Find, Scout

__all__ = ["Find", "Scout"]
