"""Which version of the avatar this is (docs/deploy.md, "Version numbers").

The deploy works the number out from the history of `main` and bakes it into the image. It is
empty anywhere else: in a test, or in a copy run by hand.
"""

from __future__ import annotations

import os
import re


def number() -> str:
    """Like "0.34.0", or "" when this is not a deployed image."""
    got = os.environ.get("AVATAR_RELEASE", "")
    return got if re.fullmatch(r"\d+\.\d+\.\d+", got) else ""


def line() -> str:
    """For /status and reports of what went wrong; "" when the version is not known."""
    return f"Avatar version {number()}." if number() else ""
