"""What the avatar needs from a bucket, and the two reads every service makes of one.

The real bucket is `vision.GcsBlobs`; tests pass one kept in memory. A module that needs less
or more than `Blobs` says so with a protocol of its own (interview.py, outside.py, replicas.py).
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Any, Protocol


class Blobs(Protocol):
    def put(self, name: str, data: bytes, *, if_absent: bool = False) -> bool: ...
    def get(self, name: str) -> bytes | None: ...
    def delete(self, name: str) -> None: ...
    def list(self, prefix: str) -> list[str]: ...


def read_json(blobs: Blobs, name: str) -> Any:
    """The object's JSON, or None when there is no such object or it is not JSON."""
    raw = blobs.get(name)
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except ValueError:
        return None


def stop_switch(flags: Blobs) -> Callable[[], bool]:
    """Whether the avatar's STOP switch is set in the control bucket, read each time it is asked."""

    def stopped() -> bool:
        try:
            return flags.get("STOP") is not None
        except Exception:  # noqa: BLE001 - cannot read the switch: assume it is set
            return True

    return stopped


def stopped_by_owner(open_bucket: Callable[[str], Blobs]) -> bool:
    """Whether a job that has just started must do nothing: STOP is set in the control bucket
    named by AVATAR_CONTROL_BUCKET. Where no control bucket is named there is no switch."""
    bucket = os.environ.get("AVATAR_CONTROL_BUCKET", "")
    return bool(bucket) and stop_switch(open_bucket(bucket))()
