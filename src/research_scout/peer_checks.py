"""Interpret the same vetter verdicts for peer links and independent controls."""

from typing import Any

from .details import UNREAD

# Chosen on 63 labelled pages (2026-12-24) after seeing their scores: every good page had 0.45
# or more, every bad one 0.30 or less. Not yet tested on fresh pages (docs/peers.md).
CREDIBLE_FROM = 0.4


def off_subject(payload: dict[str, Any]) -> bool:
    """A dropped page the vetter read and found credible: nothing is held against it except
    that it is not what the owner looks for."""
    work = payload.get("work_credibility")
    return (
        isinstance(work, int | float)
        and work >= CREDIBLE_FROM
        and str(payload.get("evidence") or "") not in UNREAD
    )


def vet_check_state(payload: dict[str, Any]) -> str:
    """The vetter's judgement in tally terms, without any human rating."""
    state = {"surface": "held", "drop": "failed", "hold": "unclear"}.get(
        str(payload.get("verdict"))
    )
    if state == "failed" and off_subject(payload):
        return "off"
    if state == "failed" and "evidence" in payload and str(payload["evidence"] or "") in UNREAD:
        return "unread"
    return state or "pending"
