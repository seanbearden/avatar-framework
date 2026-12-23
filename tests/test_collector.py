"""The checks run once for a batch of work (docs/collector.md)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
READY_COLLECTOR = (
    "github.event_name != 'pull_request' "
    "|| (github.head_ref == 'collector' && !github.event.pull_request.draft)"
)


def _wf(name: str) -> dict[Any, Any]:
    out: dict[Any, Any] = yaml.safe_load((ROOT / ".github/workflows" / name).read_text())
    return out


@pytest.mark.parametrize(
    ("name", "jobs"),
    [
        ("ci.yml", ["python"]),
        ("hardware.yml", ["devices"]),
        ("public-layer.yml", ["check"]),
    ],
)
def test_checks_run_only_on_the_ready_collector_pull_request(name: str, jobs: list[str]) -> None:
    wf = _wf(name)
    pr = wf[True]["pull_request"]  # YAML reads the key `on` as True
    assert pr["branches"] == ["main"]
    assert "ready_for_review" in pr["types"]  # undrafting is what starts them
    assert "converted_to_draft" in pr["types"]  # drafting again stops those that are running
    for job in jobs:
        assert READY_COLLECTOR in " ".join(wf["jobs"][job]["if"].split())


def test_ci_does_not_repeat_on_main_and_still_checks_skills() -> None:
    wf = _wf("ci.yml")
    assert "push" not in wf[True] and "workflow_dispatch" in wf[True]
    # Skill pull requests are drafts that merge themselves after CI (skill-automerge.yml).
    assert "startsWith(github.head_ref, 'avatar-skill/')" in wf["jobs"]["python"]["if"]


def test_avatar_dev_opens_into_the_collector_only_in_this_repository() -> None:
    gate = next(s for s in _wf("avatar-dev.yml")["jobs"]["gate"]["steps"] if s.get("id") == "gate")
    run = gate["run"]
    assert '"${target,,}" = "${GITHUB_REPOSITORY,,}"' in run and "branches/collector" in run
    assert 'commits/$base" --jq .sha' in run
