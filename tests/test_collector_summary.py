"""Collector summary: group merged pull requests by area, flag risky changes, replace one section."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from research_scout import collector_summary as cs

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = json.loads((ROOT / "tests/fixtures/collector_prs.json").read_text(encoding="utf-8"))
SINCE = datetime(2026, 12, 20, 0, 0, tzinfo=UTC)


def test_grouping_by_area_uses_changed_files() -> None:
    groups = cs.group(FIXTURE)
    assert list(groups) == list(cs.AREAS)
    assert [p["number"] for p in groups["scout"]] == [101]
    assert [p["number"] for p in groups["chat"]] == [102, 107]
    assert [p["number"] for p in groups["phone"]] == [103]
    assert [p["number"] for p in groups["lanes"]] == [104, 108]
    assert [p["number"] for p in groups["Terraform"]] == [105, 106, 107]


def test_a_pull_request_spanning_two_areas_is_in_both() -> None:
    assert cs.areas_for(FIXTURE[6]) == ["chat", "Terraform"]


def test_terraform_iam_and_cloud_run_changes_are_flagged() -> None:
    flags = cs.flags_for(FIXTURE)
    assert [(f.kind, f.number, f.path) for f in flags] == [
        (cs.FLAG_TERRAFORM, 105, "infra/example.tf"),
        (cs.FLAG_TERRAFORM, 106, "infra/storage.tf"),
        (cs.FLAG_TERRAFORM, 107, "infra/chat.tf"),
        (cs.FLAG_IAM, 105, "infra/example.tf"),
        (cs.FLAG_CLOUD_RUN, 105, "infra/example.tf"),
        (cs.FLAG_CLOUD_RUN, 107, "infra/chat.tf"),
    ]


def test_plain_terraform_without_iam_or_service_is_only_a_terraform_flag() -> None:
    pr = {"number": 106, "files": FIXTURE[5]["files"]}
    assert cs.flags_for([pr]) == [cs.Flag(cs.FLAG_TERRAFORM, 106, "infra/storage.tf")]


def test_render_has_titles_descriptions_and_areas() -> None:
    text = cs.render(FIXTURE, SINCE)
    assert "## Collector summary" in text
    assert "Last sync to `main`: 2026-12-20." in text
    assert "### scout\n\n- **#101 — Improve the scout loop**" in text
    assert "Adds a retry to the daily scout and explains it." in text
    assert "More detail about the change." in text
    assert "<!-- template comment -->" not in text
    assert "### chat" in text and "### phone" in text and "### lanes" in text
    assert "### Terraform" in text
    assert "- **Terraform files**: #105 (`infra/example.tf`)" in text
    assert "- **IAM bindings**: #105 (`infra/example.tf`)" in text
    assert "- **Cloud Run service definitions**: #105 (`infra/example.tf`)" in text
    assert cs.MARKER_START not in text and cs.MARKER_END not in text


def test_render_of_an_empty_batch_says_so() -> None:
    text = cs.render([], SINCE)
    assert "No pull requests have been merged into `collector`" in text
    assert "- None: no Terraform files, IAM bindings or Cloud Run service definitions." in text


def test_the_marked_section_is_replaced_not_duplicated() -> None:
    original = "# Batch\n\nNotes the owner wrote.\n"
    once = cs.build_body(original, FIXTURE, SINCE)
    assert once.startswith(original.rstrip())
    assert once.count(cs.MARKER_START) == 1 and once.count(cs.MARKER_END) == 1
    assert cs.build_body(once, FIXTURE, SINCE) == once

    smaller = [p for p in FIXTURE if p["number"] == 102]
    twice = cs.build_body(once, smaller, SINCE)
    assert twice.count(cs.MARKER_START) == 1
    assert "#102 — Chat answers faster" in twice
    assert "#101 — Improve the scout loop" not in twice
    assert "Notes the owner wrote." in twice


def test_stray_markers_are_repaired_by_the_next_run() -> None:
    once = cs.with_section("before\n" + cs.MARKER_START + "\nstray\n", "hello")
    assert once.count(cs.MARKER_START) == 1 and once.count(cs.MARKER_END) == 1
    assert "before" in once and "stray" in once
    assert cs.with_section(once, "hello") == once


class FakeGitHub:
    def __init__(self, routes: dict[tuple[str, str], Any]) -> None:
        self.routes = routes
        self.calls: list[tuple[str, str, Any]] = []
        self.patches: list[tuple[str, dict[str, Any]]] = []

    def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        self.calls.append(("GET", path, params))
        key = (path, json.dumps(params or {}, sort_keys=True))
        if key in self.routes:
            return self.routes[key]
        if path in self.routes:
            return self.routes[path]
        return [] if path.endswith(("/files", "/pulls")) else {}

    def patch(self, path: str, body: dict[str, Any]) -> int:
        self.calls.append(("PATCH", path, body))
        self.patches.append((path, body))
        return 200


def _collector_pr(body: str = "Notes.", draft: bool = True, **over: Any) -> dict[str, Any]:
    pr: dict[str, Any] = {
        "number": 200,
        "draft": draft,
        "base": {"ref": "main"},
        "head": {"ref": "collector"},
        "body": body,
    }
    pr.update(over)
    return pr


def test_update_writes_only_the_body_of_the_draft_collector_pull_request() -> None:
    gh = FakeGitHub({"/repos/o/r/pulls/200": _collector_pr()})
    result = cs.update_body(gh.get, gh.patch, "o/r", 200, since=SINCE, prs=FIXTURE)
    assert result.updated
    assert len(gh.patches) == 1
    path, payload = gh.patches[0]
    assert path == "/repos/o/r/pulls/200"
    assert set(payload) == {"body"}
    assert "Notes." in payload["body"]
    assert "Improve the scout loop" in payload["body"]


def test_update_is_idempotent() -> None:
    gh = FakeGitHub({"/repos/o/r/pulls/200": _collector_pr()})
    first = cs.update_body(gh.get, gh.patch, "o/r", 200, since=SINCE, prs=FIXTURE)
    body = gh.patches[0][1]["body"]
    gh.routes["/repos/o/r/pulls/200"] = _collector_pr(body)
    second = cs.update_body(gh.get, gh.patch, "o/r", 200, since=SINCE, prs=FIXTURE)
    assert first.updated and not second.updated
    assert len(gh.patches) == 1


def test_update_leaves_a_ready_pull_request_alone() -> None:
    gh = FakeGitHub({"/repos/o/r/pulls/200": _collector_pr(draft=False)})
    result = cs.update_body(gh.get, gh.patch, "o/r", 200, since=SINCE, prs=FIXTURE)
    assert not result.updated and "not a draft" in result.reason
    assert gh.patches == []


def test_update_leaves_a_foreign_pull_request_alone() -> None:
    gh = FakeGitHub(
        {"/repos/o/r/pulls/200": _collector_pr(base={"ref": "collector"}, head={"ref": "x"})}
    )
    result = cs.update_body(gh.get, gh.patch, "o/r", 200, since=SINCE, prs=FIXTURE)
    assert not result.updated and "not the collector pull request" in result.reason
    assert gh.patches == []


def test_collect_since_uses_the_last_sync_to_main_and_attaches_files() -> None:
    old = {
        "number": 90,
        "merged_at": "2026-12-19T00:00:00Z",
        "base": {"ref": "collector"},
    }
    sync = {
        "number": 91,
        "merged_at": "2026-12-20T12:00:00Z",
        "base": {"ref": "main"},
        "head": {"ref": "collector"},
    }

    def get(path: str, params: dict[str, Any] | None = None) -> Any:
        if path == "/repos/o/r/pulls" and params:
            if params.get("base") == "main":
                return [sync]
            return [old, *FIXTURE[:2]]
        if path.endswith("/files"):
            n = int(path.split("/")[-2])
            return next(p["files"] for p in FIXTURE if p["number"] == n)
        raise AssertionError(f"unexpected GET {path} {params}")

    since = cs.last_sync(get, "o/r")
    assert since == datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
    records = cs.collect_since(get, "o/r")
    assert [p["number"] for p in records] == [101, 102]
    assert records[0]["files"] == FIXTURE[0]["files"]


def test_github_rest_uses_the_token_and_patches_the_body() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.method == "PATCH":
            return httpx.Response(200, json={"number": 200})
        return httpx.Response(200, json={"number": 200, "draft": True})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    get, patch = cs.github("secret-token", client=client)
    assert get("/repos/o/r/pulls/200", None)["number"] == 200
    assert patch("/repos/o/r/pulls/200", {"body": "new"}) == 200
    assert seen[-1].method == "PATCH"
    assert seen[-1].headers["Authorization"] == "Bearer secret-token"
    assert json.loads(seen[-1].content) == {"body": "new"}


def test_main_prints_a_json_result(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[tuple[str, Any]] = []

    def get(path: str, params: dict[str, Any] | None = None) -> Any:
        calls.append((path, params))
        if path == "/repos/o/r/pulls":
            return []
        return _collector_pr("Notes.")

    def patch(path: str, body: dict[str, Any]) -> int:
        calls.append((path, body))
        return 200

    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.setattr(cs, "github", lambda token, client=None: (get, patch))
    # last_sync finds nothing, then collect_since finds nothing, so the body gets the empty section.
    assert cs.main(["--repo", "o/r", "--number", "200"]) == 0
    assert json.loads(capsys.readouterr().out)["updated"] is True
    assert any(path == "/repos/o/r/pulls/200" for path, _ in calls)
