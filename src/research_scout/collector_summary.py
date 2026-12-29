"""What is waiting in the collector branch, for its draft pull request into main.

`.github/workflows/collector-summary.yml` runs this when the collector pull request into main is
opened or updated. It reads the pull requests merged into `collector` since the last sync to
`main`, groups them by area (`scout`, `chat`, `phone`, `lanes`, `Terraform`), and flags any
change touching Terraform files, IAM bindings or Cloud Run service definitions.

The result goes into that pull request's body between two marker comments. A later run replaces
only what is between them. This module never merges, never marks the pull request ready and
never touches branch protections: it changes the body and nothing else.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import httpx

from .clock import parse_ts

Get = Callable[[str, dict[str, Any] | None], Any]
Patch = Callable[[str, dict[str, Any]], int]

MARKER_START = "<!-- collector-summary:start -->"
MARKER_END = "<!-- collector-summary:end -->"

AREAS = ("scout", "chat", "phone", "lanes", "Terraform")
FLAG_TERRAFORM = "Terraform files"
FLAG_IAM = "IAM bindings"
FLAG_CLOUD_RUN = "Cloud Run service definitions"
FLAGS = (FLAG_TERRAFORM, FLAG_IAM, FLAG_CLOUD_RUN)

SCOUT_PATHS = frozenset(
    {
        "src/research_scout/scout.py",
        "src/research_scout/job.py",
        "src/research_scout/pipeline.py",
        "src/research_scout/library.py",
        "src/research_scout/delivery.py",
        "src/research_scout/settings.py",
        "src/research_scout/models.py",
        "src/research_scout/modelconfig.py",
        "src/research_scout/interests.py",
        "src/research_scout/feed.py",
        "src/research_scout/audit.py",
        "src/research_scout/selfreview.py",
        "src/research_scout/records.py",
        "src/research_scout/scoreboard.py",
        "src/research_scout/ratings.py",
        "src/research_scout/propose.py",
        "src/research_scout/trust.py",
        "src/research_scout/trust_gate.py",
        "src/research_scout/passes.py",
        "src/research_scout/flow.py",
        "src/research_scout/goal.py",
        "src/research_scout/outage.py",
        "src/research_scout/outage_log.py",
        "src/research_scout/jobwatch.py",
        "src/research_scout/failkind.py",
        "src/research_scout/clock.py",
        "src/research_scout/paths.py",
        "src/avatar_framework/scout.py",
        "config/interests.yaml",
        "config/models.yaml",
        "config/trust.yaml",
        "docs/scout.md",
        "tests/test_research_scout.py",
    }
)
SCOUT_PREFIXES = (
    "src/research_scout/sources/",
    "src/research_scout/judges/",
    "src/research_scout/migrations/",
)

_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
IAM_PATTERNS = (
    re.compile(r"google_[A-Za-z0-9_]*_iam_[A-Za-z0-9_]+"),
    re.compile(r"\biam\.googleapis\.com\b"),
    re.compile(r"\badd-iam-policy-binding\b"),
    re.compile(r"\broles/[A-Za-z0-9_.]+\b"),
    re.compile(r"\b(?:member|members)\s*="),
    re.compile(r"\bprincipal(?:Set)?\s*="),
)
CLOUD_RUN_SERVICE = re.compile(r"google_cloud_run_(?:v2_)?service\b")


@dataclass(frozen=True)
class Flag:
    kind: str
    number: int
    path: str


@dataclass(frozen=True)
class Update:
    updated: bool
    reason: str


def _path_of(file: Mapping[str, Any]) -> str:
    raw = str(file.get("filename") or file.get("path") or "").strip()
    while raw.startswith("./"):
        raw = raw[2:]
    return raw.lstrip("/")


def files_of(pr: Mapping[str, Any]) -> list[tuple[str, str]]:
    """The changed files of one pull request, as (path, patch) pairs."""
    out: list[tuple[str, str]] = []
    for item in pr.get("files") or []:
        if isinstance(item, str):
            out.append((item, ""))
        elif isinstance(item, Mapping):
            out.append((_path_of(item), str(item.get("patch") or "")))
            if item.get("previous_filename"):
                out.append((_path_of({"filename": item["previous_filename"]}), ""))
    return out


def _is_terraform_file(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return path.endswith((".tf", ".tfvars", ".tfvars.json", ".tf.json")) or name in {
        ".terraform.lock.hcl",
        "terraform.tfvars",
    }


def _is_terraform_area(path: str) -> bool:
    return _is_terraform_file(path) or path.startswith("infra/")


def _is_chat(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    stem = name.rsplit(".", 1)[0]
    if path.startswith("src/research_scout/") and (
        stem in {"chat", "chat_serve"}
        or stem.startswith("chat_")
        or path.startswith("src/research_scout/chat_")
    ):
        return True
    if path in {"config/chat.yaml", "docs/chat.md"} or path.startswith("docs/chat-"):
        return True
    return path.startswith("tests/") and (
        stem.startswith("test_chat") or stem.startswith("test_http_chat")
    )


def _is_phone(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    stem = name.rsplit(".", 1)[0]
    if path.startswith("src/research_scout/") and (
        stem in {"phone", "phone_serve"}
        or stem.startswith("phone_")
        or path.startswith("src/research_scout/phone_")
    ):
        return True
    if path in {"config/phone.yaml", "docs/phone.md"} or path.startswith("docs/phone-"):
        return True
    return path.startswith("tests/") and (
        stem.startswith("test_phone") or stem.startswith("test_http_phone")
    )


def _is_scout(path: str) -> bool:
    return path in SCOUT_PATHS or any(path.startswith(prefix) for prefix in SCOUT_PREFIXES)


def areas_for_file(path: str) -> list[str]:
    """The areas one changed file belongs to, in the order the summary lists them."""
    out: list[str] = []
    if _is_scout(path):
        out.append("scout")
    if _is_chat(path):
        out.append("chat")
    if _is_phone(path):
        out.append("phone")
    if _is_terraform_area(path):
        out.append("Terraform")
    return out or ["lanes"]


def areas_for(pr: Mapping[str, Any]) -> list[str]:
    """The areas one pull request belongs to, each once, in summary order."""
    found = {area for path, _ in files_of(pr) for area in areas_for_file(path)}
    if not found:
        found = {"lanes"}
    return [area for area in AREAS if area in found]


def group(prs: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group pull request records by area. A change spanning two areas is in both."""
    out: dict[str, list[dict[str, Any]]] = {area: [] for area in AREAS}
    for pr in sorted(prs, key=lambda p: int(p.get("number") or 0)):
        for area in areas_for(pr):
            out[area].append(dict(pr))
    return out


def _changed_lines(patch: str) -> list[str]:
    out: list[str] = []
    for line in patch.splitlines():
        if line.startswith(("+++", "---", "@@")):
            continue
        if line.startswith(("+", "-")):
            out.append(line[1:])
    return out


def flags_for_file(number: int, path: str, patch: str = "") -> list[Flag]:
    """What one changed file flags, if anything."""
    out: list[Flag] = []
    if _is_terraform_file(path):
        out.append(Flag(FLAG_TERRAFORM, number, path))
    text = "\n".join(_changed_lines(patch))
    if text:
        if any(pattern.search(text) for pattern in IAM_PATTERNS):
            out.append(Flag(FLAG_IAM, number, path))
        if CLOUD_RUN_SERVICE.search(text):
            out.append(Flag(FLAG_CLOUD_RUN, number, path))
    return out


def flags_for(prs: Sequence[Mapping[str, Any]]) -> list[Flag]:
    """Every flag across these pull requests, in a stable order, without duplicates."""
    seen: set[Flag] = set()
    for pr in prs:
        number = int(pr.get("number") or 0)
        for path, patch in files_of(pr):
            seen.update(flags_for_file(number, path, patch))
    order = {kind: i for i, kind in enumerate(FLAGS)}
    return sorted(seen, key=lambda f: (order.get(f.kind, 99), f.number, f.path))


def description_of(pr: Mapping[str, Any]) -> str:
    """The pull request's description, without HTML comments or the summary markers."""
    body = str(pr.get("body") or "")
    body = _COMMENT.sub("", body)
    body = body.replace(MARKER_START, "").replace(MARKER_END, "")
    lines = [line.rstrip() for line in body.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def _number(pr: Mapping[str, Any]) -> int:
    return int(pr.get("number") or 0)


def _title(pr: Mapping[str, Any]) -> str:
    return " ".join(str(pr.get("title") or "").split())


def render(prs: Sequence[Mapping[str, Any]], since: datetime | None = None) -> str:
    """The summary's Markdown, without the marker comments that surround it in the body."""
    lines = ["## Collector summary", ""]
    when = f" Last sync to `main`: {since.date().isoformat()}." if since is not None else ""
    if not prs:
        lines.append("_No pull requests have been merged into `collector` since then._")
    else:
        lines.append(
            f"_Pull requests merged into `collector` since the last sync to `main`.{when}_"
        )

    flags = flags_for(prs)
    lines += ["", "### Flags", ""]
    if flags:
        for flag in flags:
            lines.append(f"- **{flag.kind}**: #{flag.number} (`{flag.path}`)")
    else:
        lines.append("- None: no Terraform files, IAM bindings or Cloud Run service definitions.")

    grouped = group(prs)
    for area in AREAS:
        if not grouped[area]:
            continue
        lines += ["", f"### {area}", ""]
        for pr in grouped[area]:
            lines.append(f"- **#{_number(pr)} — {_title(pr)}**")
            description = description_of(pr)
            if description:
                for line in description.split("\n"):
                    lines.append(f"  {line}" if line.strip() else "  ")
    return "\n".join(lines).strip()


def with_section(body: str, content: str) -> str:
    """`body` with the rendered section between the markers, replacing any earlier one."""
    section = f"{MARKER_START}\n{content.strip()}\n{MARKER_END}"
    start = body.find(MARKER_START)
    end = body.find(MARKER_END, start + len(MARKER_START)) if start != -1 else -1
    if start != -1 and end != -1:
        return body[:start] + section + body[end + len(MARKER_END) :]
    if start != -1 or MARKER_END in body:
        # A stray marker cannot be paired with the other safely: take it out and append once.
        cleaned = body.replace(MARKER_START, "").replace(MARKER_END, "")
        return with_section(cleaned, content)
    if body.strip():
        return body.rstrip() + "\n\n" + section + "\n"
    return section + "\n"


def build_body(body: str, prs: Sequence[Mapping[str, Any]], since: datetime | None = None) -> str:
    return with_section(body, render(prs, since))


def _paged(
    get: Get,
    path: str,
    params: dict[str, Any],
    pages: int = 50,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for page in range(1, pages + 1):
        batch = get(path, {**params, "per_page": 100, "page": page})
        if not isinstance(batch, list):
            raise ValueError(f"GitHub's answer for {path} is not a list")
        rows = [row for row in batch if isinstance(row, dict)]
        out += rows
        if len(batch) < 100:
            return out
    raise RuntimeError(f"{path} has more than {pages} pages")


def last_sync(get: Get, repo: str) -> datetime | None:
    """When the collector branch last reached main, from GitHub's record of merged pull requests."""
    owner = repo.split("/", 1)[0]
    prs = _paged(
        get,
        f"/repos/{repo}/pulls",
        {"state": "closed", "base": "main", "head": f"{owner}:collector"},
    )
    times = [
        t
        for pr in prs
        if (pr.get("head") or {}).get("ref") == "collector"
        for t in [parse_ts(pr.get("merged_at"))]
        if t is not None
    ]
    return max(times) if times else None


def collect_since(
    get: Get,
    repo: str,
    since: datetime | None = None,
) -> list[dict[str, Any]]:
    """Merged pull requests into collector after `since` (or after the last sync to main)."""
    if since is None:
        since = last_sync(get, repo)
    prs = _paged(get, f"/repos/{repo}/pulls", {"state": "closed", "base": "collector"})
    out: list[dict[str, Any]] = []
    for pr in prs:
        merged = parse_ts(pr.get("merged_at"))
        if merged is None:
            continue
        if since is not None and merged <= since:
            continue
        base = (pr.get("base") or {}).get("ref")
        if base not in (None, "collector"):
            continue
        number = int(pr.get("number") or 0)
        files = _paged(get, f"/repos/{repo}/pulls/{number}/files", {})
        out.append({**pr, "files": files})
    out.sort(key=lambda p: int(p.get("number") or 0))
    return out


def update_body(
    get: Get,
    patch: Patch,
    repo: str,
    number: int,
    *,
    since: datetime | None = None,
    prs: Sequence[Mapping[str, Any]] | None = None,
) -> Update:
    """Rewrite the summary section of the draft collector pull request's body, and nothing else."""
    pr = get(f"/repos/{repo}/pulls/{number}", None)
    if not isinstance(pr, dict):
        raise ValueError(f"GitHub did not answer with pull request #{number}")
    base = (pr.get("base") or {}).get("ref")
    head = (pr.get("head") or {}).get("ref")
    if base != "main" or head != "collector":
        return Update(False, "not the collector pull request into main")
    if not pr.get("draft"):
        return Update(False, "the collector pull request is not a draft")
    if prs is None:
        if since is None:
            since = last_sync(get, repo)
        prs = collect_since(get, repo, since)
    old = str(pr.get("body") or "")
    new = build_body(old, prs, since)
    if new == old:
        return Update(False, "the summary is already up to date")
    patch(f"/repos/{repo}/pulls/{number}", {"body": new})
    return Update(True, f"updated the collector summary with {len(prs)} pull request(s)")


def github(token: str, client: httpx.Client | None = None) -> tuple[Get, Patch]:
    """GitHub REST get and patch functions with the given token."""
    http = client or httpx.Client(timeout=30)
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "avatar-collector-summary",
    }

    def get(path: str, params: dict[str, Any] | None = None) -> Any:
        r = http.get(f"https://api.github.com{path}", headers=headers, params=params)
        r.raise_for_status()
        got = r.json()
        if not isinstance(got, dict | list):
            raise ValueError("GitHub's answer is not an object or a list")
        return got

    def patch(path: str, body: dict[str, Any]) -> int:
        r = http.patch(f"https://api.github.com{path}", headers=headers, json=body)
        r.raise_for_status()
        return int(r.status_code)

    return get, patch


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--number", "--pr", dest="number", type=int, required=True)
    parser.add_argument("--since", default="", help="ISO timestamp; default is the last sync")
    args = parser.parse_args(argv)
    if not args.repo:
        parser.error("--repo is required (or set GITHUB_REPOSITORY)")
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
    if not token:
        parser.error("set GITHUB_TOKEN or GH_TOKEN")
    since = parse_ts(args.since) if args.since else None
    get, patch = github(token)
    result = update_body(get, patch, args.repo, args.number, since=since)
    print(json.dumps({"updated": result.updated, "reason": result.reason}))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
