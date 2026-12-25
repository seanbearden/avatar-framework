"""Merged skills go live without a deploy, and the safest ones merge themselves (docs/skills.md).

**Live from main.** Before the scout job runs the skills, it reads `src/research_scout/skills/`
on `main` through the avatar's GitHub token and loads any skill the image does not have yet. A
module is loaded only if it passes the same guard as a skill pull request (`check_module`), so
what runs this way can do no more than a skill in the image could: read the library, read the
hosts it lists. A module that fails the guard or does not import is skipped and reported.

**Auto-merge.** `.github/workflows/skill-automerge.yml` runs after CI passes on a skill pull
request and calls `eligible` here, from a checkout of `main`, never of the pull request: the pull
request's files are read as text through the API and nothing in them runs in that workflow. It
merges only when all of these hold, and otherwise leaves the pull request for the owner:

- `automerge.enabled` in config/skills.yaml (the owner's file; a skill cannot change it);
- the author is the avatar's account, the base is `main`, CI passed on the current head;
- the pull request adds exactly a skill's three files, nothing else, and they pass the guard
  against `main` as it is now;
- with `library_only`, the skill lists no hosts: it reads only the avatar's own library;
- fewer than `max_per_week` skills merged themselves in the last 7 days.
"""

from __future__ import annotations

import base64
import importlib.util
import json
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .settings import SECTIONS, load_yaml, validated
from .skills.base import SKILLS
from .skills_guard import (
    DOC_DIR,
    SKILL_DIR,
    TEST_DIR,
    GuardError,
    SkillFiles,
    card_path,
    check_module,
    check_skill,
)

AVATAR_LOGIN = "avatar-account"
BRANCH_PREFIX = "avatar-skill/"
MAX_AUTOMERGE_PER_WEEK = 2  # a reviewed commit raises it


class AutomergeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    library_only: bool = True
    max_per_week: int = Field(default=1, ge=0, le=MAX_AUTOMERGE_PER_WEEK)


def load_automerge_config(path: Path) -> AutomergeConfig:
    return validated(
        AutomergeConfig, load_yaml(path), path, section="automerge", sections=SECTIONS["skills"]
    )


# ---- live from main ----------------------------------------------------------------------------

Get = Callable[[str, dict[str, Any] | None], Any]  # GitHub REST GET, path -> JSON


def load_from_main(get: Get, repo: str, *, ref: str = "main") -> dict[str, Any]:
    """Load skills merged to `ref` that this image lacks. Returns {"loaded": [...], "skipped": {}}."""
    out: dict[str, Any] = {"loaded": [], "skipped": {}}
    listing = get(f"/repos/{repo}/contents/{SKILL_DIR}", {"ref": ref})
    names = sorted(
        e["name"].removesuffix(".py")
        for e in listing
        if isinstance(e, dict)
        and e.get("type") == "file"
        and e.get("name", "").endswith(".py")
        and e["name"] not in ("__init__.py", "base.py")
    )
    tmp = Path(tempfile.mkdtemp(prefix="skills-live-"))
    for name in names:
        if name in SKILLS or f"research_scout.skills.{name}" in sys.modules:
            continue
        try:
            got = get(f"/repos/{repo}/contents/{SKILL_DIR}/{name}.py", {"ref": ref})
            text = base64.b64decode(got["content"]).decode("utf-8")
            check_module(name, text)
            path = tmp / f"{name}.py"
            path.write_text(text, encoding="utf-8")
            full = f"research_scout.skills.{name}"
            spec = importlib.util.spec_from_file_location(full, path)
            if spec is None or spec.loader is None:
                raise ImportError("no loader")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[full] = mod
            try:
                spec.loader.exec_module(mod)
            except BaseException:
                sys.modules.pop(full, None)
                raise
            if name not in SKILLS:
                raise ImportError("it did not register a skill")
            out["loaded"].append(name)
        except Exception as exc:  # noqa: BLE001 - one bad module never stops the others
            out["skipped"][name] = f"{type(exc).__name__}: {exc}"[:300]
    return out


def github_get(token: str, client: Any = None) -> Get:
    import httpx

    http = client or httpx.Client(timeout=20)
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "avatar-skills",
    }

    def get(path: str, params: dict[str, Any] | None = None) -> Any:
        r = http.get(f"https://api.github.com{path}", headers=headers, params=params)
        r.raise_for_status()
        got = r.json()
        if not isinstance(got, dict | list):
            raise ValueError("GitHub's answer is not an object or a list")
        return got

    return get


# ---- auto-merge -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Verdict:
    merge: bool
    reason: str
    number: int = 0
    sha: str = ""


def _paged(get: Get, path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for page in range(1, 11):
        batch = get(path, {**params, "per_page": 100, "page": page})
        out += batch
        if len(batch) < 100:
            break
    return out


def eligible(
    get: Get, repo: str, head_branch: str, head_sha: str, cfg: AutomergeConfig, now: datetime
) -> Verdict:
    """Whether the skill pull request on `head_branch` at `head_sha` may merge itself."""
    if not cfg.enabled:
        return Verdict(False, "auto-merge is off in config/skills.yaml")
    if not head_branch.startswith(BRANCH_PREFIX):
        return Verdict(False, "not a skill branch")
    owner = repo.split("/")[0]
    prs = get(f"/repos/{repo}/pulls", {"state": "open", "head": f"{owner}:{head_branch}"})
    if len(prs) != 1:
        return Verdict(False, "no single open pull request for that branch")
    pr = prs[0]
    n = int(pr["number"])
    if pr["user"]["login"].lower() != AVATAR_LOGIN or pr["base"]["ref"] != "main":
        return Verdict(False, "not the avatar's pull request against main", n)
    if pr["head"]["sha"] != head_sha:
        return Verdict(False, "the head moved after CI ran", n)
    files = _paged(get, f"/repos/{repo}/pulls/{n}/files", {})
    if any(f.get("status") != "added" for f in files):
        return Verdict(False, "it changes or removes an existing file", n)
    texts: dict[str, str] = {}
    for f in files:
        got = get(f"/repos/{repo}/contents/{f['filename']}", {"ref": head_sha})
        texts[f["filename"]] = base64.b64decode(got["content"]).decode("utf-8")
    mods = [p for p in texts if p.startswith(f"{SKILL_DIR}/")]
    if len(mods) != 1:
        return Verdict(False, "not exactly one skill module", n)
    name = mods[0].rsplit("/", 1)[1].removesuffix(".py")
    skill = SkillFiles(
        name,
        texts.get(f"{SKILL_DIR}/{name}.py", ""),
        texts.get(f"{TEST_DIR}/test_{name}.py", ""),
        texts.get(f"{DOC_DIR}/{name}.md", ""),
        texts.get(card_path(name), ""),
    )
    if set(texts) != set(skill.paths) or card_path(name) not in texts:
        return Verdict(False, "files other than the skill's four", n)
    main_sha = get(f"/repos/{repo}/git/ref/heads/main", None)["object"]["sha"]
    tree = get(f"/repos/{repo}/git/trees/{main_sha}", {"recursive": "1"})
    try:
        attrs = check_skill(skill, {t["path"] for t in tree.get("tree", [])})
    except GuardError as exc:
        return Verdict(False, f"guard: {exc}", n)
    if cfg.library_only and attrs["hosts"]:
        return Verdict(False, "it reads websites, so the owner reviews it", n)
    since = now - timedelta(days=7)
    merged = [
        p
        for p in _paged(
            get, f"/repos/{repo}/pulls", {"state": "closed", "sort": "updated", "direction": "desc"}
        )
        if p["head"]["ref"].startswith(BRANCH_PREFIX)
        and p.get("merged_at")
        and datetime.fromisoformat(p["merged_at"].replace("Z", "+00:00")) >= since
        and "Merged automatically" in (p.get("body") or "")
    ]
    if len(merged) >= cfg.max_per_week:
        return Verdict(False, f"{len(merged)} skill(s) merged themselves this week", n)
    return Verdict(True, f"skill {name} passed", n, head_sha)


def main(argv: list[str] | None = None) -> int:
    """For the workflow: prints a JSON verdict. Never merges; the workflow does, if told to."""
    import argparse
    import os

    p = argparse.ArgumentParser(prog="skills-automerge")
    p.add_argument("--repo", required=True)
    p.add_argument("--branch", required=True)
    p.add_argument("--sha", required=True)
    p.add_argument("--config", default="config/skills.yaml")
    a = p.parse_args(argv)
    v = eligible(
        github_get(os.environ["GITHUB_TOKEN"]),
        a.repo,
        a.branch,
        a.sha,
        load_automerge_config(Path(a.config)),
        datetime.now(UTC),
    )
    print(json.dumps(v.__dict__))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
