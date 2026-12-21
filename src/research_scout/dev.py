"""The avatar develops for the owner: `/build <repo> <task>` files an issue the dev workflow picks up.

the owner texts the avatar (Telegram) `/build portfolio add a dark mode toggle`. This module files an
issue in the avatar's own repository (config/dev.yaml `home`) from the avatar's account
(avatar-account), labelled `avatar-dev`, with a `Repo: owner/portfolio` line. The label
starts `.github/workflows/avatar-dev.yml`, which lives only in the home repository: it checks out
the named repository with the avatar's token, runs Claude Code there as the avatar and opens a
draft pull request in it for the owner to review (docs/dev.md). The other repositories carry no avatar
files. the owner can also file and label such an issue himself; nothing here is needed for that.

Code decides everything that matters here: which repositories (config/dev.yaml, a reviewed
file), the label, and that text which looks private never becomes work in a public repository,
where the pull request would show it. No model is called.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field, field_validator

from .settings import load_yaml

API = "https://api.github.com"
AVATAR_LOGIN = "avatar-account"
OWNER_LOGIN = "owner"
TITLE_CHARS = 70
MAX_TASK_CHARS = 3500
USAGE = (
    "Usage: /build <repo> [--model <id>] <what to build>\n"
    "Repos: {repos}\n"
    "I file it as an issue in my repository and open a draft pull request in that repo for you "
    "to review. I never merge."
)
_REPO = re.compile(rf"^{OWNER_LOGIN}/[A-Za-z0-9_.-]+$")
# What the workflow accepts after "Model:" (.github/workflows/avatar-dev.yml checks it again).
MODEL_ID = re.compile(r"^[A-Za-z0-9._:/@-]{1,80}$")


class DevConfig(BaseModel):
    enabled: bool = False
    label: str = "avatar-dev"
    # Where the issues go and the one copy of the dev workflow lives.
    home: str = "owner/avatar"
    # short name -> owner/name. Only the owner's own repositories.
    repos: dict[str, str] = Field(default_factory=dict)

    @field_validator("home")
    @classmethod
    def _home_is_owners(cls, v: str) -> str:
        if not _REPO.match(v):
            raise ValueError(f"home: only {OWNER_LOGIN}'s repositories, got {v!r}")
        return v

    @field_validator("repos")
    @classmethod
    def _owner_only(cls, v: dict[str, str]) -> dict[str, str]:
        for short, full in v.items():
            if not _REPO.match(full):
                raise ValueError(f"{short}: only {OWNER_LOGIN}'s repositories, got {full!r}")
        return {k.lower(): full for k, full in v.items()}


def load_dev_config(path: Path) -> DevConfig:
    return DevConfig.model_validate(load_yaml(path))


def parse_build(text: str, cfg: DevConfig) -> tuple[str, str, str] | str:
    """(owner/name, task, model) from `/build <repo> [--model <id>] <task>`, or the reply that
    explains what is wrong. model is "" for the workflow's default (Opus 5.5)."""
    rest = text.split(maxsplit=1)[1] if len(text.split(maxsplit=1)) > 1 else ""
    parts = rest.split(maxsplit=1)
    usage = USAGE.format(repos=", ".join(sorted(cfg.repos)) or "(none set up)")
    if len(parts) < 2:
        return usage
    short, task = parts[0].lower().rstrip(":,"), parts[1].strip()
    full = cfg.repos.get(short) or next(
        (f for f in cfg.repos.values() if f.lower() == short or f.split("/")[1].lower() == short),
        None,
    )
    if full is None:
        return f"I don't develop in {parts[0]!r}.\n{usage}"
    model = ""
    if task.startswith("--model"):
        bits = task.split(maxsplit=2)
        if len(bits) < 3 or not MODEL_ID.match(bits[1]):
            return f"--model needs a model id, then the task.\n{usage}"
        model, task = bits[1], bits[2].strip()
    if len(task) < 10:
        return "Say a little more about what to build (a sentence is enough)."
    return full, task[:MAX_TASK_CHARS], model


def issue_title(task: str) -> str:
    first = task.strip().splitlines()[0].strip().rstrip(".")
    first = first[0].upper() + first[1:] if first else "Task from the owner"
    return first if len(first) <= TITLE_CHARS else first[: TITLE_CHARS - 1].rstrip() + "…"


def issue_body(task: str, channel: str, model: str = "", repo: str = "") -> str:
    pick = (f"Repo: {repo}\n" if repo else "") + (f"Model: {model}\n" if model else "")
    return (
        f"{task.strip()}\n\n"
        f"---\n"
        f"{pick}"
        f"Asked by @{OWNER_LOGIN} over {channel}; filed by his AI avatar ({AVATAR_LOGIN}). The "
        f"`avatar-dev` label starts the avatar's dev workflow, which opens a draft pull request "
        f"in the repository above for the owner to review. _Automated._"
    )


class IssueFiler:
    """Files issues as the avatar with its dev token (classic, `repo` scope only)."""

    def __init__(self, token: str, client: httpx.Client | None = None) -> None:
        self._http = client or httpx.Client(
            base_url=API,
            timeout=20.0,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )

    def private(self, full: str) -> bool:
        resp = self._http.get(f"/repos/{full}")
        resp.raise_for_status()
        return bool(resp.json().get("private"))

    def file(self, full: str, title: str, body: str, label: str) -> dict[str, Any]:
        resp = self._http.post(
            f"/repos/{full}/issues", json={"title": title, "body": body, "labels": [label]}
        )
        resp.raise_for_status()
        out: dict[str, Any] = resp.json()
        return out


def build_command(
    text: str,
    *,
    cfg: DevConfig,
    filer: IssueFiler | None,
    looks_private: Callable[[str], str | None],
    channel: str = "Telegram",
) -> tuple[str, str]:
    """The reply to `/build ...` and a log note (never the task text)."""
    if not cfg.enabled or filer is None:
        return "Developing isn't switched on yet (docs/dev.md).", "dev: off"
    parsed = parse_build(text, cfg)
    if isinstance(parsed, str):
        return parsed, "dev: usage"
    full, task, model = parsed
    try:
        public = not filer.private(full)
    except httpx.HTTPError as exc:
        return f"I can't reach {full} with my token ({type(exc).__name__}).", "dev: no repo"
    if public:
        what = looks_private(task)
        if what:
            return (
                f"Not filed: that has {what} in it, and {full} is public, so the issue would be "
                "too. Rephrase without it.",
                f"dev: held back ({what})",
            )
    body = issue_body(task, channel, model, full)
    try:
        issue = filer.file(cfg.home, issue_title(task), body, cfg.label)
    except httpx.HTTPError as exc:
        return f"GitHub refused the issue ({type(exc).__name__}). Try again later.", "dev: refused"
    return (
        f"Filed {cfg.home}#{issue.get('number')} for {full}: {issue.get('html_url')}\n"
        f"I'm starting on it. A draft pull request in {full} comes to you for review; comment "
        f"@{AVATAR_LOGIN} on that issue to ask for changes.",
        "dev: filed",
    )
