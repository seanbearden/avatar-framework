"""Push the public copy to its repository, as the avatar's own account. Every lock refuses on its
own; any one of them stops the push:

1. `publish: true` in config/public_layer.yaml (the owner's approval, merged by him).
2. The report from the build is not blocked.
3. The destination is not the private source repository.
4. The destination exists and GitHub says the token may push to it.
5. The tree is scanned again here, and once more as git will commit it.

It adds one ordinary commit on top of what is there. It never force-pushes, never rewrites the
public history, never creates, deletes or changes the visibility of a repository. The
destination is the owner's (`owner/...`), with the avatar as a collaborator; it starts private,
so the owner sees the first copy before he makes it public. The token reaches git through the environment, never
the command line or a URL, so it does not appear in process lists or logs.
"""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import httpx

from public_layer.export import LayerConfig, Report, missing_terms
from public_layer.leakcheck import Checker

API = "https://api.github.com"
Runner = Callable[[Sequence[str], Path, dict[str, str]], subprocess.CompletedProcess[str]]


def _run(args: Sequence[str], cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(args), cwd=cwd, env=env, capture_output=True, text=True, check=False)


def git_env(token: str) -> dict[str, str]:
    basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_CONFIG")}
    env.update(
        {
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
            "GIT_CONFIG_VALUE_0": f"AUTHORIZATION: basic {basic}",
            "GIT_TERMINAL_PROMPT": "0",
        }
    )
    return env


def accept_invitation(repo: str, client: httpx.Client) -> bool:
    """Accept the owner's pending invitation to `repo`, if there is one. Only that repository's."""
    got = client.get(f"{API}/user/repository_invitations", params={"per_page": 100})
    # An outage raises: False means there is no invitation.
    got.raise_for_status()
    invitations = got.json()
    if not isinstance(invitations, list):
        raise ValueError("GitHub's answer is not a list of invitations")
    for inv in invitations:
        if str(inv.get("repository", {}).get("full_name", "")).lower() == repo.lower():
            done = client.patch(f"{API}/user/repository_invitations/{inv['id']}")
            if done.status_code != 204:
                raise httpx.HTTPError(f"accepting the invitation: HTTP {done.status_code}")
            return True
    return False


def ensure_repo(cfg: LayerConfig, client: httpx.Client) -> str:
    """'' when the destination exists and the token may push to it; otherwise why not. The
    destination is the owner's repository, which the owner creates and invites the avatar to;
    the avatar accepts that one invitation itself. It never creates a repository."""
    repo = cfg.destination.repo
    for attempt in range(2):
        got = client.get(f"{API}/repos/{repo}")
        if got.status_code == 200 and got.json().get("permissions", {}).get("push"):
            return ""
        if got.status_code not in (200, 404):
            return f"refused: could not read the destination ({got.status_code})"
        try:
            if attempt == 0 and not accept_invitation(repo, client):
                break
        except (httpx.HTTPError, ValueError) as exc:
            return f"refused: could not accept an invitation ({type(exc).__name__})"
    if got.status_code == 404:
        return "refused: the destination does not exist or the avatar is not invited to it"
    return "refused: the token may not push to the destination"


def _replace_tree(work: Path, tree: Path) -> None:
    for child in work.iterdir():
        if child.name == ".git":
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()
    for src in tree.rglob("*"):
        if src.is_file() and not src.is_symlink():
            dest = work / src.relative_to(tree)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)


def publish(
    tree: Path,
    cfg: LayerConfig,
    report: Report,
    *,
    checker: Checker,
    token: str,
    source_repo: str,
    dry_run: bool = False,
    client: httpx.Client | None = None,
    run: Runner = _run,
    now: datetime | None = None,
) -> str:
    dest = cfg.destination
    if not cfg.publish:
        return "off: publish is false in config/public_layer.yaml"
    if report.blocked:
        return "refused: the build report is blocked"
    if gone := missing_terms(cfg):
        return f"refused: no private words in {', '.join(gone)} (term_env_required)"
    if dest.repo.lower() == source_repo.lower():
        return "refused: the destination is the private source repository"
    if checker.scan_tree(tree):
        return "refused: the tree has findings"
    if dry_run:
        return f"dry run: would publish {len(report.kept)} files to {dest.repo}"
    if not token:
        return "refused: no token"

    own = client is None
    client = client or httpx.Client(
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        timeout=30,
    )
    try:
        why = ensure_repo(cfg, client)
    finally:
        if own:
            client.close()
    if why:
        return why

    env = git_env(token)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)

        def git(*args: str) -> subprocess.CompletedProcess[str]:
            return run(["git", *args], work, env)

        git("init", "-q")
        git("remote", "add", "origin", f"https://github.com/{dest.repo}.git")
        if git("fetch", "-q", "--depth", "1", "origin", dest.branch).returncode == 0:
            git("checkout", "-q", "-B", dest.branch, "FETCH_HEAD")
        else:
            git("checkout", "-q", "--orphan", dest.branch)
        _replace_tree(work, tree)
        if checker.scan_tree(work):
            return "refused: the work tree has findings"
        git("add", "-A")
        if git("diff", "--cached", "--quiet").returncode == 0:
            return "unchanged: nothing new to publish"
        stamp = (now or datetime.now(UTC)).strftime("%Y-%m-%d")
        commit = git(
            "-c",
            f"user.name={dest.author_name}",
            "-c",
            f"user.email={dest.author_email}",
            "commit",
            "-q",
            "-m",
            f"Snapshot {stamp}\n\nGenerated by the avatar from its private repository; "
            "every file passed the leak check.",
        )
        if commit.returncode != 0:
            return "failed: commit"
        pushed = git("push", "-q", "origin", f"HEAD:refs/heads/{dest.branch}")
        if pushed.returncode != 0:
            return "failed: push (never forced; the next run tries again)"
        sha = git("rev-parse", "--short", "HEAD").stdout.strip()
    return f"published {sha} to {dest.repo}"
