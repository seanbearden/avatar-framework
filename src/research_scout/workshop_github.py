"""GitHub calls the workshop makes, as the avatar's own account, and the checks on its token.

Why a classic token and not a fine-grained one: GitHub's documentation lists "using fine-grained
personal access token to contribute to public repos where the user is not a member" as a
limitation of fine-grained tokens (docs.github.com, "Managing your personal access tokens",
fetched 2026-12-19). Opening a pull request on someone else's project from a fork is exactly that.
So the workshop uses a classic token, and the check below insists on the narrowest classic scope
that can do it: `public_repo`, which reaches public repositories only. the owner's private
repositories, the avatar repository included, are out of its reach whatever the code does.

What this module never does: merge (there is no call to a merge endpoint, and a test fails if one
appears), close or reopen anyone's issue or pull request, review, approve, label, assign, star,
follow, or edit anything under `.github/`. It writes exactly four kinds of thing: commits on
its own fork, pull requests, comments (`comment`), and issues (`open_issue`):
attack reports in one project, and one that the owner said yes to in the repository it was for
(bug_reports.py). Each is capped by the caller.
"""

from __future__ import annotations

import base64
import re
import time
from typing import Any

import httpx

API = "https://api.github.com"
# Scopes a workshop token may carry. Anything wider (repo, workflow, admin:*, delete_repo, ...)
# is refused: the workshop runs next to text written by strangers.
ALLOWED_SCOPES = frozenset({"public_repo", "read:user", "user:email"})
USER_AGENT = "avatar-account-workshop (the owner's AI; https://example.com/avatar)"


class TokenRefused(RuntimeError):
    """The token is for the wrong account or can do more than the workshop needs."""


class CallRefused(RuntimeError):
    """A call outside the short list the workshop needs (docs/ai-security.md)."""


# The token can do anything `public_repo` allows: write to any of the account's public
# repositories, open pull requests and comments anywhere, star, follow, delete its own repos.
# GitHub offers nothing narrower that can contribute to other people's projects (fine-grained
# tokens cannot; see above), so the narrowing is done here, in code, on every call: reads, and
# exactly these writes. Anything else is refused before the token leaves the process, whatever
# a steered model or a bug asks for.
_OWN_GIT = r"/repos/{me}/[\w.-]+/(?:git/(?:blobs|trees|commits|refs(?:/heads/[\w./-]*[\w.-])?)|merge-upstream)"
_WRITES = (
    ("POST", r"/repos/[\w.-]+/[\w.-]+/forks"),
    ("POST", _OWN_GIT),
    ("PATCH", r"/repos/{me}/[\w.-]+/git/refs/heads/[\w./-]*[\w.-]"),
    ("POST", r"/repos/[\w.-]+/[\w.-]+/pulls"),
    ("POST", r"/repos/[\w.-]+/[\w.-]+/issues/\d+/comments"),
    (
        "POST",
        r"/repos/Agent-Threat-Rule/agent-threat-rules/issues",
    ),  # attack_reports.py, only there
)


_MERGE = re.compile(
    r"/pulls/[^/]+/merge/?$"  # the merge endpoint of a pull request
    r"|^/repos/[^/]+/[^/]+/merges/?$"  # and of a branch
)


def refused(method: str, url: str, login: str, *, issues_in: str = "") -> str | None:
    """Why the workshop may not make this call, or None. `issues_in`: the one repository, as
    owner/name, where the owner said yes to an issue (bug_reports.py)."""
    from urllib.parse import urlparse

    u = urlparse(url)
    if u.scheme != "https" or u.hostname != "api.github.com" or u.port not in (None, 443):
        return f"the token only goes to api.github.com, not {u.hostname!r}"
    if "%" in u.path or any(seg in (".", "..") for seg in u.path.split("/")):
        return "encoded or dot path segments are refused"
    method = method.upper()
    if method in ("GET", "HEAD"):
        return None
    if u.fragment:
        return "a '#' cuts the address short: the call would act on something else"
    if issues_in and method == "POST" and u.path == f"/repos/{issues_in}/issues":
        return None
    me = f"(?i:{re.escape(login)})"  # the account's letter case is free, the route's is not
    for m, pattern in _WRITES:
        if m == method and re.fullmatch(pattern.replace("{me}", me), u.path, flags=re.A):
            return None
    return f"{method} {u.path} is not a call the workshop makes"


class GitHub:
    expires: str = ""  # when the token stops working, as GitHub reports it; "" if it never does

    def __init__(
        self,
        token: str,
        *,
        login: str,
        client: httpx.Client | None = None,
        sleep: Any = time.sleep,
        issues_in: str = "",
    ) -> None:
        self.login = login
        self.issues_in = issues_in
        self._sleep = sleep
        self._http = client or httpx.Client(timeout=30.0)
        self._headers = {
            "Authorization": f"Bearer {token.strip()}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": USER_AGENT,
        }

    # ---- plumbing --------------------------------------------------------------------------

    def _req(self, method: str, path: str, **kw: Any) -> httpx.Response:
        url = path if path.startswith("http") else API + path
        if _MERGE.search(httpx.URL(url).path) and method.upper() not in ("GET", "HEAD"):
            raise AssertionError("the workshop never merges")  # belt and braces; see the test
        why = refused(method, url, self.login, issues_in=self.issues_in)
        if why:
            raise CallRefused(why)
        r = self._http.request(method, url, headers=self._headers, **kw)
        if "github-authentication-token-expiration" in r.headers:
            self.expires = r.headers["github-authentication-token-expiration"]
        return r

    def _json(self, method: str, path: str, **kw: Any) -> Any:
        r = self._req(method, path, **kw)
        r.raise_for_status()
        return r.json() if r.content else None

    # ---- identity --------------------------------------------------------------------------

    def check_login(self) -> None:
        """Refuse a token for another account: what it wrote would be in someone else's name."""
        who = str(self._json("GET", "/user").get("login", ""))
        if who.lower() != self.login.lower():
            raise TokenRefused(f"token is for {who!r}, not the avatar's account {self.login!r}")

    def check_token(self) -> dict[str, Any]:
        """Refuse a token for another account, or one with scopes beyond ALLOWED_SCOPES."""
        r = self._req("GET", "/user")
        r.raise_for_status()
        who = r.json().get("login", "")
        if who.lower() != self.login.lower():
            raise TokenRefused(f"token is for {who!r}, not the avatar's account {self.login!r}")
        header = r.headers.get("x-oauth-scopes")
        if header is None:
            raise TokenRefused(
                "not a classic token: fine-grained tokens cannot open pull requests on projects "
                "the account is not a member of; create a classic token with only public_repo"
            )
        scopes = {s.strip() for s in header.split(",") if s.strip()}
        extra = scopes - ALLOWED_SCOPES
        if extra:
            raise TokenRefused(f"token has scopes beyond public_repo: {sorted(extra)}")
        if "public_repo" not in scopes:
            raise TokenRefused("token lacks public_repo, so it cannot open pull requests")
        # A classic token can be made to expire; one that never does is a standing risk.
        return {"login": who, "scopes": sorted(scopes), "expires": self.expires or "never"}

    # ---- reading ---------------------------------------------------------------------------

    def search_issues(self, q: str, *, per_page: int = 30) -> list[dict[str, Any]]:
        data = self._json(
            "GET", "/search/issues", params={"q": q, "per_page": per_page, "sort": "updated"}
        )
        self._sleep(2.1)  # search allows 30 requests a minute
        return list(data.get("items", []))

    def repo(self, full_name: str) -> dict[str, Any]:
        return dict(self._json("GET", f"/repos/{full_name}"))

    def issue(self, full_name: str, number: int) -> dict[str, Any]:
        return dict(self._json("GET", f"/repos/{full_name}/issues/{number}"))

    def issue_comments(self, full_name: str, number: int) -> list[dict[str, Any]]:
        return list(
            self._json(
                "GET", f"/repos/{full_name}/issues/{number}/comments", params={"per_page": 50}
            )
        )

    def file(self, full_name: str, path: str, ref: str | None = None) -> str | None:
        params = {"ref": ref} if ref else None
        r = self._req("GET", f"/repos/{full_name}/contents/{path}", params=params)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        data = r.json()
        if not isinstance(data, dict) or data.get("type") != "file":
            return None
        if data.get("encoding") == "base64":
            return base64.b64decode(data.get("content", "")).decode("utf-8", "replace")
        return None

    def head_sha(self, full_name: str, branch: str) -> str:
        return str(self._json("GET", f"/repos/{full_name}/commits/{branch}")["sha"])

    def tree(self, full_name: str, sha: str) -> list[str]:
        data = self._json("GET", f"/repos/{full_name}/git/trees/{sha}", params={"recursive": "1"})
        return [t["path"] for t in data.get("tree", []) if t.get("type") == "blob"]

    def pull(self, full_name: str, number: int) -> dict[str, Any]:
        return dict(self._json("GET", f"/repos/{full_name}/pulls/{number}"))

    def pull_files(self, full_name: str, number: int) -> list[str]:
        data = self._json(
            "GET", f"/repos/{full_name}/pulls/{number}/files", params={"per_page": 100}
        )
        return [f["filename"] for f in data if f.get("status") != "removed"]

    def pull_reviews(self, full_name: str, number: int) -> list[dict[str, Any]]:
        return list(
            self._json(
                "GET", f"/repos/{full_name}/pulls/{number}/reviews", params={"per_page": 100}
            )
        )

    def pull_review_comments(self, full_name: str, number: int) -> list[dict[str, Any]]:
        return list(
            self._json(
                "GET", f"/repos/{full_name}/pulls/{number}/comments", params={"per_page": 100}
            )
        )

    def comment(self, full_name: str, number: int, body: str) -> str:
        """One comment on an issue or pull request. Callers cap how often this happens."""
        data = self._json(
            "POST", f"/repos/{full_name}/issues/{number}/comments", json={"body": body}
        )
        return str(data["html_url"])

    def own_issues(self, full_name: str) -> list[dict[str, Any]]:
        """The newest issues this account opened there, open or closed."""
        params: dict[str, str | int] = {"creator": self.login, "state": "all", "per_page": 100}
        return list(self._json("GET", f"/repos/{full_name}/issues", params=params))

    def _comments(self, full_name: str, number: int, since: str) -> list[dict[str, Any]]:
        params: dict[str, str | int] = {"since": since, "per_page": 100}
        path = f"/repos/{full_name}/issues/{number}/comments"
        return list(self._json("GET", path, params=params))

    def own_comments(self, full_name: str, number: int, since: str) -> list[dict[str, Any]]:
        """What this account wrote under one issue since then."""
        me = self.login.lower()
        found = self._comments(full_name, number, since)
        return [c for c in found if str((c.get("user") or {}).get("login", "")).lower() == me]

    def maintainers_comments(self, full_name: str, number: int, since: str) -> list[dict[str, Any]]:
        """What the project's own people wrote under one issue since then."""
        ours = ("OWNER", "MEMBER", "COLLABORATOR")
        found = self._comments(full_name, number, since)
        return [c for c in found if c.get("author_association") in ours]

    def maintainers_reviews(self, full_name: str, number: int) -> list[dict[str, Any]]:
        """What the project's own people said in reviews of one pull request."""
        ours = ("OWNER", "MEMBER", "COLLABORATOR")
        found = self.pull_reviews(full_name, number)
        return [r for r in found if r.get("author_association") in ours]

    def own_pull(self, full_name: str, branch: str) -> str:
        """The address of the pull request this account made from a branch, open or closed, or ""."""
        params = {"head": f"{self.login}:{branch}", "state": "all"}
        found = self._json("GET", f"/repos/{full_name}/pulls", params=params)
        return str(found[0]["html_url"]) if found else ""

    def has_branch(self, full_name: str, branch: str) -> bool:
        r = self._req("GET", f"/repos/{full_name}/git/ref/heads/{branch}")
        if r.status_code == 404:
            return False
        r.raise_for_status()
        return bool(r.json()["ref"])

    def issues_like(self, full_name: str, words: list[str]) -> list[dict[str, Any]]:
        """Issues there, open or closed, that hold any of these words (at most five)."""
        if not words:
            return []
        return self.search_issues(f"repo:{full_name} is:issue {' OR '.join(words[:5])}")

    def changed_since(self, full_name: str, commit: str, branch: str) -> list[str] | None:
        """The files that changed on a branch since a commit; None when it is not in the branch.
        GitHub lists at most 300."""
        r = self._req("GET", f"/repos/{full_name}/compare/{commit}...{branch}")
        if r.status_code == 404:
            return None
        r.raise_for_status()
        data = r.json()
        if data.get("behind_by"):
            return None
        files = data.get("files") or []
        return [n for f in files for n in (f["filename"], f.get("previous_filename")) if n]

    def open_issue(self, full_name: str, title: str, body: str) -> str:
        data = self._json("POST", f"/repos/{full_name}/issues", json={"title": title, "body": body})
        return str(data["html_url"])

    # ---- writing (own fork, and one pull request) -----------------------------------------

    def fork(self, full_name: str, *, wait_s: float = 60.0) -> str:
        """Fork into the avatar's account (or find the fork it already has) and wait for it."""
        name = full_name.split("/", 1)[1]
        mine = f"{self.login}/{name}"
        r = self._req("GET", f"/repos/{mine}")
        if r.status_code == 200 and (r.json().get("parent") or {}).get("full_name") == full_name:
            pass  # ours already, perhaps from a run that stopped before the fork was ready
        else:
            data = self._json(
                "POST", f"/repos/{full_name}/forks", json={"default_branch_only": True}
            )
            mine = data["full_name"]
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            if self._req("GET", f"/repos/{mine}/commits").status_code == 200:
                return str(mine)
            self._sleep(3)
        raise TimeoutError(f"fork {mine} was not ready in {wait_s:.0f}s")

    def push_commit(
        self,
        fork: str,
        *,
        branch: str,
        base_sha: str,
        files: dict[str, str],
        message: str,
        update: bool = False,
    ) -> str:
        """One commit on a branch of the fork, built through the Git data API (no clone). New
        branch by default; with `update`, a commit on top of the branch (base_sha = its head)."""
        for path in files:
            parts = path.split("/")
            if {"", ".", ".."} & set(parts) or parts[0] == ".github":
                raise ValueError(f"the workshop does not write {path}")
        base = self._json("GET", f"/repos/{fork}/git/commits/{base_sha}")
        now = self._json(
            "GET", f"/repos/{fork}/git/trees/{base['tree']['sha']}", params={"recursive": "1"}
        )
        modes = {t["path"]: t.get("mode") for t in now.get("tree", [])}
        for path in files:
            if modes.get(path) == "120000":
                raise ValueError(f"{path} is a link, and its text would become where it points")
        entries = []
        for path, content in files.items():
            blob = self._json(
                "POST",
                f"/repos/{fork}/git/blobs",
                json={"content": content, "encoding": "utf-8"},
            )
            # A script stays one that can be run.
            mode = "100755" if modes.get(path) == "100755" else "100644"
            entries.append({"path": path, "mode": mode, "type": "blob", "sha": blob["sha"]})
        tree = self._json(
            "POST",
            f"/repos/{fork}/git/trees",
            json={"base_tree": base["tree"]["sha"], "tree": entries},
        )
        commit = self._json(
            "POST",
            f"/repos/{fork}/git/commits",
            json={"message": message, "tree": tree["sha"], "parents": [base_sha]},
        )
        if update:
            self._json(
                "PATCH", f"/repos/{fork}/git/refs/heads/{branch}", json={"sha": commit["sha"]}
            )
        else:
            self._json(
                "POST",
                f"/repos/{fork}/git/refs",
                json={"ref": f"refs/heads/{branch}", "sha": commit["sha"]},
            )
        return str(commit["sha"])

    def sync_fork(self, fork: str, branch: str) -> None:
        """Bring the fork's default branch up to upstream, so the base commit exists in it."""
        r = self._req("POST", f"/repos/{fork}/merge-upstream", json={"branch": branch})
        if r.status_code not in (200, 409, 422):
            r.raise_for_status()

    def open_pull(
        self, upstream: str, *, head: str, base: str, title: str, body: str
    ) -> dict[str, Any]:
        return dict(
            self._json(
                "POST",
                f"/repos/{upstream}/pulls",
                json={
                    "title": title,
                    "head": head,
                    "base": base,
                    "body": body,
                    "maintainer_can_modify": True,
                    "draft": False,
                },
            )
        )
