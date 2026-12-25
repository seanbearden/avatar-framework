"""Everything the public repository has ever shown, checked by today's rules and private terms.

The gate checks a copy before it is published. A term added later, or a rule written after a leak
was understood, says nothing about what is already out there, so this reads every version of every
file in the public history, and every commit message. It changes nothing: a finding is for a person,
who can take the text out of the history or accept that version in the config, with the reason.
"""

from __future__ import annotations

import io
import subprocess
import tempfile
from collections.abc import Collection, Iterator
from pathlib import Path

from .leakcheck import Checker, Finding


def _git(repo: Path, *args: str, stdin: bytes | None = None) -> bytes:
    done = subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, input=stdin
    )
    return done.stdout


def _objects(repo: Path) -> Iterator[tuple[str, str, bytes]]:
    """(id, path, content) of every version of every file, read in one call of git."""
    listed = [
        line.partition(" ")[::2]
        for line in _git(repo, "rev-list", "--all", "--objects").decode().splitlines()
    ]
    paths = {sha: path for sha, path in listed if path}
    out = io.BytesIO(_git(repo, "cat-file", "--batch", stdin="\n".join(paths).encode()))
    while header := out.readline():
        sha, kind, size = header.decode().split()
        data = out.read(int(size))
        out.read(1)  # the line break after it
        if kind == "blob":
            yield sha, paths[sha], data


def scan(
    url: str, checker: Checker, *, accepted: Collection[str] = (), author: str = ""
) -> tuple[int, list[Finding]]:
    """How many file versions and messages were read, and what was found. A finding's path is
    the file's, with the version it is in: `src/a.py@1a2b3c4d5e6f`. `author` ("name <address>")
    is who is meant to be on the commits; anyone else is checked like text."""
    found: list[Finding] = []
    count = 0
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "public.git"
        subprocess.run(
            ["git", "clone", "-q", "--bare", url, str(repo)], check=True, capture_output=True
        )
        log = _git(repo, "log", "--all", "-z", "--format=%H%n%an <%ae>%n%cn <%ce>%n%B").decode()
        for entry in filter(None, log.split("\0")):
            sha, *lines = entry.split("\n")
            text = "\n".join("" if line == author else line for line in lines)
            found += checker.scan_text(f"commit@{sha[:12]}", text)
            count += 1
        for sha, path, data in _objects(repo):
            count += 1
            if sha[:12] in accepted:
                continue
            where = f"{path}@{sha[:12]}"
            try:
                found += checker.scan_text(where, data.decode("utf-8"))
            except UnicodeDecodeError:
                found.append(Finding(where, 0, "not-text"))
    return count, found
