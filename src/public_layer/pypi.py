"""The public copy as a package on PyPI: what differs from the copy, and whether it is new.

`prepare` takes a finished, clean export, gives it a version and README links that work outside
GitHub, and builds it. If its contents are those of the newest release, nothing is left to upload.
The upload itself is one step in .github/workflows/pypi.yml, which runs none of this code.
"""

from __future__ import annotations

import io
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from datetime import date
from pathlib import Path
from typing import Any

import httpx

from .leakcheck import Checker, Finding

API = "https://pypi.org/pypi/{name}/json"
_VERSION = re.compile(r'^version = "[^"]*"$', re.M)
_RELATIVE = re.compile(r"\]\((?!https?://|#|mailto:)([^)\s]+)\)")


def next_version(day: date, taken: set[str]) -> str:
    """The date, as PyPI writes it (2026.12.5), with a count if that day has a release already."""
    base = f"{day.year}.{day.month}.{day.day}"
    versions = [base, *(f"{base}.{n}" for n in range(1, 100))]
    return next(v for v in versions if v not in taken)


def stamp(tree: Path, repo: str, branch: str, version: str) -> None:
    """Write the version, and make the README's relative links work outside GitHub."""
    project = tree / "pyproject.toml"
    text, n = _VERSION.subn(f'version = "{version}"', project.read_text(encoding="utf-8"))
    if n != 1:
        raise ValueError("pyproject.toml has no single version line")
    source = f"https://github.com/{repo}"
    urls = f'[project.urls]\nSource = "{source}"\n\n[build-system]'
    project.write_text(text.replace("[build-system]", urls, 1), encoding="utf-8")

    def absolute(match: re.Match[str]) -> str:
        target = match[1]
        url = source if target in {".", "./"} else f"{source}/blob/{branch}/{target}"
        return f"]({url})"

    readme = tree / "README.md"
    readme.write_text(
        _RELATIVE.sub(absolute, readme.read_text(encoding="utf-8")),
        encoding="utf-8",
    )


def contents(wheel: bytes) -> dict[str, bytes]:
    """What a wheel installs and says about itself, apart from its version."""
    out = {}
    with zipfile.ZipFile(io.BytesIO(wheel)) as z:
        for name in z.namelist():
            folder, _, rest = name.partition("/")
            if not folder.endswith(".dist-info"):
                out[name] = z.read(name)
            elif rest == "METADATA":
                out[rest] = re.sub(rb"(?m)^Version: .*$", b"", z.read(name), count=1)
            elif rest == "entry_points.txt":
                out[rest] = z.read(name)
    return out


def leaks(dist: Path, checker: Checker, repo: str) -> list[Finding]:
    """Anything private in the files as they would be uploaded, each opened and read again: the
    build writes some of its own. The address of the public repository is the one name allowed."""
    members: dict[str, bytes] = {}
    for path in sorted(dist.iterdir()):
        if path.suffix == ".whl":
            with zipfile.ZipFile(path) as z:
                members |= {n: z.read(n) for n in z.namelist() if not n.endswith("/")}
        else:
            with tarfile.open(path) as t:
                members |= {m.name: f.read() for m in t if (f := t.extractfile(m)) is not None}
    found: list[Finding] = []
    for name, data in members.items():
        try:
            text = data.decode("utf-8").replace(f"https://github.com/{repo}", "")
        except UnicodeDecodeError:
            found.append(Finding(name, 0, "not-text"))
            continue
        found += checker.scan_text(name, text)
    return found


def newest(name: str, client: httpx.Client) -> tuple[bytes | None, set[str]]:
    """The wheel of the newest release and every version there is; (None, none) before the first."""
    answer = client.get(API.format(name=name))
    if answer.status_code == 404:
        return None, set()
    answer.raise_for_status()
    data: dict[str, Any] = answer.json()
    wheels = [f["url"] for f in data["urls"] if f["packagetype"] == "bdist_wheel"]
    if not wheels:
        return None, set(data["releases"])
    return client.get(wheels[0]).raise_for_status().content, set(data["releases"])


def prepare(
    tree: Path,
    dist: Path,
    *,
    repo: str,
    branch: str,
    day: date,
    client: httpx.Client,
    checker: Checker,
) -> str:
    """Build the package into `dist`, or leave it empty if this is what PyPI already has."""
    old, taken = newest(repo.split("/")[1], client)
    version = next_version(day, taken)
    stamp(tree, repo, branch, version)
    # With the build tools already here (requirements/ci.lock), not ones fetched for the occasion.
    subprocess.run(
        [sys.executable, "-m", "build", "--no-isolation", "--outdir", str(dist), str(tree)],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    if found := leaks(dist, checker, repo):
        shutil.rmtree(dist)
        raise ValueError(
            "nothing to upload: " + ", ".join(f"{f.path}:{f.line} {f.rule}" for f in found)
        )
    built = next(dist.glob("*.whl")).read_bytes()
    if old is not None and contents(old) == contents(built):
        shutil.rmtree(dist)
        return "unchanged: PyPI has this already"
    return f"built {version}"
