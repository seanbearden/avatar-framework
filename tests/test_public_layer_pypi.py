"""The public copy as a package (public_layer/pypi.py), without PyPI."""

from __future__ import annotations

import io
import zipfile
from datetime import date
from pathlib import Path

import httpx
import pytest

pytest.importorskip("build")

from public_layer import pypi
from public_layer.leakcheck import Checker

DAY = date(2026, 12, 5)
README = "Source: https://github.com/someone/thing"


def tree(root: Path, code: str = "x = 1\n") -> Path:
    (root / "src/pkg").mkdir(parents=True)
    (root / "src/pkg/__init__.py").write_text(code)
    (root / "README.md").write_text("[a](docs/a.md) [b](https://example.com/b) [c](#top)\n")
    (root / "pyproject.toml").write_text(
        '[project]\nname = "thing"\nversion = "0.1.0"\nreadme = "README.md"\n'
        '[build-system]\nrequires = ["setuptools"]\nbuild-backend = "setuptools.build_meta"\n'
    )
    return root


def wheel(version: str, code: str = "x = 1\n", readme: str = "hello") -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("pkg/__init__.py", code)
        z.writestr(f"thing-{version}.dist-info/METADATA", f"Name: thing\nVersion: {version}\n\n{readme}")  # fmt: skip
        z.writestr(f"thing-{version}.dist-info/RECORD", version)
    return out.getvalue()


def client(old: bytes | None) -> httpx.Client:
    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(".whl"):
            return httpx.Response(200, content=old)
        if old is None:
            return httpx.Response(404)
        url = {"packagetype": "bdist_wheel", "url": "https://files.example.com/thing.whl"}
        return httpx.Response(200, json={"urls": [url], "releases": {"2026.12.5": []}})

    return httpx.Client(transport=httpx.MockTransport(answer))


def test_the_version_is_the_date_and_counts_on_within_a_day() -> None:
    assert pypi.next_version(DAY, set()) == "2026.12.5"
    assert pypi.next_version(DAY, {"2026.12.5", "2026.12.5.1"}) == "2026.12.5.2"


def test_the_stamp_sets_the_version_and_makes_links_work_outside_github(tmp_path: Path) -> None:
    pypi.stamp(tree(tmp_path), "someone/thing", "main", "2026.12.5")
    assert 'version = "2026.12.5"' in (tmp_path / "pyproject.toml").read_text()
    assert (
        'Source = "https://github.com/someone/thing"' in (tmp_path / "pyproject.toml").read_text()
    )
    assert (tmp_path / "README.md").read_text() == (
        "[a](https://github.com/someone/thing/blob/main/docs/a.md) "
        "[b](https://example.com/b) [c](#top)\n"
    )


def test_a_new_version_number_alone_is_no_change() -> None:
    same = pypi.contents(wheel("1"))
    assert same == pypi.contents(wheel("2"))
    assert same != pypi.contents(wheel("2", code="x = 2\n"))
    assert same != pypi.contents(wheel("2", readme="other"))


def test_a_copy_is_built_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_build(args: list[str], **_: object) -> None:
        dist = Path(args[args.index("--outdir") + 1])
        dist.mkdir()
        code = "town = 'Springfield'\n" if "leaky" in str(dist) else "x = 1\n"
        (dist / "thing.whl").write_bytes(wheel("new", code=code, readme=README))

    monkeypatch.setattr(pypi.subprocess, "run", fake_build)

    def go(name: str, old: bytes | None) -> str:
        with client(old) as c:
            return pypi.prepare(
                tree(tmp_path / name),
                tmp_path / f"{name}-dist",
                repo="someone/thing",
                branch="main",
                day=DAY,
                client=c,
                checker=Checker(["Springfield", "someone"]),
            )

    assert go("first", None) == "built 2026.12.5"
    assert (tmp_path / "first-dist/thing.whl").exists()
    assert go("changed", wheel("old", code="x = 0\n", readme=README)) == "built 2026.12.5.1"
    assert go("same", wheel("old", readme=README)).startswith("unchanged")
    assert not (tmp_path / "same-dist").exists()
    with pytest.raises(ValueError, match="private-term") as refused:
        go("leaky", None)
    assert "Springfield" not in str(refused.value)
    assert not (tmp_path / "leaky-dist").exists()  # so there is nothing to upload
