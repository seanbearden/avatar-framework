"""The guide's Python runs as written, and every link between the documents leads somewhere."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_the_guides_code_runs_in_order(capsys: pytest.CaptureFixture[str]) -> None:
    text = (ROOT / "docs/guide.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, re.S)
    assert len(blocks) >= 6
    names: dict[str, object] = {"__name__": "guide"}
    for block in blocks:
        exec(block, names)  # noqa: S102 - our own document
    assert "A tide gauge you can build" in capsys.readouterr().out


@pytest.mark.parametrize(
    "name", ["README.md", "docs/guide.md", "docs/lemonade.md", "docs/modules.md"]
)
def test_links_lead_to_files_that_were_published(name: str) -> None:
    page = ROOT / name
    links = re.findall(r"\]\((?!https?://)([^)#]+)", page.read_text(encoding="utf-8"))
    assert links
    assert [link for link in links if not (page.parent / link).exists()] == []


def test_the_readme_names_only_files_that_were_published() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    paths = re.findall(r"`((?:src|examples|tests)/[\w./-]+)`", text)
    assert paths
    assert [p for p in paths if not (ROOT / p).exists()] == []
