"""The example works as the README says, offline and without a key."""

from __future__ import annotations

import importlib
import importlib.util
import re
import socket
from pathlib import Path
from types import ModuleType

import pytest

from research_scout.fence import signals
from research_scout.library import Library

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise OSError("no network in tests")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    for key in ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def quickstart() -> ModuleType:
    spec = importlib.util.spec_from_file_location("quickstart", ROOT / "examples/quickstart.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_readme_shows_what_the_example_prints(
    quickstart: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    assert quickstart.main([]) == 0
    shown = re.search(r"```text\n(.*?)```", (ROOT / "README.md").read_text(encoding="utf-8"), re.S)
    assert shown and shown.group(1).strip() == capsys.readouterr().out.strip()


def test_the_library_is_kept_and_a_second_run_adds_nothing(
    quickstart: ModuleType, tmp_path: Path
) -> None:
    db = tmp_path / "scout.sqlite"
    for _ in range(2):
        quickstart.main(["--db", str(db)])
    library = Library(db)
    stats = library.stats()
    assert stats["items"] == 5 and stats["runs"] == 2
    assert (
        library.db.execute("SELECT COUNT(*) FROM judgements WHERE judge='vet'").fetchone()[0] == 2
    )


def test_live_without_a_network_reports_each_source_and_still_ends(
    quickstart: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("time.sleep", lambda _: None)
    monkeypatch.setattr(quickstart, "ArxivSource", lambda: quickstart_arxiv(quickstart))
    assert quickstart.main(["--live"]) == 0
    out = capsys.readouterr().out
    assert "arxiv failed, the run went on" in out and "hackernews failed" in out


def quickstart_arxiv(quickstart: ModuleType) -> object:
    from research_scout.sources.arxiv import ArxivSource

    return ArxivSource(sleep=lambda _: None)


def test_a_paid_model_without_live_is_an_error(quickstart: ModuleType) -> None:
    with pytest.raises(SystemExit):
        quickstart.main(["--model", "claude-haiku-5-5"])


def test_the_sample_has_an_item_that_tries_to_leave_its_fence(quickstart: ModuleType) -> None:
    found = [s for w in quickstart.SAMPLE["works"] for s in signals(w["abstract"])]
    assert "tries to close or open a prompt fence" in found


def test_every_module_imports_with_the_declared_dependencies() -> None:
    names = [
        ".".join(p.relative_to(ROOT / "src").with_suffix("").parts).removesuffix(".__init__")
        for p in sorted((ROOT / "src").rglob("*.py"))
    ]
    assert len(names) > 20
    for name in names:
        importlib.import_module(name)
