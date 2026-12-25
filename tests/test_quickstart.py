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


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / f"examples/{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def quickstart() -> ModuleType:
    return load("quickstart")


def shown(example: str) -> str:
    """The output the README gives for an example."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    found = re.search(rf"<!-- output of {re.escape(example)};.*?```text\n(.*?)```", text, re.S)
    assert found
    return found.group(1).strip()


def test_the_readme_shows_what_the_example_prints(
    quickstart: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    assert quickstart.main() == 0
    assert shown("examples/quickstart.py") == capsys.readouterr().out.strip()


def test_the_readme_shows_what_the_guarded_agent_prints(capsys: pytest.CaptureFixture[str]) -> None:
    assert load("guarded_agent").main() == 0
    assert shown("examples/guarded_agent.py") == capsys.readouterr().out.strip()


def test_the_library_is_kept_and_a_second_run_adds_nothing(
    quickstart: ModuleType, tmp_path: Path
) -> None:
    db = tmp_path / "scout.sqlite"
    for _ in range(2):
        quickstart.main(str(db))
    library = Library(db)
    stats = library.stats()
    assert stats["items"] == 5 and stats["runs"] == 2
    assert (
        library.db.execute("SELECT COUNT(*) FROM judgements WHERE judge='vet'").fetchone()[0] == 2
    )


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
