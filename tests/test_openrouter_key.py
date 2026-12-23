"""scripts/openrouter_key.py: the key is saved once, privately, and never printed."""

from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import urllib.error
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "openrouter_key.py"


@pytest.fixture
def script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    spec = importlib.util.spec_from_file_location("openrouter_key", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "VERIFIER", tmp_path / ".openrouter-pkce")
    return module


def test_finish_replaces_the_old_key_and_prints_nothing_secret(
    script: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "Dockerfile").touch()
    (tmp_path / ".env").write_text("A=1\nOPENROUTER_API_KEY=old\nOPENROUTER_API_KEY=older\nB=2")
    script.start()
    verifier = script.VERIFIER.read_text()
    assert script.VERIFIER.stat().st_mode & 0o777 == 0o600

    def exchange(request: Any, timeout: float) -> io.BytesIO:
        assert json.loads(request.data)["code_verifier"] == verifier
        return io.BytesIO(b'{"key": "new-key"}')

    monkeypatch.setattr(script.urllib.request, "urlopen", exchange)
    script.finish("code")
    env = tmp_path / ".env"
    assert env.read_text() == "A=1\nOPENROUTER_API_KEY=new-key\nB=2\n"
    assert env.stat().st_mode & 0o777 == 0o600
    assert not script.VERIFIER.exists()
    assert ".env" in (tmp_path / ".gitignore").read_text().splitlines()
    assert ".env" in (tmp_path / ".dockerignore").read_text().splitlines()
    printed = capsys.readouterr().out
    assert "new-key" not in printed and verifier not in printed


def test_a_tracked_env_file_is_never_used(
    script: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text("A=1\n")
    subprocess.run(["git", "add", ".env"], cwd=tmp_path, check=True)
    script.start()
    monkeypatch.setattr(
        script.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(b'{"key": "new-key"}')
    )
    script.finish("code")
    assert (tmp_path / ".env").read_text() == "A=1\n"
    assert (tmp_path / ".env.local").read_text() == "OPENROUTER_API_KEY=new-key\n"


def test_a_refused_code_saves_nothing(
    script: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(request: Any, timeout: float) -> None:
        raise urllib.error.HTTPError(request.full_url, 403, "no", {}, io.BytesIO())  # type: ignore[arg-type]

    script.start()
    monkeypatch.setattr(script.urllib.request, "urlopen", refuse)
    with pytest.raises(SystemExit, match="invalid, expired or already used"):
        script.finish("code")
    assert not (tmp_path / ".env").exists()
