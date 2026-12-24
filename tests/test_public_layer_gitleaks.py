"""gitleaks as the public layer's second scanner (src/public_layer/gitleaks.py).

The binary is faked except in the last test, which runs the real one when it is installed."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from public_layer import export, gitleaks
from public_layer.export import Destination, LayerConfig
from public_layer.leakcheck import Checker, Finding

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github/workflows/public-layer.yml"


class FakeGitleaks:
    """Records the call and writes the report gitleaks would have written."""

    def __init__(self, items: list[dict[str, object]], returncode: int = 0) -> None:
        self.items = items
        self.returncode = returncode
        self.args: list[str] = []
        self.env: dict[str, str] = {}

    def __call__(self, args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        self.args, self.env = args, env
        if self.returncode == 0:
            report = Path(args[args.index("--report-path") + 1])
            report.write_text(json.dumps(self.items), encoding="utf-8")
        return subprocess.CompletedProcess(args, self.returncode, "", "")


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    root = tmp_path / "tree"
    (root / "src").mkdir(parents=True)
    (root / "src" / "a.py").write_text("X = 1\n", encoding="utf-8")
    return root


@pytest.fixture
def have_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITLEAKS_BIN", "/opt/fake/gitleaks")


def test_findings_name_rule_file_and_line_only(tree: Path, have_binary: None) -> None:
    fake = FakeGitleaks(
        [
            {
                "RuleID": "aws-access-token",
                "File": str(tree / "src" / "a.py"),
                "StartLine": 7,
                "Secret": "REDACTED",
                "Match": "REDACTED",
            }
        ]
    )
    assert gitleaks.scan(tree, "required", run=fake) == [
        Finding("src/a.py", 7, "gitleaks:aws-access-token")
    ]


def test_the_tree_cannot_configure_or_silence_its_own_scanner(
    tree: Path, have_binary: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITLEAKS_CONFIG_TOML", "[allowlist]\npaths = ['.*']\n")
    (tree / ".gitleaks.toml").write_text("[allowlist]\n", encoding="utf-8")
    (tree / "src" / ".gitleaksignore").write_text("x\n", encoding="utf-8")
    fake = FakeGitleaks([])
    found = gitleaks.scan(tree, "required", run=fake)
    assert {(f.path, f.rule) for f in found} == {
        (".gitleaks.toml", "gitleaks:control-file"),
        ("src/.gitleaksignore", "gitleaks:control-file"),
    }
    assert "--ignore-gitleaks-allow" in fake.args and "--redact" in fake.args
    assert "--config" not in fake.args
    ignore_dir = Path(fake.args[fake.args.index("--gitleaks-ignore-path") + 1])
    assert ignore_dir != tree and not ignore_dir.is_relative_to(tree)
    assert not any(k.startswith("GITLEAKS_") for k in fake.env)


def test_git_internals_are_skipped(tree: Path, have_binary: None) -> None:
    fake = FakeGitleaks(
        [{"RuleID": "generic-api-key", "File": str(tree / ".git/config"), "StartLine": 2}]
    )
    assert gitleaks.scan(tree, "required", run=fake) == []


def test_a_failed_run_blocks(tree: Path, have_binary: None) -> None:
    assert gitleaks.scan(tree, "if-present", run=FakeGitleaks([], returncode=2)) == [
        Finding(".", 0, "gitleaks:failed")
    ]


def test_missing_binary_blocks_only_when_required(
    tree: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GITLEAKS_BIN", raising=False)
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert gitleaks.scan(tree, "required") == [Finding(".", 0, "gitleaks:missing")]
    assert gitleaks.scan(tree, "if-present") == []
    assert gitleaks.scan(tree, "off") == []


def test_its_findings_reach_every_tree_scan(tree: Path) -> None:
    extra = [Finding("src/a.py", 1, "gitleaks:x")]
    assert Checker(second=lambda _root: extra).scan_tree(tree) == extra
    assert Checker().scan_tree(tree) == []


def _cfg(mode: str) -> LayerConfig:
    return LayerConfig.model_validate(
        {
            "destination": Destination(
                repo="bot/f", author_name="bot", author_email="b@example.com"
            ),
            "include": ["src/**/*.py"],
            "gitleaks": mode,
        }
    )


@pytest.mark.parametrize(
    ("configured", "env", "mode"),
    [
        ("if-present", "", "if-present"),
        ("if-present", "required", "required"),
        ("off", "if-present", "if-present"),
        ("required", "off", "required"),  # the environment can tighten, never loosen
        ("required", "if-present", "required"),
        ("if-present", "off", "if-present"),
    ],
)
def test_the_environment_only_tightens_the_mode(configured: str, env: str, mode: str) -> None:
    assert export.gitleaks_mode(_cfg(configured), {"PUBLIC_LAYER_GITLEAKS": env}) == mode


@pytest.mark.skipif(not WORKFLOW.exists(), reason="reads a workflow, which is private")
def test_the_workflow_requires_gitleaks_wherever_it_builds_or_publishes() -> None:
    wf = yaml.safe_load(WORKFLOW.read_text())
    for name in ("check", "publish"):
        steps = wf["jobs"][name]["steps"]
        names = [s.get("name", "") for s in steps]
        install = names.index("Install gitleaks (second scanner)")
        scanning = [
            i for i, s in enumerate(steps) if "public_layer.cli export" in str(s.get("run", ""))
        ]
        assert scanning and all(i > install for i in scanning)
        assert all(steps[i]["env"]["PUBLIC_LAYER_GITLEAKS"] == "required" for i in scanning)
        assert "gitleaks/v8@v8." in steps[install]["run"]  # a pinned version


@pytest.mark.skipif(gitleaks.binary() is None, reason="gitleaks is not installed")
def test_the_real_binary_finds_a_planted_key(tree: Path) -> None:
    key = "AKIA" + "QYLPMN5HHHFPZAM2"
    (tree / "src" / "b.py").write_text(f'K = "{key}"\n', encoding="utf-8")
    found = gitleaks.scan(tree, "required")
    assert Finding("src/b.py", 1, "gitleaks:aws-access-token") in found
    assert all(key not in f.rule and key not in f.path for f in found)
