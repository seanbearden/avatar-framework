"""gitleaks as a second, independent scanner over the public copy (docs/public-layer.md).

Our own leak check knows the owner's private terms; gitleaks (https://github.com/gitleaks/gitleaks,
MIT) knows several hundred secret formats that a small regex list will miss. A finding from either
one blocks. This module only adds findings: it can never clear one of ours.

The tree being scanned is not trusted to configure the scanner that checks it:

* gitleaks' built-in rules only. `--config` would otherwise fall back to a `.gitleaks.toml` in the
  scanned directory, and the environment variables GITLEAKS_CONFIG / GITLEAKS_CONFIG_TOML are
  removed before it runs.
* `gitleaks:allow` comments are ignored (`--ignore-gitleaks-allow`), and the ignore file is read
  from an empty directory, so no file in the tree can silence a finding.
* A `.gitleaks.toml` or `.gitleaksignore` in the tree is a finding by itself.

Findings carry the rule, the file and the line, never the matched text (`--redact` as well, so
gitleaks' own output holds none either). Files under `.git/` are skipped: the publisher scans a
work tree that has one, and git's objects are not part of what is committed.

`mode` decides what happens when the binary is missing: "required" (CI) turns that into a
finding, so a runner without gitleaks blocks instead of quietly scanning less; "if-present"
(laptops, tests) skips it; "off" never runs it.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from public_layer.leakcheck import Finding

Mode = Literal["required", "if-present", "off"]
CONTROL_FILES = (".gitleaks.toml", ".gitleaksignore")
Runner = Callable[[list[str], dict[str, str]], subprocess.CompletedProcess[str]]


def _run(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, env=env, capture_output=True, text=True, timeout=600, check=False)


def binary() -> str | None:
    return os.environ.get("GITLEAKS_BIN") or shutil.which("gitleaks")


def scan(root: Path, mode: Mode = "if-present", *, run: Runner = _run) -> list[Finding]:
    if mode == "off":
        return []
    root = root.resolve()
    found = [
        Finding(p.relative_to(root).as_posix(), 0, "gitleaks:control-file")
        for name in CONTROL_FILES
        for p in root.rglob(name)
        if ".git" not in p.relative_to(root).parts
    ]
    exe = binary()
    if exe is None:
        return found + ([Finding(".", 0, "gitleaks:missing")] if mode == "required" else [])

    env = {k: v for k, v in os.environ.items() if not k.startswith("GITLEAKS_")}
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "report.json"
        empty = Path(tmp) / "ignore"
        empty.mkdir()
        proc = run(
            [
                exe,
                "dir",
                str(root),
                "--no-banner",
                "--no-color",
                "--redact",
                "--ignore-gitleaks-allow",
                "--gitleaks-ignore-path",
                str(empty),
                "--report-format",
                "json",
                "--report-path",
                str(report),
                "--exit-code",
                "0",
                "--log-level",
                "error",
            ],
            env,
        )
        if proc.returncode != 0 or not report.exists():
            return found + [Finding(".", 0, "gitleaks:failed")]
        try:
            items = json.loads(report.read_text(encoding="utf-8") or "[]")
        except json.JSONDecodeError:
            return found + [Finding(".", 0, "gitleaks:failed")]

    for item in items:
        path = Path(str(item.get("File", "")))
        try:
            rel = (path if path.is_absolute() else root / path).resolve().relative_to(root)
        except ValueError:
            rel = Path(path.name)
        if ".git" in rel.parts:
            continue
        found.append(
            Finding(
                rel.as_posix(), int(item.get("StartLine") or 0), f"gitleaks:{item.get('RuleID')}"
            )
        )
    return found
