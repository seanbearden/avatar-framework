"""Build the public copy of the framework into a directory, and say what was left out and why.

    build(root, out, cfg) -> Report

Fail-closed at two levels. A candidate file with any finding is left out (dropping is always
safe). Then the finished tree is scanned again as a whole, generated files included; a single
finding there marks the report blocked, and nothing may be published from it.
"""

from __future__ import annotations

import ast
import fnmatch
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from public_layer import gitleaks
from public_layer.leakcheck import Checker, Finding, harvest_config, harvest_env, walk

CONFIG = "config/public_layer.yaml"


class Destination(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repo: str = Field(pattern=r"^[A-Za-z0-9-]+/[A-Za-z0-9._-]+$")
    branch: str = "main"
    description: str = ""
    license: str = "MIT"
    author_name: str
    author_email: str


class LayerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    publish: bool = False
    destination: Destination
    include: list[str]
    exclude: list[str] = []
    required: list[str] = []
    rewrites: dict[str, str] = {}
    terms: list[str] = []
    harvest: list[str] = []
    harvest_skip: list[str] = []
    term_env: list[str] = []
    allow: list[str] = []
    # The second scanner (gitleaks.py). PUBLIC_LAYER_GITLEAKS=required can tighten this at run
    # time (the workflow sets it); nothing can loosen it.
    gitleaks: Literal["required", "if-present", "off"] = "if-present"


def load_config(path: Path) -> LayerConfig:
    return LayerConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


@dataclass
class Report:
    kept: list[str] = field(default_factory=list)
    dropped: dict[str, list[str]] = field(default_factory=dict)  # path -> reasons
    gate: list[Finding] = field(default_factory=list)  # findings in the finished tree
    missing_required: list[str] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return bool(self.gate or self.missing_required)

    def as_dict(self) -> dict[str, Any]:
        return {
            "blocked": self.blocked,
            "kept": self.kept,
            "dropped": self.dropped,
            "gate": [f.as_dict() for f in self.gate],
            "missing_required": self.missing_required,
        }

    def summary(self) -> str:
        lines = [
            f"public layer: {len(self.kept)} files kept, {len(self.dropped)} left out, "
            + ("BLOCKED" if self.blocked else "clean")
        ]
        for f in self.gate:
            lines.append(f"  gate: {f.path}:{f.line} {f.rule}")
        for p in self.missing_required:
            lines.append(f"  required file left out: {p} ({', '.join(self.dropped.get(p, []))})")
        return "\n".join(lines)


def _match(rel: str, globs: list[str]) -> bool:
    """fnmatch globs where `**/` may also match nothing (so `src/**/*.py` takes `src/a.py`)."""
    return any(
        fnmatch.fnmatchcase(rel, g) or fnmatch.fnmatchcase(rel, g.replace("**/", "")) for g in globs
    )


def candidates(root: Path, cfg: LayerConfig) -> list[str]:
    out: list[str] = []
    for path in walk(root):
        rel = path.relative_to(root).as_posix()
        if "__pycache__" in rel or rel.endswith(".pyc"):
            continue
        if _match(rel, cfg.include) and not _match(rel, cfg.exclude) and rel != CONFIG:
            out.append(rel)
    return out


def rewrite(text: str, rewrites: dict[str, str]) -> str:
    for old in sorted(rewrites, key=len, reverse=True):
        text = text.replace(old, rewrites[old])
    return text


def checker_for(root: Path, cfg: LayerConfig, env: dict[str, str] | None = None) -> Checker:
    sources = sorted(
        {
            p
            for g in cfg.harvest
            for p in root.glob(g)
            if p.is_file()
            and p.relative_to(root).as_posix() != CONFIG
            and not _match(p.relative_to(root).as_posix(), cfg.harvest_skip)
        }
    )
    terms = set(cfg.terms) | harvest_config(sources) | harvest_env(cfg.term_env, env)
    mode = gitleaks_mode(cfg, env)
    return Checker(terms, allow=cfg.allow, second=lambda tree: gitleaks.scan(tree, mode))


def gitleaks_mode(cfg: LayerConfig, env: dict[str, str] | None = None) -> gitleaks.Mode:
    """The configured mode, or PUBLIC_LAYER_GITLEAKS when that is stricter (never looser)."""
    asked = (os.environ if env is None else env).get("PUBLIC_LAYER_GITLEAKS", "").strip()
    if asked == "required":
        return "required"
    if asked == "if-present" and cfg.gitleaks == "off":
        return "if-present"
    return cfg.gitleaks


# ---- imports: code that needs a left-out module is left out too ------------------------------


def _module_of(rel: str) -> str | None:
    if not rel.startswith("src/") or not rel.endswith(".py"):
        return None
    parts = rel[len("src/") : -len(".py")].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _imports(rel: str, text: str, packages: set[str]) -> set[str]:
    """Internal modules a file imports (absolute or relative), as dotted names."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return set()
    here = _module_of(rel) or ""
    pkg = here if rel.endswith("__init__.py") else here.rpartition(".")[0]
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base_parts = pkg.split(".") if pkg else []
                base_parts = base_parts[: len(base_parts) - (node.level - 1)]
                base = ".".join(base_parts)
                mod = f"{base}.{node.module}" if node.module else base
            else:
                mod = node.module or ""
            names.add(mod)
            names.update(f"{mod}.{a.name}" for a in node.names)
    return {n for n in names if n.split(".")[0] in packages}


def import_closure(files: dict[str, str], all_modules: set[str]) -> dict[str, str]:
    """Paths to drop because they import (directly or not) an internal module that is not kept.
    `files` maps kept path -> text; `all_modules` is every module in the private repository."""
    packages = {m.split(".")[0] for m in all_modules}
    needs = {rel: _imports(rel, text, packages) for rel, text in files.items()}
    dropped: dict[str, str] = {}
    while True:
        kept_modules = {m for rel in files if rel not in dropped for m in [_module_of(rel)] if m}
        changed = False
        for rel, wanted in needs.items():
            if rel in dropped:
                continue
            # `from pkg import name` lists pkg.name too; only real modules count as missing.
            missing = sorted(m for m in wanted if m in all_modules and m not in kept_modules)
            if missing:
                dropped[rel] = f"imports:{missing[0]}"
                changed = True
        if not changed:
            return dropped


# ---- generated files ---------------------------------------------------------------------------

README = """# {name}

{description}

This repository is generated. It is a filtered copy of a private repository, published by the
avatar itself: each file passed a leak check (secrets, personal data, the owner's private
configuration) before it was copied, and the whole tree passed it again before the push. The
owner's own lanes (money, location, persona, contact details) and all configuration,
infrastructure and deployment files stay private, so this is the framework, not a running
avatar. Bring your own `config/`.

Pull requests here are read, but changes are made upstream and arrive in the next snapshot.

## Layout

{layout}

## Run the tests

```bash
pip install -e ".[dev]"
pytest -q
```

Some tests read configuration files that are not published; they are skipped or fail without
your own `config/`.
"""

MIT = """MIT License

Copyright (c) {year} the avatar's owner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

PYPROJECT = """[project]
name = "{name}"
version = "0.1.0"
description = "Generic framework of an autonomous research avatar (generated copy)."
requires-python = ">=3.11"
dependencies = ["httpx>=0.27", "pydantic>=2.6", "pyyaml>=6.0", "langgraph>=1.3,<2"]

[project.optional-dependencies]
dev = ["pytest>=8", "ruff>=0.13.3"]

[build-system]
requires = ["setuptools>=68.0"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]

[tool.setuptools.package-data]
"*" = ["migrations/*.sql"]
"""


def generated(cfg: LayerConfig, kept: list[str], year: int) -> dict[str, str]:
    name = cfg.destination.repo.split("/")[1]
    tops = sorted({"/".join(p.split("/")[:2]) for p in kept})
    files = {
        "README.md": README.format(
            name=name,
            description=" ".join(cfg.destination.description.split()),
            layout="\n".join(f"- `{t}`" for t in tops),
        ),
        "pyproject.toml": PYPROJECT.format(name=name),
        ".gitignore": "__pycache__/\n*.pyc\n.venv/\n*.egg-info/\n",
    }
    if cfg.destination.license == "MIT":
        files["LICENSE"] = MIT.format(year=year)
    return files


# ---- build -----------------------------------------------------------------------------------


def build(
    root: Path,
    out: Path,
    cfg: LayerConfig,
    *,
    env: dict[str, str] | None = None,
    year: int = 2026,
) -> Report:
    checker = checker_for(root, cfg, env)
    report = Report()
    texts: dict[str, str] = {}
    for rel in candidates(root, cfg):
        path = root / rel
        raw = checker.scan_file(root, path)  # symlink / binary / size, before reading as text
        if any(f.line == 0 and not f.rule.startswith("name:") for f in raw):
            report.dropped[rel] = sorted({f.rule for f in raw})
            continue
        text = rewrite(path.read_text(encoding="utf-8"), cfg.rewrites)
        new_rel = rewrite(rel, cfg.rewrites)
        findings = checker.scan_text(new_rel, text)
        if findings:
            report.dropped[rel] = sorted({f.rule for f in findings})
            continue
        texts[rel] = text

    all_modules = {
        m for p in walk(root / "src") for m in [_module_of(p.relative_to(root).as_posix())] if m
    }
    for rel, why in import_closure(texts, all_modules).items():
        report.dropped[rel] = [why]
        texts.pop(rel)

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for rel, text in texts.items():
        dest = out / rewrite(rel, cfg.rewrites)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
    report.kept = sorted(texts)
    for name, text in generated(cfg, report.kept, year).items():
        (out / name).write_text(text, encoding="utf-8")

    report.gate = checker.scan_tree(out)
    report.missing_required = [p for p in cfg.required if p not in texts]
    return report


def write_report(report: Report, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.as_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
