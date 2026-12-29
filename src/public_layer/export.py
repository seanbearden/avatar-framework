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
import re
import shutil
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from public_layer import gitleaks
from public_layer.leakcheck import (
    Checker,
    Finding,
    harvest_config,
    harvest_env,
    harvest_names,
    walk,
)

CONFIG = "config/public_layer.yaml"


class Destination(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repo: str = Field(pattern=r"^[A-Za-z0-9-]+/[A-Za-z0-9._-]+$")
    branch: str = "main"
    description: str = ""
    license: str = "MIT"
    author_name: str
    author_email: str


class Package(BaseModel):
    """What the public copy's pyproject.toml asks for, as distribution names. Their versions are
    read from the private pyproject.toml, so the two cannot drift apart."""

    model_config = ConfigDict(extra="forbid")

    dependencies: list[str] = []
    extras: dict[str, list[str]] = {}
    scripts: dict[str, str] = {}  # command -> "module:function"


class LayerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    publish: bool = False
    pypi: bool = False  # also release the copy as a package (pypi.py)
    destination: Destination
    include: list[str]
    exclude: list[str] = []
    required: list[str] = []
    # A directory whose files are written for the public copy (its README, guide, example and
    # their tests). They land at the root of the copy exactly as they are: nothing is rewritten
    # and nothing is left out, so anything private in one blocks the whole copy.
    overlay: str = ""
    package: Package = Package()
    rewrites: dict[str, str] = {}
    terms: list[str] = []
    harvest: list[str] = []
    harvest_skip: list[str] = []
    # Files of which the short values count too (names of people, places and devices), and patterns
    # for the values among them that say nothing about anyone.
    harvest_names: list[str] = []
    names_fine: list[str] = []
    term_env: list[str] = []
    # Those of them without which nothing is published: a secret that goes missing must not
    # quietly take its private words out of the check.
    term_env_required: list[str] = []
    allow: list[str] = []
    # Versions of files that are in the public history for good and were looked at: the first 12
    # characters of git's name for the version -> why it may stay (history.py).
    history_accepted: dict[str, str] = {}
    # The second scanner (gitleaks.py). PUBLIC_LAYER_GITLEAKS=required can tighten this at run
    # time (the workflow sets it); nothing can loosen it.
    gitleaks: Literal["required", "if-present", "off"] = "if-present"


def load_config(path: Path) -> LayerConfig:
    try:
        return LayerConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except ValidationError as exc:  # it names the key; this names the file
        raise ValueError(f"{path}: {exc}") from exc


@dataclass
class Report:
    kept: list[str] = field(default_factory=list)
    dropped: dict[str, list[str]] = field(default_factory=dict)  # path -> reasons
    gate: list[Finding] = field(default_factory=list)  # findings in the finished tree
    missing_required: list[str] = field(default_factory=list)
    unset: list[str] = field(default_factory=list)  # term_env variables that gave no terms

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
            "unset": self.unset,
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
        lines += [f"  note: {v} is empty, so no private word came from it" for v in self.unset]
        return "\n".join(lines)


@lru_cache(maxsize=512)
def _glob(pattern: str) -> re.Pattern[str]:
    # Only the full pattern ends at the end of the path, not each translated piece.
    parts = (
        fnmatch.translate(p).removesuffix(r"\Z").removesuffix(r"\z") for p in pattern.split("**/")
    )
    return re.compile(r"(?s:.*/)?".join(parts))


def _match(rel: str, globs: list[str]) -> bool:
    """fnmatch globs where `**/` may also match nothing (so `src/**/*.py` takes `src/a.py`)."""
    return any(_glob(g).fullmatch(rel) for g in globs)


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


def rewritten_terms(terms: set[str], rewrites: dict[str, str]) -> set[str]:
    """Private terms that hold a name, as the rewrites leave them: files are checked after the
    rewrites, where the term as written can no longer turn up. A term that is only a name is
    skipped, since what it becomes stands all over the public copy."""
    return {
        rewrite(t, rewrites)
        for t in terms
        if rewrite(t, rewrites) != t
        and re.search(r"[^\W_]{3}", rewrite(t, dict.fromkeys(rewrites, " ")))
    }


def terms_beside_a_name(
    terms: set[str], rewrites: dict[str, str], fine: Iterable[str] = ()
) -> set[str]:
    """The private terms that say more than a name. These are also looked for in a file as it is
    written here: after the rewrites, one in another case, broken over lines between two names,
    or with only a short word beside a name is no longer found. A word matching `fine` says
    nothing about anyone."""
    names = "|".join(map(re.escape, sorted(rewrites, key=len, reverse=True))) or r"(?!)"
    skip = [re.compile(rx) for rx in fine]
    return {
        t
        for t in terms
        if any(
            len(w) >= 2 and not any(rx.fullmatch(w) for rx in skip)
            for w in re.findall(r"[^\W_]+", re.sub(names, " ", t, flags=re.IGNORECASE))
        )
    }


def missing_terms(cfg: LayerConfig, env: dict[str, str] | None = None) -> list[str]:
    """The required lists of private words that are empty here."""
    return [v for v in cfg.term_env_required if not harvest_env([v], env)]


def private_terms(root: Path, cfg: LayerConfig, env: dict[str, str] | None = None) -> set[str]:
    """The terms read from the private config files and the environment."""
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
    named = sorted({p for g in cfg.harvest_names for p in root.glob(g) if p.is_file()})
    return (
        harvest_config(sources)
        | harvest_names(named, cfg.names_fine)
        | harvest_env(cfg.term_env, env)
    )


def checker_for(
    root: Path,
    cfg: LayerConfig,
    env: dict[str, str] | None = None,
    private: set[str] | None = None,
) -> Checker:
    private = private_terms(root, cfg, env) if private is None else private
    terms = set(cfg.terms) | private | rewritten_terms(private, cfg.rewrites)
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
    # Tests import the modules beside them by their bare name.
    if rel.startswith("tests/") and rel.endswith(".py") and rel.count("/") == 1:
        return rel[len("tests/") : -len(".py")]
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
    pkg = here if rel.endswith("/__init__.py") else here.rpartition(".")[0]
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


def _parses(text: str) -> bool:
    try:
        ast.parse(text)
    except (SyntaxError, ValueError):
        return False
    return True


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
description = {description}
readme = "README.md"
requires-python = ">=3.11"
dependencies = {dependencies}

[project.optional-dependencies]
{extras}

[project.scripts]
{scripts}

[build-system]
requires = ["setuptools>=68.0"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]

[tool.setuptools.package-data]
"*" = ["migrations/*.sql", "*.yaml"]

[tool.pytest.ini_options]
testpaths = ["tests"]

[tool.ruff]
target-version = "py311"
line-length = 100

[tool.ruff.lint]
select = ["E", "W", "F", "I", "B", "C4", "UP"]
ignore = ["E501"]
"""

GITIGNORE = "__pycache__/\n*.pyc\n.venv/\n*.egg-info/\n.pytest_cache/\n.env\n*.sqlite\n"


def _normalized(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _dist(requirement: str) -> str:
    """The distribution a requirement names: "moto[s3]>=5.1" is "moto"."""
    return _normalized(re.split(r"[\s\[<>=!~;@]", requirement.strip(), maxsplit=1)[0])


def requirements(root: Path, package: Package) -> tuple[list[str], dict[str, list[str]]]:
    """The public copy's dependencies and extras, with the versions the private repository uses.
    A name the private pyproject.toml does not have is an error, not a guess."""
    if not package.dependencies and not package.extras:
        return [], {}
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    lists = [project.get("dependencies", []), *project.get("optional-dependencies", {}).values()]
    known = {_dist(r): r for reqs in lists for r in reqs}
    named = {n for names in (package.dependencies, *package.extras.values()) for n in names}
    if unknown := sorted(n for n in named if _normalized(n) not in known):
        raise ValueError(f"package: not in the private pyproject.toml: {', '.join(unknown)}")
    return (
        [known[_normalized(n)] for n in package.dependencies],
        {extra: [known[_normalized(n)] for n in names] for extra, names in package.extras.items()},
    )


def _first_sentence(text: str) -> str:
    """The first sentence of a file's docstring, on one line, safe inside a table."""
    try:
        doc = ast.get_docstring(ast.parse(text)) or ""
    except SyntaxError:
        return ""
    para = " ".join(doc.split("\n\n", 1)[0].split())
    return re.split(r"(?<=[.!?])\s", para, maxsplit=1)[0].replace("|", "\\|")


def module_list(files: dict[str, str]) -> str:
    """docs/modules.md: every published module and what it says it is. `files` is path -> text,
    as published."""
    by_package: dict[str, list[str]] = {}
    for rel, text in sorted(files.items()):
        if not rel.startswith("src/") or not rel.endswith(".py"):
            continue
        what = _first_sentence(text) or "—"
        by_package.setdefault(rel.split("/")[1], []).append(f"| [`{rel[4:]}`](../{rel}) | {what} |")
    parts = [
        "# Every module",
        "Generated from the first sentence of each file. Files named there that you cannot find "
        "(`docs/...`, `config/...`) stayed in the private repository.",
    ]
    for package, rows in by_package.items():
        parts.append(f"## {package}\n\n| File | What it is |\n|---|---|\n" + "\n".join(rows))
    return "\n\n".join(parts) + "\n"


def _toml(value: str | list[str]) -> str:
    # TOML accepts Unicode directly, but not JSON's escaped surrogate pairs or a raw DEL.
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


def generated(cfg: LayerConfig, files: dict[str, str], year: int, root: Path) -> dict[str, str]:
    name = cfg.destination.repo.split("/")[1]
    tops = sorted({"/".join(p.split("/")[:2]) for p in files})
    dependencies, extras = requirements(root, cfg.package)
    out = {
        "README.md": README.format(
            name=name,
            description=" ".join(cfg.destination.description.split()),
            layout="\n".join(f"- `{t}`" for t in tops),
        ),
        "pyproject.toml": PYPROJECT.format(
            name=name,
            description=_toml(" ".join(cfg.destination.description.split())),
            dependencies=_toml(dependencies),
            extras="\n".join(f"{_toml(k)} = {_toml(v)}" for k, v in extras.items()),
            scripts="\n".join(f"{_toml(k)} = {_toml(v)}" for k, v in cfg.package.scripts.items()),
        ),
        ".gitignore": GITIGNORE,
        "docs/modules.md": module_list(files),
    }
    if cfg.destination.license == "MIT":
        out["LICENSE"] = MIT.format(year=year)
    return out


def overlay_files(root: Path, cfg: LayerConfig) -> dict[str, Path]:
    """Path in the public copy -> the file written for it."""
    if not cfg.overlay:
        return {}
    base = root / cfg.overlay
    if not base.is_dir():
        raise ValueError(f"overlay: no directory {cfg.overlay}")
    return {
        p.relative_to(base).as_posix(): p
        for p in walk(base)
        if "__pycache__" not in p.parts and not p.name.endswith(".pyc")
    }


# ---- build -----------------------------------------------------------------------------------


def build(
    root: Path,
    out: Path,
    cfg: LayerConfig,
    *,
    env: dict[str, str] | None = None,
    year: int = 2026,
) -> Report:
    if root.resolve().is_relative_to(out.resolve()):
        raise ValueError(f"out: {out} holds the repository, and the build empties it")
    private = private_terms(root, cfg, env)
    checker = checker_for(root, cfg, env, private)
    beside = terms_beside_a_name(set(cfg.terms) | private, cfg.rewrites, cfg.names_fine)
    as_written = Checker(beside, rules=())
    report = Report(unset=[v for v in cfg.term_env if not harvest_env([v], env)])
    published: dict[str, str] = {}
    originals: dict[str, str] = {}
    for rel in candidates(root, cfg):
        path = root / rel
        raw = checker.scan_file(root, path)  # symlink / binary / size, before reading as text
        if any(f.line == 0 and not f.rule.startswith("name:") for f in raw):
            report.dropped[rel] = sorted({f.rule for f in raw})
            continue
        original = path.read_text(encoding="utf-8")
        text = rewrite(original, cfg.rewrites)
        new_rel = rewrite(rel, cfg.rewrites)
        findings = checker.scan_text(new_rel, text) + as_written.scan_text(rel, original)
        rules = {f.rule for f in findings}
        if rel.endswith(".py") and _parses(original) and not _parses(text):
            rules.add("broken-by-rewrite")
        if rules:
            report.dropped[rel] = sorted(rules)
            continue
        if new_rel in published:
            raise ValueError(f"rewrite: multiple files would publish as {new_rel}")
        published[new_rel] = text
        originals[new_rel] = rel

    # Imports are followed by the published names: the rewrites change them in the code too.
    all_modules = {
        m
        for top in ("src", "tests")
        for p in walk(root / top)
        if (m := _module_of(rewrite(p.relative_to(root).as_posix(), cfg.rewrites)))
    }
    for name, why in import_closure(published, all_modules).items():
        report.dropped[originals.pop(name)] = [why]
        published.pop(name)

    overlay = overlay_files(root, cfg)
    modules = {
        name: path.read_text(encoding="utf-8", errors="replace")
        for name, path in overlay.items()
        if _module_of(name) and not path.is_symlink()
    }
    extra = generated(cfg, published | modules, year, root)
    for name in extra:
        if name in published:
            raise ValueError(f"generated: {name} would replace a published file")
    for name in overlay:
        if name in published:
            raise ValueError(f"overlay: {name} would replace a published file")

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    report.kept = sorted(originals.values())
    for name, text in (published | extra).items():
        dest = out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
    # Last, so that a README written for the copy replaces the generated one. Links are copied
    # as links, which the gate then refuses.
    for name, path in overlay.items():
        dest = out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest, follow_symlinks=False)

    report.gate = checker.scan_tree(out)
    report.missing_required = [p for p in cfg.required if p not in report.kept]
    return report


def write_report(report: Report, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.as_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
