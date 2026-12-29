"""Regression tests for the public copy's file selection and generated files."""

import tomllib
from pathlib import Path

import pytest

from public_layer import export


@pytest.fixture
def config() -> export.LayerConfig:
    return export.LayerConfig(
        destination=export.Destination(
            repo="bot/framework", author_name="bot", author_email="bot@example.com"
        ),
        include=["src/**/*.py"],
        rewrites={"old": "new"},
        gitleaks="off",
    )


def test_rewrite_silently_overwrites_another_required_file(
    tmp_path: Path, config: export.LayerConfig
) -> None:
    (tmp_path / "src").mkdir()
    config.required = ["src/old.py", "src/new.py"]
    for i, path in enumerate(config.required):
        (tmp_path / path).write_text(f"value = {i}\n")
    with pytest.raises(ValueError, match="src/new.py"):
        export.build(tmp_path, tmp_path / "out", config, env={})


def test_generated_file_silently_replaces_a_kept_file(
    tmp_path: Path, config: export.LayerConfig
) -> None:
    config.include = ["README.md"]
    (tmp_path / "README.md").write_text("Project notes")
    with pytest.raises(ValueError, match="README.md"):
        export.build(tmp_path, tmp_path / "out", config, env={})


def test_rewritten_import_of_an_excluded_module_survives_in_a_required_file(
    tmp_path: Path, config: export.LayerConfig
) -> None:
    (tmp_path / "src/old").mkdir(parents=True)
    (tmp_path / "src/old/helper.py").write_text("value = 1\n")
    (tmp_path / "src/old/main.py").write_text("from old.helper import value\n")
    config.exclude = ["src/old/helper.py"]
    config.required = ["src/old/main.py"]
    report = export.build(tmp_path, tmp_path / "out", config, env={})
    assert report.missing_required == config.required
    assert report.dropped == {"src/old/main.py": ["imports:new.helper"]}
    assert not (tmp_path / "out/src/new/main.py").exists()


def test_module_ending_in_dunder_init_is_mistaken_for_a_package() -> None:
    files = {"src/pkg/pre__init__.py": "from . import helper\n"}
    assert export.import_closure(files, {"pkg.pre__init__", "pkg.helper"}) == {
        "src/pkg/pre__init__.py": "imports:pkg.helper"
    }


def test_dotted_command_becomes_a_nested_table(tmp_path: Path, config: export.LayerConfig) -> None:
    config.package.scripts = {"run.py": "pkg:main"}
    files = export.generated(config, {}, 2026, tmp_path)
    assert tomllib.loads(files["pyproject.toml"])["project"]["scripts"] == config.package.scripts


def test_non_bmp_description_makes_invalid_toml(tmp_path: Path, config: export.LayerConfig) -> None:
    config.destination.description = "Scout 🔭"
    files = export.generated(config, {}, 2026, tmp_path)
    project = tomllib.loads(files["pyproject.toml"])["project"]
    assert project["description"] == config.destination.description


def test_equivalent_distribution_spelling_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\ndependencies = ["Some_Pkg>=2"]\n')
    package = export.Package(dependencies=["some-pkg"], extras={"dev": ["some.pkg"]})
    assert export.requirements(tmp_path, package) == (["Some_Pkg>=2"], {"dev": ["Some_Pkg>=2"]})


def test_module_index_omits_modules_without_docstrings() -> None:
    index = export.module_list({"src/pkg/util.py": "value = 1\n"})
    assert "[`pkg/util.py`](../src/pkg/util.py)" in index


def test_module_index_omits_overlay_modules(tmp_path: Path, config: export.LayerConfig) -> None:
    config.overlay = "public"
    (tmp_path / "public/src/pkg").mkdir(parents=True)
    (tmp_path / "public/src/pkg/util.py").write_text('"""Shared utilities."""\n')
    out = tmp_path / "out"
    export.build(tmp_path, out, config, env={})
    index = (out / "docs/modules.md").read_text()
    assert "[`pkg/util.py`](../src/pkg/util.py) | Shared utilities." in index


def test_recursive_globs_cannot_match_zero_directories_independently(
    tmp_path: Path, config: export.LayerConfig
) -> None:
    config.include = ["src/**/pkg/**/util.py"]
    (tmp_path / "src/pkg/sub").mkdir(parents=True)
    (tmp_path / "src/pkg/sub/util.py").touch()
    assert export.candidates(tmp_path, config) == ["src/pkg/sub/util.py"]
