"""The gate in front of a promotion: checkpoints, the count of challengers tried, practice items."""

from __future__ import annotations

import importlib.util
import random
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from research_scout import arena, promote
from research_scout.interests import InterestModel, Problem
from research_scout.library import Library
from research_scout.models import Item, Judgement

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = datetime(2026, 12, 1, tzinfo=UTC)
OLD, NEW = "openrouter/a/old:free", "openrouter/b/new:free"


@pytest.fixture
def lib(tmp_path: Path) -> Library:
    return Library(tmp_path / "lib.sqlite")


@pytest.fixture(scope="module")
def interests() -> InterestModel:
    return InterestModel(problems=[Problem(id="mem", statement="agent memory")])


def rate(lib: Library, first: int, last: int) -> list[str]:
    """Items first..last-1, useful and not in turn, rated in that order."""
    run = lib.start_run("scout", {})
    ids = []
    for k in range(first, last):
        it = Item(
            id=f"t:{k}", source="arxiv", title=f"paper {k}", abstract="", published=PUBLISHED,
            url=f"https://example.com/{k}",
        )  # fmt: skip
        lib.add_sighting(it, run)
        lib.add_feedback(it.id, "not_useful" if k % 2 else "useful")
        ids.append(it.id)
    return ids


def score(lib: Library, version: str, scores: dict[str, float]) -> None:
    run = lib.start_run("arena", {})
    for i, s in scores.items():
        lib.add_judgement(Judgement(judge="triage", judge_version=version, item_id=i, score=s), run)


def sharp(ids: list[str]) -> dict[str, float]:
    return {i: 0.1 if int(i[2:]) % 2 else 0.9 for i in ids}


def noisy(ids: list[str], signal: float, seed: int) -> dict[str, float]:
    rng = random.Random(seed)
    return {
        i: min(1.0, max(0.0, 0.5 + (0 if int(i[2:]) % 2 else signal) + rng.gauss(0, 0.2)))
        for i in ids
    }


def test_the_lower_end_is_the_mean_less_z_standard_errors() -> None:
    # Row means 0.5 and 0, column means 0.5 and 0: each variance is 0.125 / 2, so the standard
    # error is the root of 0.125. At a level of 2.5% z is 1.96.
    assert promote.lower_end([[1, 0], [0, 0]], 0.025) == pytest.approx(0.25 - 1.959964 * 0.125**0.5)
    assert promote.lower_end([[0.5, 0.5], [0.5, 0.5]], 0.001) == 0.5


def test_a_verdict_stands_until_the_next_checkpoint(lib: Library, interests: InterestModel) -> None:
    ids = rate(lib, 0, 20)
    score(lib, promote.triage_version(OLD, interests), noisy(ids, 0.0, 1))
    score(lib, promote.triage_version(NEW, interests), sharp(ids))
    first = promote.verdict(lib, interests, OLD, NEW)
    assert (first.look, first.n_useful, first.n_not_useful) == (10, 10, 10)

    # The next eighteen ratings go the other way. The verdict is not asked again until 20 of each.
    more = rate(lib, 20, 38)
    score(lib, promote.triage_version(OLD, interests), sharp(more))
    score(lib, promote.triage_version(NEW, interests), noisy(more, 0.0, 2))
    assert promote.verdict(lib, interests, OLD, NEW) == first

    last = rate(lib, 38, 40)
    score(lib, promote.triage_version(OLD, interests), sharp(last))
    score(lib, promote.triage_version(NEW, interests), noisy(last, 0.0, 3))
    second = promote.verdict(lib, interests, OLD, NEW)
    assert second.look == 20 and second.decision == "keep"


def test_every_challenger_tried_makes_the_next_one_prove_more(
    lib: Library, interests: InterestModel
) -> None:
    ids = rate(lib, 0, 40)
    score(lib, promote.triage_version(OLD, interests), noisy(ids, 0.1, 1))
    score(lib, promote.triage_version(NEW, interests), noisy(ids, 0.4, 2))
    alone = promote.verdict(lib, interests, OLD, NEW)
    for k in range(4):
        score(lib, promote.triage_version(f"openrouter/x/{k}:free", interests), {ids[0]: 0.5})
    crowded = promote.verdict(lib, interests, OLD, NEW)
    assert (alone.tried, crowded.tried) == (1, 5)
    assert alone.gate_lo is not None and crowded.gate_lo is not None and alone.diff_lo is not None
    assert crowded.gate_lo < alone.gate_lo < alone.diff_lo
    assert "5 challengers tried so far" in crowded.render()


def test_a_rewrite_is_drafted_from_practice_items_and_examined_on_the_rest(
    lib: Library, interests: InterestModel
) -> None:
    ids = rate(lib, 0, 80)
    practice = {i for i in ids if promote.practice(i)}
    assert 10 <= len(practice) <= 30
    old, new = noisy(ids, 0.0, 1), sharp(ids)
    shown = arena._misses(lib, old, lib.labels(), n=100)
    named = {"t:" + line.split("] paper ")[1] for line in shown.splitlines()}
    assert named == practice

    score(lib, promote.triage_version(OLD, interests, "old words"), old)
    score(lib, promote.triage_version(OLD, interests, "new words"), new)
    words = {"champion_guidance": "old words", "challenger_guidance": "new words"}
    before = promote.verdict(lib, interests, OLD, OLD, **words)  # type: ignore[arg-type]
    assert before.decision == "promote" and before.look == 20
    # Turning every practice answer round changes nothing.
    for version in ("old words", "new words"):
        flipped = {i: 1 - new[i] for i in practice}
        score(lib, promote.triage_version(OLD, interests, version), flipped)
    assert promote.verdict(lib, interests, OLD, OLD, **words) == before  # type: ignore[arg-type]


def test_the_simulation_does_the_modules_arithmetic() -> None:
    np = pytest.importorskip("numpy")
    path = ROOT / "docs" / "promotion_simulation.py"
    if not path.exists():
        pytest.skip("the public copy ships without docs/")
    spec = importlib.util.spec_from_file_location("promotion_simulation", path)
    assert spec is not None and spec.loader is not None
    sim: Any = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = sim
    try:
        spec.loader.exec_module(sim)
    finally:
        del sys.modules[spec.name]
    assert (sim.LOOKS, sim.FALSE_BETTER, sim.NON_INFERIOR) == (
        promote.LOOKS,
        promote.FALSE_BETTER,
        promote.NON_INFERIOR,
    )
    rng = np.random.default_rng(3)
    for t in (10, 40):
        a, b = sim.world(rng, t, 0.3)
        diffs, _ = sim.compare(a, b, t)
        assert promote.lower_end(diffs.tolist(), 0.005) == pytest.approx(
            sim.lower_end(diffs, 0.005)
        )


def test_the_interval_holds_the_measured_difference(lib: Library, interests: InterestModel) -> None:
    """Ten useful and ten not, just enough: the old model is a little better than chance, the new
    one is perfect."""
    ids = rate(lib, 0, 20)
    score(lib, promote.triage_version(OLD, interests), noisy(ids, 0.2, 1))
    score(lib, promote.triage_version(NEW, interests), sharp(ids))
    v = promote.verdict(lib, interests, OLD, NEW)
    assert v.decision != "no_verdict"
    assert v.auc_champion is not None and v.auc_challenger == 1.0 and 0.5 < v.auc_champion < 1.0
    assert v.diff_lo is not None and v.diff_hi is not None
    assert 0 <= v.diff_lo < v.auc_challenger - v.auc_champion < v.diff_hi < 0.6
    back = promote.verdict(lib, interests, NEW, OLD)  # the other way round, the signs turn
    assert back.diff_hi is not None and back.diff_hi <= 0 and back.decision == "keep"


def test_the_first_pass_over_a_rewrite_reads_every_item(
    lib: Library, interests: InterestModel
) -> None:
    ids = rate(lib, 0, 30)
    score(lib, promote.triage_version(OLD, interests), noisy(ids, 0.0, 1))
    score(lib, promote.triage_version(NEW, interests), sharp(ids))
    assert promote.verdict(lib, interests, OLD, NEW).n_useful == 10
    every = promote.verdict(lib, interests, OLD, NEW, screen=True)
    assert (every.n_useful, every.n_not_useful) == (15, 15) and every.gate_lo is None
