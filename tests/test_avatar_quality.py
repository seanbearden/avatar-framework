"""How good the scout is by its owner's ratings (avatar_framework/quality.py)."""

from __future__ import annotations

import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from avatar_framework.quality import Order, Quality, Share, auc_interval, left_out, lines, measure
from research_scout.library import Library
from research_scout.models import Item, Judgement

NOW = datetime(2026, 12, 1, tzinfo=UTC)
README = Path(__file__).resolve().parents[1] / "public/README.md"


@pytest.fixture
def lib() -> Library:
    library = Library(":memory:")
    library.start_run("test", {})
    return library


def judge(
    lib: Library, n: int, step: str, score: float, *, version: str = "1", **payload: Any
) -> str:
    item = Item(
        id=f"s:{n}", source="s", title=f"T{n}", abstract="", url=f"https://e.com/{n}", published=NOW
    )
    run = lib.db.execute("SELECT id FROM runs LIMIT 1").fetchone()[0]
    lib.add_sighting(item, run)
    lib.add_judgement(
        Judgement(judge=step, judge_version=version, item_id=item.id, score=score, payload=payload),
        run,
    )
    return item.id


def test_finds_and_what_was_left_out_are_counted_apart(lib: Library) -> None:
    lib.add_feedback(judge(lib, 1, "keyword", 0.9), "useful")
    lib.add_feedback(judge(lib, 2, "keyword", 0.4), "knew_it")
    lib.add_feedback(judge(lib, 3, "keyword", 0.0), "useful")  # matched nothing
    judge(lib, 4, "keyword", 0.8)
    lib.add_feedback(judge(lib, 4, "vet", 0.7, verdict="drop"), "wrong")
    judge(lib, 5, "keyword", 0.0)  # not rated: counts nowhere
    q = measure(lib)
    assert (q.finds, q.left_out) == (Share(1, 2), Share(1, 2))
    assert (q.knew_it, q.wrong) == (1, 0)  # the wrong one was no find
    assert [(o.step, o.useful, o.other, o.auc) for o in q.order] == [("keyword", 1, 1, 1.0)]


def test_a_find_counts_as_it_stood_when_it_was_last_rated(lib: Library) -> None:
    item = judge(lib, 1, "triage", 0.6)
    lib.add_feedback(item, "not_useful")
    lib.add_feedback(item, "useful")
    judge(lib, 1, "vet", 0.9, verdict="drop")  # after the rating
    assert measure(lib).finds == Share(1, 1)


def test_a_model_on_trial_changes_nothing(lib: Library) -> None:
    judge(lib, 1, "triage", 0.6)
    lib.add_feedback(judge(lib, 1, "triage", 0.0, version="2", challenge=True), "useful")
    assert measure(lib).finds == Share(1, 1)


def test_the_draw_holds_only_unrated_items_that_were_left_out(lib: Library) -> None:
    out = {judge(lib, n, "keyword", 0.0) for n in range(6)}
    judge(lib, 6, "keyword", 0.5)
    lib.add_feedback("s:0", "not_useful")
    drawn = [i.id for i in left_out(lib, 99, random.Random(1))]
    assert len(drawn) == 5 and set(drawn) == out - {"s:0"}
    assert len(left_out(lib, 2)) == 2


def test_the_auc_interval_covers_the_truth_about_95_times_in_100() -> None:
    from research_scout.evaluate import auc

    rng, hits, tries = random.Random(1), 0, 1500
    for _ in range(tries):  # two normals one standard deviation apart: true AUC 0.7602
        a = auc([rng.gauss(1, 1) for _ in range(10)], [rng.gauss(0, 1) for _ in range(20)])
        assert a is not None
        low, high = auc_interval(a, 10, 20)
        hits += low <= 0.7602 <= high
    assert 0.93 < hits / tries < 0.98


def test_a_few_perfect_ratings_do_not_make_it_certain() -> None:
    low, high = auc_interval(1.0, 3, 3)
    assert low < 0.6 and high == 1.0
    assert auc_interval(0.5, 1, 1)[0] < 0.1
    assert auc_interval(0.0, 3, 3)[0] == 0.0


def test_it_says_when_it_is_too_early() -> None:
    assert list(lines(Quality(Share(0, 0), Share(0, 0), 0, 0, [])))[0].startswith("Nothing rated")
    said = "\n".join(lines(Quality(Share(2, 3), Share(0, 2), 0, 0, [])))
    assert "Too early to say whether its choosing helps" in said
    assert "--left-out 10" in "\n".join(lines(Quality(Share(2, 3), Share(0, 0), 0, 0, [])))
    hurts = "\n".join(lines(Quality(Share(1, 30), Share(25, 30), 0, 0, [])))
    assert "Its choosing hurts" in hurts


def test_the_readme_shows_what_it_really_says() -> None:
    a = 80 / 98
    order = [Order("triage", 14, 7, a, auc_interval(a, 14, 7))]
    said = "\n".join(lines(Quality(Share(14, 21), Share(1, 10), 3, 1, order)))
    text = README if README.exists() else README.parents[1] / "README.md"  # in the public copy
    assert f"```text\n{said}\n```" in text.read_text(encoding="utf-8")
