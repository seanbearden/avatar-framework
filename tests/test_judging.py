"""Judging a big library: free judgements go in batches, paid ones one commit each, and the
choosing reads ids, sources and dates (`Library.waiting`) instead of every abstract.

The old choosing is kept here as it was, on `Library.unjudged`, and a seeded library checks
that the new one picks the same items in the same order."""

from __future__ import annotations

import random
import subprocess
import sys
import textwrap
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from research_scout import pipeline
from research_scout.allowance import NO_LANE, AllowanceConfig, Lane, lanes_of, line_up, records
from research_scout.caps import PEERS_MAX_TRIAGE_PER_PEER_PER_RUN, PEERS_MAX_VET_PER_PEER_PER_RUN
from research_scout.interests import Feed, InterestModel, Problem
from research_scout.judges.keyword import KeywordJudge
from research_scout.library import Library
from research_scout.models import Item, Judgement
from research_scout.pipeline import (
    FAILURES_BEFORE_LAST,
    PEER_SOURCE,
    _vetting_picks,
    peer_of,
    run_judges,
    select_for_triage,
)
from research_scout.quotas import fair_share
from research_scout.read_more import PURPOSE as READ_MORE

NOW = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)


def interests() -> InterestModel:
    return InterestModel(
        problems=[
            Problem(id="mem", statement="agent memory", keywords=["agent memory", "continual"]),
            Problem(id="dyn", statement="dynamics", keywords=["memcomputing"], weight=0.5),
        ]
    )


def item(i: str, **kw: Any) -> Item:
    base: dict[str, Any] = {
        "id": i,
        "source": i.split(":")[0],
        "title": "T",
        "abstract": "A",
        "url": f"https://example.org/{i}",
        "published": NOW,
    }
    return Item(**(base | kw))


@pytest.fixture
def lib() -> Library:
    return Library(":memory:")


# --- the choosing as it was, on whole items ------------------------------------------------


def _old_select_for_triage(library: Library, judge: Any, interests: Any, run_id: str):  # type: ignore[no-untyped-def]
    version = f"{judge.version}+{interests.fingerprint()}"
    failed = library.failed_calls(judge.name)

    def last(i: Item) -> bool:
        return failed.get(i.id, 0) >= FAILURES_BEFORE_LAST

    pool = sorted(library.unjudged(judge.name, version), key=last)
    if len(pool) <= judge.max_items:
        return [(i, False) for i in pool]
    peers = [i for i in pool if i.source == PEER_SOURCE]
    peers.sort(key=lambda i: (last(i), i.published, i.id))
    peers = fair_share(peers, peer_of, judge.max_items // 2, PEERS_MAX_TRIAGE_PER_PEER_PER_RUN)
    taken = {i.id for i in peers}
    pool = [i for i in pool if i.id not in taken]
    slots = judge.max_items - len(peers)
    prior = library.scores("keyword")
    pool.sort(key=lambda i: (last(i), -prior.get(i.id, 0.0), i.id))
    n_explore = round(slots * judge.explore_share)
    head = pool[: slots - n_explore]
    rng = random.Random(run_id)
    tail = rng.sample(pool[len(head) :], min(n_explore, len(pool) - len(head)))
    return [(i, False) for i in peers + head] + [(i, True) for i in tail]


def _old_vetting_picks(library: Library, vet: Any, triage: Any, interests: Any, run_id: str):  # type: ignore[no-untyped-def]
    fp = interests.fingerprint()
    scores = library.scores(triage.name, f"{triage.version}+{fp}")
    pool = [i for i in library.unjudged(vet.name, f"{vet.version}+{fp}") if i.id in scores]
    failed = library.failed_escalations(f"{vet.version}+{fp}")

    def last(i: Item) -> bool:
        return failed.get(i.id, 0) >= FAILURES_BEFORE_LAST

    ranked = [i for i in pool if scores[i.id] >= vet.min_triage_score]
    ranked.sort(key=lambda i: (last(i), -scores[i.id], i.id))
    used: dict[str, int] = {}
    if vet.slot_hours > 0:
        used = library.vetted_since(vet.name, vet.clock() - timedelta(hours=vet.slot_hours))
    max_items = max(0, vet.max_items - used.get("threshold", 0))
    above = ranked[:max_items]
    taken = {i.id for i in above}
    peers = [i for i in pool if i.source == PEER_SOURCE and i.id not in taken]
    peers.sort(key=lambda i: (last(i), -scores[i.id], i.published, i.id))
    peers = fair_share(
        peers,
        peer_of,
        max(0, getattr(vet, "peer_items", 0) - used.get("peer", 0)),
        PEERS_MAX_VET_PER_PEER_PER_RUN,
    )
    taken |= {i.id for i in peers}
    below = [i for i in pool if scores[i.id] < vet.min_triage_score and i.id not in taken]
    below.sort(key=lambda i: i.id)
    rng = random.Random(f"vet:{run_id}")
    n_explore = max(0, vet.explore_items - used.get("exploration", 0))
    explore = rng.sample(below, min(n_explore, len(below)))
    picks = (
        [(i, scores[i.id], "threshold") for i in above]
        + [(i, scores[i.id], "peer") for i in peers]
        + [(i, scores[i.id], "exploration") for i in explore]
    )
    spare = [(i, scores[i.id], "threshold") for i in ranked[max_items:] if i.id not in taken]
    return picks, spare[:max_items]


def _old_line_up(lib: Library, vet: Any, triage: Any, interests: Any, now: Any, cfg: Any):  # type: ignore[no-untyped-def]
    fp = interests.fingerprint()
    scores = lib.scores(triage.name, f"{triage.version}+{fp}")
    lanes = lanes_of(lib, triage.name)
    seen = lib.seen_item_ids()
    failed = {
        r["item_id"]
        for r in lib.db.execute("SELECT item_id FROM earned_looks WHERE outcome = 'error'")
    }
    waiting: dict[str, list[Item]] = {}
    for it in lib.unjudged(vet.name, f"{vet.version}+{fp}"):
        if it.id not in scores or scores[it.id] < vet.min_triage_score:
            continue
        if it.id in seen:
            continue
        waiting.setdefault(lanes.get(it.id, NO_LANE), []).append(it)
    record = records(lib, now, cfg.window_weeks, lanes)
    out: dict[str, Lane] = {}
    for lane, items in waiting.items():
        items.sort(key=lambda i: (i.id in failed, -scores[i.id], i.id))
        out[lane] = Lane(lane, items, [scores[i.id] for i in items], *record.get(lane, ()))  # type: ignore[arg-type]
    return out


# --- a seeded library -----------------------------------------------------------------------


def seeded(lib: Library, seed: int) -> tuple[Any, Any]:
    """A few hundred items with what the choosing looks at: dates that tie, peer links from
    several senders, changed content, keyword and triage scores, failed calls and looks,
    items already vetted or delivered. Returns (triage judge, vetter)."""
    rng = random.Random(seed)
    # Stand-ins with what the choosing reads of the judges.
    t = SimpleNamespace(name="triage", version="t1", max_items=30, explore_share=0.2)
    v = SimpleNamespace(name="vet", version="v1", min_triage_score=0.4, slot_hours=0,
                        max_items=8, peer_items=6, explore_items=2)  # fmt: skip
    run = lib.start_run("scout", {})
    fp = interests().fingerprint()
    for n in range(300):
        source = rng.choice(["arxiv", "github", PEER_SOURCE, PEER_SOURCE])
        extra = {"peer": rng.choice(["a", "b", "c", "d"])} if source == PEER_SOURCE else {}
        if source == PEER_SOURCE and rng.random() < 0.2:
            extra = {}  # sent from an inbound address: the sender is the url
        it = item(
            f"{source}:{n}",
            title=f"Agent memory {n}",
            abstract=f"continual {rng.random()}",
            source=source,
            published=NOW - timedelta(hours=rng.randrange(0, 24)),  # many ties
            extra=extra,
        )
        lib.add_sighting(it, run)
        if rng.random() < 0.5:
            lib.add_judgements(
                [Judgement(judge="keyword", judge_version="1", item_id=it.id, score=rng.random())],
                run,
            )
        if rng.random() < 0.7:
            lib.add_judgement(
                Judgement(
                    judge="triage",
                    judge_version=f"{t.version}+{fp}",
                    item_id=it.id,
                    score=round(rng.random(), 1),  # ties in score too
                    problem_id=rng.choice(["mem", "dyn", None]),
                    payload={"hook": "", "relevance": 0.6, "merit": 0.5},
                ),
                run,
            )
        if rng.random() < 0.1:
            lib.add_judgement(
                Judgement(judge="vet", judge_version=f"{v.version}+{fp}", item_id=it.id, score=0.5),
                run,
            )
        for _ in range(rng.choice([0, 0, 0, 1, 2])):
            lib.record_cost(
                run_id=run,
                model="m",
                input_tokens=1,
                output_tokens=1,
                usd=0.001,
                purpose="triage",
                item_id=it.id,
            )
        for _ in range(rng.choice([0, 0, 0, 1, 2])):
            lib.add_escalation(
                run_id=run,
                item_id=it.id,
                from_judge="triage",
                from_version="x",
                from_score=0.5,
                to_judge="vet",
                to_version=f"{v.version}+{fp}",
                reason="threshold",
                outcome="error",
            )
        if rng.random() < 0.05:
            lib.add_delivery_event(it.id, "email", "sent", ts=NOW)
        if rng.random() < 0.1:  # changed since it was judged: waiting again
            lib.add_sighting(it.model_copy(update={"abstract": "changed"}), run)
    return t, v


def ids(picks: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    return [(p[0].id, *p[1:]) for p in picks]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_waiting_is_unjudged_without_the_text(lib: Library, seed: int) -> None:
    t, v = seeded(lib, seed)
    fp = interests().fingerprint()
    for judge, version in [("triage", f"{t.version}+{fp}"), ("vet", f"{v.version}+{fp}")]:
        for since in [None, NOW - timedelta(hours=10)]:
            old = list(lib.unjudged(judge, version, since=since))
            new = list(lib.waiting(judge, version, since=since))
            assert [(i.id, i.source, i.published) for i in old] == [tuple(w) for w in new]
            assert lib.get_items(w.id for w in new) == old


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_choosing_picks_what_it_picked_before(lib: Library, seed: int) -> None:
    t, v = seeded(lib, seed)
    for run_id in ["run-1", "run-2", "run-3"]:
        new_t = select_for_triage(lib, t, interests(), run_id)
        assert new_t == _old_select_for_triage(lib, t, interests(), run_id)  # whole items, too
        assert len(new_t) == t.max_items and any(p[1] for p in new_t)
        new_v = _vetting_picks(lib, v, t, interests(), run_id)
        assert new_v == _old_vetting_picks(lib, v, t, interests(), run_id)
        assert {why for _, _, why in new_v[0]} == {"threshold", "peer", "exploration"}
    t.max_items = 10_000  # everything fits: the short way
    assert select_for_triage(lib, t, interests(), "r") == _old_select_for_triage(
        lib, t, interests(), "r"
    )
    cfg = AllowanceConfig(enabled=True)
    new = line_up(lib, v, t, interests(), NOW, cfg)
    old = _old_line_up(lib, v, t, interests(), NOW, cfg)
    assert list(new) == list(old) and len(new) == 3
    for lane in new:
        a, b = new[lane], old[lane]
        assert [w.id for w in a.waiting] == [i.id for i in b.waiting]
        assert (a.scores, a.looks, a.passed, a.cards, a.useful) == (
            b.scores,
            b.looks,
            b.passed,
            b.cards,
            b.useful,
        )


# --- batches --------------------------------------------------------------------------------


def commits(lib: Library) -> list[int]:
    seen = [0]
    lib.db.set_trace_callback(lambda sql: seen.__setitem__(0, seen[0] + (sql == "COMMIT")))
    return seen


class PaidJudge:
    """Stands in for a judge that pays for each answer."""

    name, version = "paid", "1"

    def judge(self, it: Item, interests: Any) -> Judgement:
        version = f"{self.version}+{interests.fingerprint()}"
        return Judgement(
            judge=self.name, judge_version=version, item_id=it.id, score=0.5, cost_usd=0.01
        )


def fill(lib: Library, n: int) -> None:
    run = lib.start_run("scout", {})
    for k in range(n):
        lib.add_sighting(item(f"arxiv:{k}", title="Agent memory", published=NOW), run)


def test_free_judgements_commit_a_batch_at_a_time_and_paid_ones_one_each(
    lib: Library,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pipeline, "JUDGE_BATCH", 100)
    fill(lib, 250)
    run = lib.start_run("rescore", {})
    seen = commits(lib)
    assert run_judges(lib, [KeywordJudge()], interests(), run) == 250
    assert seen[0] == 3
    seen[0] = 0
    assert run_judges(lib, [PaidJudge()], interests(), run) == 250  # type: ignore[list-item]
    assert seen[0] == 250
    assert run_judges(lib, [KeywordJudge(), PaidJudge()], interests(), run) == 0  # type: ignore[list-item]


def test_a_paid_judgement_is_never_put_in_a_batch(lib: Library) -> None:
    fill(lib, 2)
    run = lib.start_run("rescore", {})
    paid = Judgement(judge="x", judge_version="1", item_id="arxiv:0", score=1, cost_usd=0.01)
    free = Judgement(judge="x", judge_version="1", item_id="arxiv:1", score=1)
    with pytest.raises(ValueError, match="one at a time"):
        lib.add_judgements([free, paid], run)
    with pytest.raises(KeyError):
        lib.add_judgements([free, free.model_copy(update={"item_id": "arxiv:9"})], run)
    with pytest.raises(KeyError):
        lib.add_judgement(free.model_copy(update={"item_id": "arxiv:9"}), run)
    assert lib.db.execute("SELECT COUNT(*) FROM judgements").fetchone()[0] == 0


KILLED = """
import os, sys
from research_scout import pipeline
from research_scout.interests import InterestModel, Problem
from research_scout.interests import InterestModel, Problem
from research_scout.judges.keyword import KeywordJudge
from research_scout.library import Library

class Killed(KeywordJudge):
    n = 0
    def judge(self, item, interests):
        Killed.n += 1
        if Killed.n == int(sys.argv[2]):
            os._exit(9)  # killed: no rollback, no close
        return super().judge(item, interests)

pipeline.JUDGE_BATCH = 100
model = InterestModel(problems=[Problem(id="mem", statement="m", keywords=["agent memory"])])
lib = Library(sys.argv[1])
pipeline.run_judges(lib, [Killed()], model, lib.start_run("rescore", {}))
"""


def test_a_run_killed_in_a_batch_loses_that_batch_and_judges_nothing_twice(
    tmp_path: Path,
) -> None:
    path = tmp_path / "lib.sqlite"
    fill(Library(path), 250)
    script = textwrap.dedent(KILLED)
    done = subprocess.run([sys.executable, "-c", script, str(path), "250"], check=False)
    assert done.returncode == 9
    lib2 = Library(path)
    rows = "SELECT COUNT(*), COUNT(DISTINCT item_id) FROM judgements WHERE judge = 'keyword'"
    assert tuple(lib2.db.execute(rows).fetchone()) == (200, 200)  # the third batch is lost
    model = InterestModel(problems=[Problem(id="mem", statement="m", keywords=["agent memory"])])
    assert run_judges(lib2, [KeywordJudge()], model, lib2.start_run("rescore", {})) == 50
    assert tuple(lib2.db.execute(rows).fetchone()) == (250, 250)


# --- what a run takes next ------------------------------------------------------------------


def test_what_was_used_today_comes_off_the_places_for_links_and_surprises(lib: Library) -> None:
    t, v = seeded(lib, 1)
    v.slot_hours, v.clock = 20, lambda: datetime.now(UTC)

    def places() -> Counter[str]:
        return Counter(why for _, _, why in _vetting_picks(lib, v, t, interests(), "r")[0])

    assert places() == {"threshold": 8, "peer": 6, "exploration": 2}
    run = lib.start_run("scout", {})
    used = {"threshold": 3, "peer": 5, "exploration": 1}
    for why, n in used.items():
        for k in range(n):
            lib.add_sighting(item(f"x:{why}{k}"), run)  # no triage score: not in line itself
            lib.add_escalation(
                run_id=run, item_id=f"x:{why}{k}", from_judge="triage", from_version="x",
                from_score=0.5, to_judge="vet", to_version="x", reason=why, outcome="judged",
            )  # fmt: skip
    assert places() == {"threshold": 5, "peer": 1, "exploration": 1}


def test_a_page_that_failed_when_read_further_goes_behind_the_others(lib: Library) -> None:
    fill(lib, 4)
    run = lib.start_run("rescore", {})
    for _ in range(FAILURES_BEFORE_LAST):
        lib.record_cost(
            run_id=run, model="m", input_tokens=1, output_tokens=1, usd=0.001,
            purpose=READ_MORE, item_id="arxiv:0",
        )  # fmt: skip
    judge: Any = SimpleNamespace(name="triage", version="1", max_items=3, explore_share=0.0)
    picked = select_for_triage(lib, judge, interests(), run)
    assert sorted(i.id for i, _ in picked) == ["arxiv:1", "arxiv:2", "arxiv:3"]


def test_the_newest_posts_of_a_followed_feed_go_first(lib: Library) -> None:
    run = lib.start_run("scout", {})
    # The ids run against the dates, so neither their order nor the one of arrival gives it.
    for k in range(6):
        when = NOW - timedelta(days=(k * 5) % 6)
        lib.add_sighting(item(f"feed:log:{k}", source="feeds", published=when), run)
    for k in range(40):
        lib.add_sighting(item(f"arxiv:{k}", title="Agent memory"), run)
    model = interests().model_copy(
        update={"feeds": [Feed(name="log", url="https://log.example/rss", every_entry=True)]}
    )
    run_judges(lib, [KeywordJudge()], model, run)
    judge: Any = SimpleNamespace(name="triage", version="1", max_items=20, explore_share=0.0)
    picked = [i.id for i, _ in select_for_triage(lib, judge, model, run)]
    assert [i for i in picked if i.startswith("feed:")] == ["feed:log:0", "feed:log:5"]


def test_what_hugging_face_picked_is_not_chosen_twice(lib: Library) -> None:
    run = lib.start_run("scout", {})
    for k in range(40):
        lib.add_sighting(item(f"arxiv:{k}", title="Agent memory"), run)
    # Both a popular repository and one of the picks.
    both = item("github:a/b", extra={"found_by": "popular"})
    lib.add_sighting(both, run)
    lib.add_sighting(both.model_copy(update={"source": "huggingface"}), run)
    lib.add_sighting(item("huggingface:c"), run)
    run_judges(lib, [KeywordJudge()], interests(), run)
    judge: Any = SimpleNamespace(name="triage", version="1", max_items=20, explore_share=0.0)
    picked = [i.id for i, _ in select_for_triage(lib, judge, interests(), run)]
    assert len(picked) == len(set(picked)) == 20
    assert {"github:a/b", "huggingface:c"} <= set(picked)


# --- what the library keeps ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("first", "again"),
    [
        # A scouting round found a page that a feed had brought; a feed points at a paper.
        ({"i": "feed:log:1", "source": "feeds"}, {"source": "scouting"}),
        ({"i": "arxiv:1", "source": "arxiv"}, {"source": "feeds"}),
    ],
)
def test_a_pointer_to_something_known_does_not_change_it(
    lib: Library, first: dict[str, Any], again: dict[str, Any]
) -> None:
    run = lib.start_run("scout", {})
    known = item(**first)
    assert lib.add_sighting(known, run) == (True, False)
    pointer = known.model_copy(update=again | {"abstract": "Other words for it"})
    assert lib.add_sighting(pointer, run) == (False, False)
    assert lib.get_item(known.id) == known
    # Its own source may change it.
    own = known.model_copy(update={"abstract": "A second version"})
    assert lib.add_sighting(own, run) == (False, True)


def test_items_and_top_give_only_what_was_asked_for(lib: Library) -> None:
    run = lib.start_run("scout", {})
    old, new = NOW - timedelta(days=9), NOW
    for i, when in [("arxiv:old", old), ("arxiv:new", new), ("github:new", new)]:
        lib.add_sighting(item(i, published=when), run)
        lib.add_judgement(Judgement(judge="k", judge_version="1", item_id=i, score=0.5), run)
    assert {i.id for i in lib.items(source="arxiv")} == {"arxiv:old", "arxiv:new"}
    week = NOW - timedelta(days=7)
    assert [i.id for i in lib.items(since=week, source="github")] == ["github:new"]
    assert {i.id for i, _ in lib.top("k", since=week)} == {"arxiv:new", "github:new"}


def test_a_repository_that_came_back_keeps_its_mark(lib: Library) -> None:
    run = lib.start_run("scout", {})
    lib.add_sighting(item("github:a/b", extra={"stars": 40, "again": "2026-12"}), run)
    lib.add_sighting(item("github:a/c", extra={"stars": 7}), run)
    assert lib.known_repos() == {"github:a/b": (40, "2026-12"), "github:a/c": (7, "")}


def test_what_escalating_was_worth_and_words_it_does_not_know(lib: Library) -> None:
    fill(lib, 3)
    run = lib.start_run("scout", {})

    def escalate(i: str, outcome: str, reason: str = "threshold", **kw: Any) -> None:
        lib.add_escalation(
            run_id=run, item_id=i, from_judge="t", from_version="1", from_score=0.4,
            to_judge="v", to_version="1", reason=reason, outcome=outcome, **kw,
        )  # fmt: skip

    escalate("arxiv:0", "judged", to_score=0.9, verdict="surface", usd=0.02)
    escalate("arxiv:1", "judged", to_score=0.1, verdict="drop", usd=0.01)
    escalate("arxiv:2", "error", reason="peer")
    assert lib.escalation_summary() == {
        "threshold": {
            "n": 2, "judged": 2, "surfaced": 1, "dropped": 1, "usd": 0.03, "mean_shift": 0.1,
        },
        "peer": {
            "n": 1, "judged": 0, "surfaced": 0, "dropped": 0, "usd": 0.0, "mean_shift": None,
        },
    }  # fmt: skip
    with pytest.raises(ValueError, match="outcome must be"):
        escalate("arxiv:0", "fine")
    with pytest.raises(ValueError, match="event must be"):
        lib.add_delivery_event("arxiv:0", "email", "arrived")


def test_a_cost_is_booked_under_a_number_of_its_own(lib: Library) -> None:
    run = lib.start_run("scout", {})
    booked = [
        lib.record_cost(
            run_id=run, model="m", input_tokens=1, output_tokens=1, usd=usd, purpose="p",
            item_id=None,
        )
        for usd in (0.1, 0.2)
    ]  # fmt: skip
    rows = lib.db.execute("SELECT id, usd FROM costs ORDER BY id").fetchall()
    assert [tuple(r) for r in rows] == list(zip(booked, (0.1, 0.2), strict=True))


def test_only_a_paid_call_without_an_answer_counts_as_failed(lib: Library) -> None:
    fill(lib, 2)
    run = lib.start_run("scout", {})
    for i in ("arxiv:0", "arxiv:1"):
        lib.record_cost(
            run_id=run, model="m", input_tokens=1, output_tokens=1, usd=0.1, purpose="triage",
            item_id=i,
        )  # fmt: skip
    lib.add_judgement(
        Judgement(judge="triage", judge_version="1", item_id="arxiv:0", score=0.5), run
    )
    assert lib.failed_calls("triage") == {"arxiv:1": 1}
