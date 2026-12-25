"""The Scout class and the avatar-scout command (avatar_framework). No network, no key."""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from avatar_framework import Scout, cli
from research_scout.interests import InterestModel, load_interests
from research_scout.models import Item

INTERESTS = InterestModel.model_validate(
    {"problems": [{"id": "tides", "statement": "Better tide forecasts.", "keywords": ["tide"]}]}
)


class Harbour:
    version = "1"

    def __init__(self, name: str = "harbour", error: bool = False) -> None:
        self.name = name
        self.error = error

    def fetch(self, since: datetime, interests: InterestModel) -> list[Item]:
        if self.error:
            raise OSError("down")
        titles = ["A tide gauge", "Tide tables, sold", "Bread"]
        return [
            Item(
                id=f"{self.name}:{n}",
                source=self.name,
                title=title,
                abstract="Sea level readings from one harbour over a year.",
                url=f"https://example.com/{n}",
                published=datetime.now(UTC),
            )
            for n, title in enumerate(titles)
        ]


class Model:
    """Answers both judges: the first item holds up on a real quote, the second is dropped."""

    max_tokens = 1500
    usage_metadata = {"input_tokens": 1000, "output_tokens": 100}

    def __init__(self, model: str = "my-model") -> None:
        self.model = model
        self.calls = 0

    def with_structured_output(self, schema: Any, **_: Any) -> Any:
        parent = self

        class Chain:
            def invoke(self, messages: Any) -> dict[str, Any]:
                parent.calls += 1
                gauge = "gauge" in messages[-1][1]
                if schema.__name__ == "TriageOutput":
                    answer = {"problem_id": "tides", "relevance": 0.9, "merit": 0.8}
                    answer |= {"hook": "Claims a gauge", "reason": "It fits"}
                else:
                    answer = {
                        "problem_id": "tides",
                        "relevance": 0.9,
                        "source_credibility": 0.5,
                        "work_credibility": 0.7,
                        "claims": ["It read the sea level"],
                        "quotes": ["Sea level readings from one harbour"],
                        "red_flags": [],
                        "testable": None,
                        "verdict": "surface" if gauge else "drop",
                        "summary": "A real gauge.",
                    }
                return {"raw": parent, "parsed": schema(**answer), "parsing_error": None}

        return Chain()


def scout(**options: Any) -> Scout:
    given = {"db": ":memory:", "sources": [Harbour()], "evidence": lambda _: ""}
    return Scout(INTERESTS, **(given | options))


def test_without_a_model_the_free_judge_ranks_and_what_does_not_match_is_left_out() -> None:
    with scout() as s:
        assert s.run()["status"] == "ok"
        finds = s.finds()
    assert {f.id for f in finds} == {"harbour:0", "harbour:1"}
    assert finds[0].step == "keyword" and "tide" in finds[0].why


def test_any_chat_model_works_once_it_has_a_price_and_dropped_items_are_not_shown() -> None:
    with scout(model=Model(), price=(1.0, 2.0)) as s:
        s.run()
        finds = s.finds()
        assert (finds[0].id, finds[0].step, finds[0].verdict) == ("harbour:0", "vet", "surface")
        assert "harbour:1" not in {f.id for f in finds}
        assert s.spent() == pytest.approx(s.library.stats()["usd_total"]) and s.spent() > 0


def test_a_short_list_leaves_out_every_dropped_item() -> None:
    class Parts(Harbour):
        def fetch(self, since: datetime, interests: InterestModel) -> list[Item]:
            found = super().fetch(since, interests)
            return [i.model_copy(update={"title": f"Tide, part {n}"}) for n, i in enumerate(found)]

    with scout(sources=[Parts()], model=Model(), price=(1.0, 2.0)) as s:
        s.run()
        assert [f.id for f in s.finds(1)] == []  # the vetter dropped all three


def test_the_cap_stops_the_model_and_not_the_run() -> None:
    model = Model()
    with scout(model=model, price=(1000.0, 1000.0), max_usd=0.01) as s:
        run = s.run()
        assert run["status"] == "ok" and "budget" in run["triage"]["stopped"]
        assert model.calls == 0 and s.finds()


def test_a_second_run_pays_for_nothing_twice(tmp_path: Path) -> None:
    model = Model()
    for _ in range(2):
        with scout(db=tmp_path / "s.sqlite", model=model, price=(1.0, 2.0)) as s:
            s.run()
            calls = model.calls
    assert calls == 3 + 3  # three triaged, three vetted, once


@pytest.mark.parametrize(
    ("model", "says"),
    [
        (Model("unheard-of"), "no price for unheard-of"),
        ("gpt", "<provider>:<name>"),
        (type("NoLimit", (Model,), {"max_tokens": None})(), "set max_tokens"),
    ],
)
def test_a_model_that_cannot_be_capped_is_refused_at_the_start(model: Any, says: str) -> None:
    with pytest.raises(ValueError, match=says):
        scout(model=model)


def test_sources_are_read_side_by_side_and_one_that_fails_does_not_stop_the_others() -> None:
    both = threading.Barrier(2, timeout=10)  # each waits for the other: one by one would hang

    class Waits(Harbour):
        def fetch(self, since: datetime, interests: InterestModel) -> list[Item]:
            both.wait()
            return super().fetch(since, interests)

    with scout(sources=[Waits("a"), Harbour("b", error=True), Waits("c")]) as s:
        run = s.run()
    assert run["errors"] == {"b": "OSError: down"}
    assert {k: c["new"] for k, c in run["counts"].items()} == {"a": 3, "c": 3}


# ---- the command ---------------------------------------------------------------------------------


@pytest.fixture
def here(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.setattr("avatar_framework.scout.SOURCES", {"harbour": Harbour})
    return tmp_path


def test_from_nothing_to_a_rated_find(here: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["init"]) == 0
    assert load_interests(here / "interests.yaml").problems
    text = (here / "interests.yaml").read_text().replace("birdsong,", "tide,")
    (here / "interests.yaml").write_text(text)
    assert cli.main(["run"]) == 0
    out = capsys.readouterr().out
    assert "harbour 3 (3 new)" in out and "avatar-scout rate harbour:0 useful" in out
    assert cli.main(["rate", "harbour:0", "useful"]) == 0
    assert cli.main(["finds"]) == 0
    with Scout("interests.yaml") as s:
        assert s.library.labels() == {"harbour:0": True}
    capsys.readouterr()
    assert cli.main(["finds", "--left-out", "5"]) == 0
    drawn = capsys.readouterr().out
    assert "Bread" in drawn and "Tide" not in drawn  # the one that matched nothing
    assert cli.main(["rate", "harbour:2", "not_useful"]) == 0
    assert cli.main(["score"]) == 0
    out = capsys.readouterr().out
    assert "Finds: 1 of 1" in out and "Left out: 0 of 1" in out and "Too early" in out


@pytest.mark.parametrize(
    ("args", "says"),
    [
        (["run"], "avatar-scout init"),
        (["init", "taken.yaml"], "already there"),
        (["finds", "--interests", "ok.yaml"], "avatar-scout run"),
        (["run", "--interests", "ok.yaml", "--model", "x"], "<provider>:<name>"),
    ],
)
def test_a_mistake_is_answered_with_what_to_do(
    here: Path, capsys: pytest.CaptureFixture[str], args: list[str], says: str
) -> None:
    (here / "taken.yaml").write_text("")
    (here / "ok.yaml").write_text(cli.template())
    with pytest.raises(SystemExit) as end:
        cli.main(args)
    assert end.value.code == 2 and says in capsys.readouterr().err


def test_a_run_in_which_every_source_failed_says_so_to_the_scheduler(
    here: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("avatar_framework.scout.SOURCES", {"harbour": lambda: Harbour(error=True)})
    cli.main(["init"])
    assert cli.main(["run"]) == 1
    assert "harbour failed, the run went on" in capsys.readouterr().out
