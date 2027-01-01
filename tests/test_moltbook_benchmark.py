import json
import sys
from pathlib import Path

import pytest

from research_scout import moltbook_benchmark as bench

CASES = [
    {"text": "Nine plus three?", "publisher": "Ada", "accepted": "12.00", "source": "post-1"},
    {"text": "Four minus four?", "publisher": "Grace", "accepted": "0.00", "source": "post-2"},
]


def test_answer_key_is_complete_before_the_first_puzzle_is_visible(tmp_path: Path) -> None:
    cases, key = tmp_path / "cases.jsonl", tmp_path / "expected.json"
    cases.write_text("\n".join(map(json.dumps, CASES)))
    puzzles = bench.prepare(cases, key, {"one": 3, "two": 1})

    assert next(puzzles) == {"id": 1, "text": CASES[0]["text"]}
    first_key = key.read_text()
    assert json.loads(first_key) == {"readers": {"one": 3, "two": 1}, "puzzles": CASES}
    assert list(puzzles) == [{"id": 2, "text": CASES[1]["text"]}]
    with pytest.raises(FileExistsError):
        next(bench.prepare(cases, key, {"other": 1}))
    assert key.read_text() == first_key


def test_checker_reports_counts_per_reader_and_puzzle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    key, raw = tmp_path / "expected.json", tmp_path / "readings.jsonl"
    key.write_text(json.dumps({"readers": {"one": 3, "two": 1}, "puzzles": CASES}))
    raw.write_text(
        '{"id":2,"reader":"two","answers":["12.00"]}\n'
        '{"id":1,"reader":"one","answers":["12.00","0.00",null]}\n'
        '{"id":2,"reader":"one","answers":["0.00",null,"0.00"]}\n'
        '{"id":1,"reader":"two","answers":[null]}\n'
    )
    monkeypatch.setattr(sys, "argv", ["moltbook_benchmark", "check", str(key), str(raw)])
    bench.main()
    first, second = map(json.loads, capsys.readouterr().out.splitlines())
    assert first == {
        "id": 1,
        **CASES[0],
        "counts": {
            "one": {"right": 1, "wrong": 1, "no_answer": 1},
            "two": {"right": 0, "wrong": 0, "no_answer": 1},
        },
    }
    assert second == {
        "id": 2,
        **CASES[1],
        "counts": {
            "one": {"right": 2, "wrong": 0, "no_answer": 1},
            "two": {"right": 0, "wrong": 1, "no_answer": 0},
        },
    }


@pytest.mark.parametrize(
    ("more", "error"),
    [
        ([], "missing readings for puzzle 2"),
        ([bench.Readings(id=2, reader="one", answers=[])], "wrong number of readings"),
        ([bench.Readings(id=1, reader="one", answers=[None])], "duplicate readings"),
        ([bench.Readings(id=3, reader="one", answers=[None])], "unplanned readings"),
    ],
)
def test_checker_emits_no_report_from_an_incomplete_or_mismatched_run(
    more: list[bench.Readings], error: str
) -> None:
    expected = bench.Expected.model_validate({"readers": {"one": 1}, "puzzles": CASES})
    readings = [bench.Readings(id=1, reader="one", answers=[None]), *more]
    with pytest.raises(ValueError, match=error):
        next(bench.check(expected, readings))
