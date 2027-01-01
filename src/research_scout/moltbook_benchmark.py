"""Freeze a puzzle benchmark's answer key, then check its readings offline."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Annotated, Any, TypeVar

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Nonempty = Annotated[str, StringConstraints(pattern=r"\S")]
Answer = Annotated[str, StringConstraints(pattern=r"^-?[0-9]+\.[0-9]{2}$")]
Positive = Annotated[int, Field(gt=0)]


class Row(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Puzzle(Row):
    text: Nonempty
    publisher: Nonempty
    accepted: Answer
    source: Nonempty


class Expected(Row):
    readers: Annotated[dict[Nonempty, Positive], Field(min_length=1)]
    puzzles: Annotated[list[Puzzle], Field(min_length=1)]  # puzzle IDs are 1-based row numbers


class Readings(Row):
    id: Positive
    reader: Nonempty
    answers: list[Answer | None]  # one entry per planned reading, null means no usable answer


_Row = TypeVar("_Row", bound=Row)


def load_rows(path: Path, model: type[_Row]) -> Iterator[_Row]:
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            try:
                yield model.model_validate_json(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{n}: {exc}") from exc


def prepare(cases: Path, expected_file: Path, readers: dict[str, int]) -> Iterator[dict[str, Any]]:
    expected = Expected(readers=readers, puzzles=list(load_rows(cases, Puzzle)))
    if len({p.text for p in expected.puzzles}) != len(expected.puzzles):
        raise ValueError("duplicate puzzle text")
    # Close the complete answer key before exposing even the first puzzle. A new run needs a new key.
    with expected_file.open("x", encoding="utf-8") as f:
        f.write(expected.model_dump_json(indent=2) + "\n")
    for n, puzzle in enumerate(expected.puzzles, 1):
        yield {"id": n, "text": puzzle.text}


def check(expected: Expected, readings: Iterable[Readings]) -> Iterator[dict[str, Any]]:
    """Recompute counts from collected answers; models and the live solver are not involved."""
    by_puzzle: dict[int, dict[str, dict[str, int]]] = {}
    for row in readings:
        label = f"puzzle {row.id}, reader {row.reader!r}"
        if row.id > len(expected.puzzles) or row.reader not in expected.readers:
            raise ValueError(f"unplanned readings: {label}")
        counts = by_puzzle.setdefault(row.id, {})
        if row.reader in counts:
            raise ValueError(f"duplicate readings: {label}")
        if len(row.answers) != expected.readers[row.reader]:
            raise ValueError(f"wrong number of readings: {label}")
        accepted = expected.puzzles[row.id - 1].accepted
        right = row.answers.count(accepted)
        none = row.answers.count(None)
        counts[row.reader] = {
            "right": right,
            "wrong": len(row.answers) - right - none,
            "no_answer": none,
        }

    # A missing row is incomplete data, not a model that declined to answer.
    for n in range(1, len(expected.puzzles) + 1):
        missing = expected.readers.keys() - by_puzzle.get(n, {}).keys()
        if missing:
            raise ValueError(f"missing readings for puzzle {n}: {', '.join(sorted(missing))}")
    for n, puzzle in enumerate(expected.puzzles, 1):
        yield {"id": n, **puzzle.model_dump(), "counts": by_puzzle[n]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    draft = commands.add_parser("prepare", help="freeze the key and print puzzle-only JSONL")
    draft.add_argument("cases", type=Path)
    draft.add_argument("expected", type=Path)
    draft.add_argument("--reader", nargs=2, action="append", required=True, metavar=("NAME", "N"))
    audit = commands.add_parser("check", help="check raw readings and print per-puzzle results")
    audit.add_argument("expected", type=Path)
    audit.add_argument("readings", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            readers = {name: int(n) for name, n in args.reader}
            if len(readers) != len(args.reader):
                raise ValueError("duplicate reader name")
            rows = prepare(args.cases, args.expected, readers)
        else:
            expected = Expected.model_validate_json(args.expected.read_text(encoding="utf-8"))
            rows = check(expected, load_rows(args.readings, Readings))
        for row in rows:
            print(json.dumps(row, ensure_ascii=False))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
