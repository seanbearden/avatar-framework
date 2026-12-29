"""Every library migration, on a library that already holds data.

The library is one file that only grows, and each migration runs once on it, live. Here the
library is built one migration at a time, with rows in every table before the next one runs.
Everything is taken from `MIGRATIONS` and from the schema they make, so a new migration is
covered without a new test.

A migration and its record are one transaction: stopped anywhere, by a kill or by SQL that
fails, it leaves the library as it was, and the next run starts it over.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any

import conftest
import pytest

from research_scout import library
from research_scout.library import LEGACY, MIGRATIONS, Library
from research_scout.models import Item

Migration = tuple[str, str]
Snapshot = dict[str, tuple[list[str], list[tuple[str, ...]]]]

pytestmark = pytest.mark.usefixtures("real_migrations")

NAMES = [name for name, _ in MIGRATIONS]
INDEX = {name: i for i, name in enumerate(NAMES)}
BROKEN_SQL = "INSERT INTO no_such_table VALUES (1);"

# What the code takes a column added to an existing table to hold in the rows that were there.
# Every added column is checked against the default its migration declares; an entry here also
# pins that default to what the code that reads the column relies on.
CODE_EXPECTS: dict[tuple[str, str], object] = {
    # workshop.py: a pull request without fork and branch was opened before revisions existed.
    ("workshop_prs", "fork"): None,
    ("workshop_prs", "branch"): None,
    ("workshop_prs", "base_sha"): None,
    ("workshop_prs", "issue_number"): None,
    ("workshop_prs", "revisions"): 0,
    ("workshop_prs", "feedback_seen"): None,
    # persona_interview.py reads the answers whose persona_outcome IS NULL.
    ("interview_answers", "persona_outcome"): None,
    ("interview_answers", "persona_detail"): None,
    # timesaver.py: no ticket means no button; no status means not tapped.
    ("timesaver_ideas", "ticket"): None,
    ("timesaver_ideas", "status"): None,
    # moltbook_voice.py: every post from before it was a shelf link.
    ("moltbook_posts", "kind"): "shelf",
    # peers_frameworks.py counts the peers whose framework is not ''.
    ("peers", "framework"): "",
    # interview.py: rows from before the marks were pushed and acknowledged (no burst), and
    # their answers were read with no saved reading to reuse.
    ("interview_questions", "pushed"): 1,
    ("interview_questions", "acked"): 1,
    ("interview_answers", "pushed"): 1,
    ("interview_answers", "reading"): None,
}


# ---- SQL and schema ----------------------------------------------------------------------


def bare(sql: str) -> str:
    """A statement without its comments, spacing or semicolon."""
    return " ".join(re.sub(r"--[^\n]*", "", sql).split()).rstrip("; ")


def statements(sql: str) -> list[str]:
    out: list[str] = []
    buffer = ""
    for part in sql.split(";"):
        buffer += part + ";"
        if sqlite3.complete_statement(buffer):
            if bare(buffer):
                out.append(buffer)
            buffer = ""
    return out


def tables(db: sqlite3.Connection) -> list[str]:
    rows = db.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")
    return [r[0] for r in rows]


def columns(db: sqlite3.Connection, table: str) -> list[sqlite3.Row]:
    return db.execute(f'PRAGMA table_info("{table}")').fetchall()


def schema(db: sqlite3.Connection) -> list[tuple[str, ...]]:
    rows = db.execute("SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY type, name")
    return [tuple(map(str, r)) for r in rows]


def snapshot(db: sqlite3.Connection) -> Snapshot:
    """Every table's columns and rows. Values are kept as repr, so 1, 1.0 and '1' differ."""
    out: Snapshot = {}
    cursor = db.cursor()
    cursor.row_factory = None  # plain tuples: there are many rows to go through
    for table in tables(db):
        cursor.execute(f'SELECT rowid, * FROM "{table}" ORDER BY rowid')  # noqa: S608
        names = [d[0] for d in cursor.description[1:]]
        out[table] = (names, [tuple(map(repr, r)) for r in cursor])
    return out


def look(path: Path) -> tuple[list[tuple[str, ...]], Snapshot]:
    with opened(path) as db:
        return schema(db), snapshot(db)


@contextmanager
def opened(path: Path) -> Iterator[sqlite3.Connection]:
    """The file as it is: no migration runs."""
    db = sqlite3.connect(str(path))
    db.row_factory = sqlite3.Row
    try:
        yield db
    finally:
        db.close()


@contextmanager
def code_with(migrations: list[Migration]) -> Iterator[None]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(library, "MIGRATIONS", migrations)
        yield


def run(path: Path, migrations: list[Migration]) -> None:
    """Open the library with code that has these migrations, and close it."""
    with code_with(migrations):
        Library(path).close()


def upto(name: str, sql: str | None = None) -> list[Migration]:
    """The code's migrations up to and including `name`, optionally with other SQL for it."""
    i = INDEX[name]
    return [*MIGRATIONS[:i], (name, MIGRATIONS[i][1] if sql is None else sql)]


@cache
def state(path: Path) -> tuple[list[tuple[str, ...]], Snapshot]:
    """`look` at a file in `states`, which never changes. Not to be written to."""
    return look(path)


# ---- rows --------------------------------------------------------------------------------

ODD_TEXT = (
    'O\'Brien said "no"; DROP TABLE items; --',
    "",
    "üñíçødé 漢字 🧪 ‮ right-to-left",
    "line one\nline two\ttab \\ back % _",
    "nul\x00inside",
    "NULL",
    "0012",
    "long " * 200,
)
ODD_INTEGERS = (0, -1, 2**53 + 1, 1)
ODD_REALS = (-0.0, -1.5, 1e-300, 1e15 + 0.5)


def parents_first(db: sqlite3.Connection, names: list[str]) -> list[str]:
    out: list[str] = []

    def visit(table: str) -> None:
        if table in out:
            return
        for key in db.execute(f'PRAGMA foreign_key_list("{table}")'):
            if key["table"] != table:
                visit(key["table"])
        out.append(table)

    for name in names:
        visit(name)
    return [t for t in out if t in names]


def add_rows(db: sqlite3.Connection, table: str, batch: int) -> None:
    """Three rows: odd values, NULL wherever it is allowed, and odd values again. A column with
    a foreign key points at a row of its parent; a key column's values never repeat."""
    info = columns(db, table)
    unique = {c["name"] for c in info if c["pk"]}
    for index in db.execute(f'PRAGMA index_list("{table}")').fetchall():
        if index["unique"]:
            unique |= {r["name"] for r in db.execute(f'PRAGMA index_info("{index["name"]}")')}
    keys = {k["from"]: k for k in db.execute(f'PRAGMA foreign_key_list("{table}")')}
    for row in range(3):
        values: list[Any] = []
        for i, column in enumerate(info):
            name, kind, turn = column["name"], column["type"].upper(), batch + row + i
            if row == 1 and not column["notnull"] and not column["pk"]:
                values.append(None)
            elif name in keys:
                parent = keys[name]["table"]
                to = keys[name]["to"] or next(c["name"] for c in columns(db, parent) if c["pk"])
                found = db.execute(f'SELECT "{to}" FROM "{parent}" ORDER BY rowid').fetchall()  # noqa: S608
                values.append(found[(batch + row) % len(found)][0])
            elif kind == "INTEGER":
                number = batch * 10 + row * 2 + 1
                values.append(number if name in unique else ODD_INTEGERS[turn % 4])
            elif kind == "REAL":
                number = batch * 10 + row + 0.25
                values.append(number if name in unique else ODD_REALS[turn % 4])
            else:
                assert kind == "TEXT", f"teach add_rows the type of {table}.{name}: {kind!r}"
                odd = ODD_TEXT[turn % len(ODD_TEXT)]
                values.append(f"{odd} #{batch}.{row}" if name in unique else odd)
        marks = ",".join("?" * len(values))
        db.execute(f'INSERT INTO "{table}" VALUES ({marks})', values)  # noqa: S608


def fill(path: Path, seen: dict[str, int], batch: int) -> None:
    """Rows for every table that is new, or has columns it did not have at the last fill."""
    with opened(path) as db:
        db.execute("PRAGMA foreign_keys = ON")
        ours = [t for t in tables(db) if t != "schema_migrations" and not t.startswith("sqlite_")]
        changed = [t for t in ours if seen.get(t) != len(columns(db, t))]
        with db:
            for table in parents_first(db, changed):
                add_rows(db, table, batch)
                seen[table] = len(columns(db, table))


@pytest.fixture(scope="module")
def states(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    """states[i] is the library just before migration i, with rows in every table; the last
    one has had them all. Tests copy these files and never open them for writing."""
    root = tmp_path_factory.mktemp("states")
    live = root / "live.sqlite"
    run(live, [])
    seen: dict[str, int] = {}
    out: list[Path] = []
    for i in range(len(MIGRATIONS) + 1):
        out.append(Path(shutil.copy(live, root / f"{i}.sqlite")))
        if i < len(MIGRATIONS):
            run(live, MIGRATIONS[: i + 1])
            fill(live, seen, batch=i)
    return out


def copy(source: Path, tmp_path: Path) -> Path:
    return Path(shutil.copy(source, tmp_path / "library.sqlite"))


# ---- checks ------------------------------------------------------------------------------


def check_clean(db: sqlite3.Connection) -> None:
    assert [r[0] for r in db.execute("PRAGMA integrity_check")] == ["ok"]
    assert db.execute("PRAGMA foreign_key_check").fetchall() == []


def check_upgrade(before: Snapshot, db: sqlite3.Connection, applied: list[str]) -> Snapshot:
    """Every row and value from before is still there, columns added to a table hold their
    default, new tables are empty, and exactly `applied` was recorded on top. Returns what the
    library holds now."""
    after = snapshot(db)
    check_clean(db)
    for table, (names, rows) in after.items():
        if table not in before:
            if table not in ("schema_migrations", "sqlite_sequence"):
                assert rows == [], f"{table} is new and not empty"
            continue
        old_names, old_rows = before[table]
        assert names[: len(old_names)] == old_names, table
        width = len(old_names) + 1  # the rowid comes first
        if table == "schema_migrations":
            assert [r for r in rows if r in old_rows] == old_rows
            new = [r[1] for r in rows if r not in old_rows]
            assert sorted(new) == sorted(map(repr, applied))
            continue
        assert [r[:width] for r in rows] == old_rows, f"rows of {table} changed"
        defaults = []
        for column in columns(db, table)[len(old_names) :]:
            declared = column["dflt_value"]
            value = None if declared is None else db.execute(f"SELECT {declared}").fetchone()[0]  # noqa: S608
            key = (table, column["name"])
            assert value == CODE_EXPECTS.get(key, value), key
            defaults.append(repr(value))
        assert all(list(r[width:]) == defaults for r in rows), table
    assert set(before) <= set(after), "a table is gone"
    return after


def check_finished(path: Path, states: list[Path], name: str) -> None:
    """The library is as if `name` had run in one go."""
    with opened(path) as db:
        after = check_upgrade(state(states[INDEX[name]])[1], db, [name])
        assert schema(db) == state(states[INDEX[name] + 1])[0]
    run(path, upto(name))  # and the run after that applies nothing
    with opened(path) as db:
        assert snapshot(db) == after


# ---- each migration on data --------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_a_migration_keeps_what_the_library_holds(
    name: str, states: list[Path], tmp_path: Path
) -> None:
    path = copy(states[INDEX[name]], tmp_path)
    before = state(states[INDEX[name]])[1]
    for table, (_, rows) in before.items():
        if table not in ("schema_migrations", "sqlite_sequence"):
            assert len(rows) >= 3, f"no rows in {table}"
    run(path, upto(name))
    check_finished(path, states, name)


def test_every_column_the_code_has_expectations_of_is_added_by_a_migration(
    states: list[Path],
) -> None:
    added: set[tuple[str, str]] = set()
    for earlier, later in zip(states, states[1:], strict=False):
        old, new = state(earlier)[1], state(later)[1]
        added |= {(t, c) for t, (names, _) in old.items() for c in set(new[t][0]) - set(names)}
    # The public copy has no tables of the lanes that stay private.
    here = set(state(states[-1])[1])
    assert {(t, c) for t, c in CODE_EXPECTS if t in here} <= added


# ---- a migration that does not finish ----------------------------------------------------


def killed(path: Path, migrations: list[Migration], at: str) -> None:
    """Open the library in another process and SIGKILL it while it runs the statement `at`
    (compared without comments; a prefix is enough)."""
    child = os.fork()
    if child == 0:
        try:
            connect = sqlite3.connect

            def connect_and_watch(*args: Any, **kwargs: Any) -> sqlite3.Connection:
                db = connect(*args, **kwargs)
                inside = False

                def watch(sql: str) -> None:
                    nonlocal inside
                    if not bare(sql):
                        return  # SQLite traces its own work within a statement as a comment
                    if inside:
                        os._exit(2)  # it finished, so the kill would have come too late
                    inside = bare(sql).startswith(at)
                    if inside and at == "COMMIT":  # too short for the progress handler
                        os.kill(os.getpid(), signal.SIGKILL)

                def die() -> None:
                    if inside:
                        os.kill(os.getpid(), signal.SIGKILL)

                # Set before the statement starts: one set while it runs does not reach it.
                db.set_progress_handler(die, 5)
                db.set_trace_callback(watch)
                return db

            sqlite3.connect = connect_and_watch  # in the child only
            run(path, migrations)
        finally:
            os._exit(1)  # reached only when the kill did not happen
    _, status = os.waitpid(child, 0)
    assert os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGKILL, "it was not killed"


def finish_after_each_stop(
    name: str,
    stop: Callable[[Path, list[str], int], None],
    states: list[Path],
    tmp_path: Path,
) -> None:
    """Stop the migration after 0, 1, ... all of its statements, then run it again."""
    parts = statements(MIGRATIONS[INDEX[name]][1])
    for done in range(len(parts) + 1):
        path = copy(states[INDEX[name]], tmp_path)
        stop(path, parts, done)
        with opened(path) as db:
            check_clean(db)
            assert (schema(db), snapshot(db)) == state(states[INDEX[name]]), done
        run(path, upto(name))
        check_finished(path, states, name)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork to kill a process")
@pytest.mark.parametrize("name", NAMES)
def test_a_killed_migration_is_finished_by_the_next_run(
    name: str, states: list[Path], tmp_path: Path
) -> None:
    def kill(path: Path, parts: list[str], done: int) -> None:
        # During the next statement, or, when all of them ran, with the record not yet committed.
        at = bare(parts[done]) if done < len(parts) else "COMMIT"
        killed(path, upto(name), at)

    finish_after_each_stop(name, kill, states, tmp_path)


@pytest.mark.parametrize("name", NAMES)
def test_a_failed_migration_is_finished_by_the_next_run(
    name: str, states: list[Path], tmp_path: Path
) -> None:
    def fail(path: Path, parts: list[str], done: int) -> None:
        broken = "\n".join([*parts[:done], BROKEN_SQL, *parts[done:]])
        with pytest.raises(sqlite3.OperationalError, match="no_such_table"):
            run(path, upto(name, broken))

    # The next run has the mended SQL (or a disk with room again).
    finish_after_each_stop(name, fail, states, tmp_path)


@pytest.mark.parametrize("name", NAMES)
def test_after_a_failed_migration_the_code_from_before_it_opens_the_library(
    name: str, states: list[Path], tmp_path: Path
) -> None:
    path = copy(states[INDEX[name]], tmp_path)
    before = state(states[INDEX[name]])[1]
    broken = f"{MIGRATIONS[INDEX[name]][1]}\n{BROKEN_SQL}"  # everything ran, then it failed
    with pytest.raises(sqlite3.OperationalError, match="no_such_table"):
        run(path, upto(name, broken))
    run(path, MIGRATIONS[: INDEX[name]])
    with opened(path) as db:
        check_clean(db)
        after = snapshot(db)
    for table, (names, rows) in before.items():
        width = len(names) + 1
        assert [r[:width] for r in after[table][1]] == rows, table


# ---- newer libraries, older libraries, the two naming styles -----------------------------


def test_code_without_the_newest_migrations_changes_nothing(
    states: list[Path], tmp_path: Path
) -> None:
    path = copy(states[-1], tmp_path)
    before = state(states[-1])[1]
    for i in range(len(MIGRATIONS)):
        run(path, MIGRATIONS[:i])
        assert look(path)[1] == before, f"code from before {NAMES[i]}"


def test_a_library_from_a_newer_version_opens_and_is_written_to(
    states: list[Path], tmp_path: Path
) -> None:
    """It opens without a word: the unknown record is left alone, and counts in
    schema_version(). Columns and tables the code does not know keep their defaults."""
    path = copy(states[-1], tmp_path)
    with opened(path) as db:
        known = [t for t in tables(db) if t != "schema_migrations" and not t.startswith("sqlite_")]
    newer = "CREATE TABLE from_the_future (id INTEGER PRIMARY KEY);\n" + "\n".join(
        f"ALTER TABLE {t} ADD COLUMN from_the_future TEXT NOT NULL DEFAULT 'new';" for t in known
    )
    run(path, [*MIGRATIONS, ("20990101T0000_future", newer)])
    before = look(path)[1]

    lib = Library(path)
    assert lib.schema_version() == len(MIGRATIONS) + 1
    assert "20990101T0000_future" in lib.applied_migrations()
    assert look(path)[1] == before
    item = Item(
        id="arxiv:2701.00001",
        source="arxiv",
        title="t",
        abstract="a",
        authors=[],
        categories=[],
        url="https://example.org",
        published=datetime(2027, 1, 1, tzinfo=UTC),
    )
    run_id = lib.start_run("scout", {})
    assert lib.add_sighting(item, run_id) == (True, False)
    lib.add_feedback(item.id, "useful")
    lib.add_delivery_event(item.id, "telegram", "sent")
    lib.set_cursor("arxiv", "next")
    lib.finish_run(run_id, "ok", {})
    assert lib.get_item(item.id) is not None
    row = lib.db.execute("SELECT from_the_future FROM items WHERE id = ?", (item.id,)).fetchone()
    assert row[0] == "new"
    lib.close()
    with opened(path) as db:
        check_clean(db)


def test_an_empty_and_a_grown_library_end_with_the_same_schema(
    states: list[Path], tmp_path: Path
) -> None:
    fresh = tmp_path / "fresh.sqlite"
    Library(fresh).close()
    assert look(fresh)[0] == state(states[-1])[0]


@pytest.mark.parametrize("count", range(1, len(LEGACY) + 1))
def test_a_numbered_library_with_data_is_upgraded(
    count: int, states: list[Path], tmp_path: Path
) -> None:
    path = copy(states[numbered(count)], tmp_path)
    number_it(path, count)
    before = look(path)[1]
    del before["schema_version"]
    Library(path).close()
    with opened(path) as db:
        check_upgrade(before, db, [])
        assert schema(db) == state(states[-1])[0]
        recorded = [r[0] for r in db.execute("SELECT name FROM schema_migrations ORDER BY name")]
    assert recorded == sorted({*NAMES, *LEGACY[:count]})


def numbered(count: int) -> int:
    """How many of the first `count` numbered migrations this code has. The public copy leaves
    some out, so a position in MIGRATIONS cannot be taken from the number."""
    return sum(name in INDEX for name in LEGACY[:count])


def number_it(path: Path, count: int) -> None:
    """Record the first `count` migrations the way code from before names did."""
    with opened(path) as db, db:
        db.execute("DROP TABLE schema_migrations")
        db.execute("CREATE TABLE schema_version (version INTEGER NOT NULL)")
        db.executemany("INSERT INTO schema_version VALUES (?)", [(n,) for n in range(1, count + 1)])


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork to kill a process")
def test_a_killed_conversion_of_a_numbered_library_is_done_by_the_next_run(
    states: list[Path], tmp_path: Path
) -> None:
    path = copy(states[numbered(len(LEGACY))], tmp_path)
    number_it(path, len(LEGACY))
    killed(path, MIGRATIONS, "DROP TABLE schema_version")
    run(path, MIGRATIONS)
    with opened(path) as db:
        check_clean(db)
        assert schema(db) == state(states[-1])[0]


def test_a_new_numbered_file_runs_on_a_grown_library_after_the_dated_ones(
    states: list[Path], tmp_path: Path
) -> None:
    """By name it sorts before every dated migration, so an empty library runs it there; a
    live one, which has the dated ones already, runs it last. It is applied either way."""
    extra = ("0016_extra", "CREATE TABLE extra (id INTEGER PRIMARY KEY);")
    together = sorted([*MIGRATIONS, extra])
    assert together.index(extra) == numbered(len(LEGACY))  # before every dated one
    path = copy(states[-1], tmp_path)
    before = state(states[-1])[1]
    run(path, together)
    fresh = tmp_path / "fresh.sqlite"
    run(fresh, together)
    with opened(path) as db:
        check_upgrade(before, db, [extra[0]])
        assert schema(db) == look(fresh)[0]


def test_a_library_copied_for_a_test_is_the_one_the_migrations_make(tmp_path: Path) -> None:
    """tests/conftest.py gives every other test a copy. Here, the same tables both ways."""

    def tables(lib: Library) -> list[tuple[str, ...]]:
        rows = lib.db.execute("SELECT type, name, sql FROM sqlite_master ORDER BY name").fetchall()
        return [tuple(r) for r in rows]

    real = Library(tmp_path / "real.sqlite")
    copied = Library.__new__(Library)
    copied.db = sqlite3.connect(tmp_path / "copied.sqlite")
    conftest._migrate_by_copy(copied)
    assert tables(copied) == tables(real)
    assert copied.applied_migrations() == real.applied_migrations() == set(NAMES)
    copied.close()
    real.close()
