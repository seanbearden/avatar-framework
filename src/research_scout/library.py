"""The library: everything the scout has seen and every judgement made about it.

Design rules, because this is what the avatar grows on:

* **Append-only facts.** Items are upserted, but sightings (who found it, when) and judgements
  (who scored it, with which version) are only ever inserted. Old judgements stay, so a new judge
  can be compared with an old one on the same items, and any derived view can be rebuilt.
* **Provenance on every row.** Each judgement names its component and version and the run that
  produced it; each run stores the config it ran with.
* **Named migrations, one file each.** A schema change is a new file in `migrations/`, named
  `<UTC date>T<time>_<what>.sql` (for example `20261219T1900_arena_prices.sql`). A file is
  never edited once merged. `Library()` applies, in name order, every migration the file has
  not recorded by name, so two pull requests that each add a migration do not conflict and
  it does not matter which merges first. For that to hold, a migration must not depend on
  another that could merge after it: create your own tables, do not alter someone else's
  in the same week.
* **One file, standard SQL.** SQLite locally (no server, easy to copy and inspect). The schema
  avoids SQLite-only features so it maps onto BigQuery tables in the GCP step.
"""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from collections.abc import Iterable, Iterator
from datetime import UTC, date, datetime, timedelta
from importlib import resources
from pathlib import Path
from typing import Any, NamedTuple

from .caps import OWN_BUDGET
from .models import Item, Judgement

MIGRATIONS_PACKAGE = "research_scout.migrations"
# The migrations that were numbered 1..15 in a list in this file, in that order. A library
# written before migrations had names records only how many of them it had applied.
LEGACY = (
    "0001_core",
    "0002_ingested_logs",
    "0003_escalations",
    "0004_deliveries",
    "0005_notebook",
    "0006_vision",
    "0007_vision_links",
    "0008_prompt_candidates",
    "0009_people",
    "0010_peers",
    "0011_interview",
    "0012_workshop",
    "0013_coach",
    "0014_timesaver",
    "0015_workshop_talks",
)
NAME = re.compile(r"^(?:\d{4}|\d{8}T\d{4})_[a-z0-9_]+$")


def on_trial(payload: str | dict[str, Any] | None) -> bool:
    """Is this judgement a trial of another model or prompt (the arena, a challenger)?

    Such a row carries `"arena": true` or `"challenge": true` in its payload. It is kept for
    the comparison it was made for and decides nothing else."""
    if not payload:
        return False
    if isinstance(payload, str):
        if '"arena"' not in payload and '"challenge"' not in payload:
            return False
        try:
            payload = json.loads(payload)
        except ValueError:
            return False
    return isinstance(payload, dict) and bool(payload.get("arena") or payload.get("challenge"))


def load_migrations() -> list[tuple[str, str]]:
    """Every migration as (name, sql), in name order. One file each, in migrations/."""
    out: list[tuple[str, str]] = []
    for entry in resources.files(MIGRATIONS_PACKAGE).iterdir():
        if entry.name.endswith(".sql"):
            out.append((entry.name[: -len(".sql")], entry.read_text(encoding="utf-8")))
    return sorted(out)


MIGRATIONS: list[tuple[str, str]] = load_migrations()


FEEDBACK_KINDS = frozenset({"useful", "not_useful", "knew_it", "wrong"})
# "no_evidence": the item's README or paper could not be fetched, so it was not vetted this
# run and waits for the next (pipeline.run_vetting).
# "no_answer": the model's service was down or out of credit, which says nothing about the item.
ESCALATION_OUTCOMES = frozenset({"judged", "refused_budget", "error", "no_answer", "no_evidence"})
DELIVERY_EVENTS = frozenset({"claimed", "sent", "failed", "unknown"})
# In `peer_exchanges e`: the avatar read this in a post it had looked up itself (moltbook.py),
# and nobody sent it.
FOUND_BY_READING = (
    "e.direction = 'read' AND (json_extract(e.detail, '$.how') = 'following' "
    "OR json_extract(e.detail, '$.how') LIKE 'search:%')"
)


def _now() -> str:
    return datetime.now(UTC).isoformat()


class Waiting(NamedTuple):
    """An item no judgement of a judge version has seen, as the choosing sees it: what it is
    ranked, filtered and drawn by, without its title, abstract or authors. `get_items` loads
    the ones chosen."""

    id: str
    source: str
    published: datetime


class Library:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.migrate()

    # ---- schema --------------------------------------------------------------------------

    def applied_migrations(self) -> set[str]:
        """Names of the migrations this file has had applied. A file from before migrations
        had names is converted here, once: it recorded a count, and that count is the first
        so-many legacy migrations."""
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations "
            "(name TEXT PRIMARY KEY, applied_at TEXT NOT NULL)"
        )
        legacy = self.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_version'"
        ).fetchone()
        if legacy:
            n = int(self.db.execute("SELECT MAX(version) FROM schema_version").fetchone()[0] or 0)
            with self.db:
                self.db.executemany(
                    "INSERT OR IGNORE INTO schema_migrations VALUES (?, ?)",
                    [(name, _now()) for name in LEGACY[:n]],
                )
                self.db.execute("DROP TABLE schema_version")
        return {r[0] for r in self.db.execute("SELECT name FROM schema_migrations")}

    def schema_version(self) -> int:
        """How many migrations have been applied."""
        return len(self.applied_migrations())

    def migrate(self) -> int:
        applied = self.applied_migrations()
        for name, sql in MIGRATIONS:
            if name in applied:
                continue
            # The script and its record are one transaction: a process killed in the middle, or
            # SQL that fails, leaves the library as it was, and the next open starts it over.
            # A migration therefore holds no BEGIN, COMMIT or VACUUM of its own.
            record = f"INSERT INTO schema_migrations VALUES ('{name}', '{_now()}');"
            try:
                self.db.executescript(f"BEGIN IMMEDIATE;\n{sql}\n;{record}\nCOMMIT;")
            except BaseException:
                self.db.rollback()
                raise
        return self.schema_version()

    def close(self) -> None:
        self.db.close()

    # ---- runs ----------------------------------------------------------------------------

    def start_run(self, kind: str, config: dict[str, Any]) -> str:
        run_id = f"{kind}-{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:12]}"
        with self.db:
            self.db.execute(
                "INSERT INTO runs (id, kind, started_at, status, config) VALUES (?,?,?,?,?)",
                (run_id, kind, _now(), "running", json.dumps(config, sort_keys=True)),
            )
        return run_id

    def finish_run(self, run_id: str, status: str, summary: dict[str, Any]) -> None:
        with self.db:
            self.db.execute(
                "UPDATE runs SET finished_at=?, status=?, summary=? WHERE id=?",
                (_now(), status, json.dumps(summary, sort_keys=True, default=str), run_id),
            )

    # ---- items and sightings -------------------------------------------------------------

    def add_sighting(self, item: Item, run_id: str) -> tuple[bool, bool]:
        """Store an item as seen in this run. Returns (is_new, content_changed)."""
        h = item.content_hash()
        now = _now()
        prev = self.db.execute("SELECT content_hash FROM items WHERE id=?", (item.id,)).fetchone()
        is_new = prev is None
        pointer = item.source == "scouting" or (
            item.id.startswith("arxiv:") and item.source != "arxiv"
        )
        if prev is not None and pointer:
            # Another source pointing at a paper the library has. The paper stays as it is: two
            # sources wording one abstract differently would make it changed, and paid for, daily.
            # So does anything a scouting round found that was here already.
            h = prev["content_hash"]
        changed = (not is_new) and prev["content_hash"] != h
        row = (
            item.source,
            item.title,
            item.abstract,
            json.dumps(item.authors),
            json.dumps(item.categories),
            item.url,
            item.published.astimezone(UTC).isoformat(),
            json.dumps(item.extra, sort_keys=True, default=str),
            h,
        )
        with self.db:
            if is_new:
                self.db.execute(
                    "INSERT INTO items (source, title, abstract, authors, categories, url, "
                    "published, extra, content_hash, id, first_seen, updated_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (*row, item.id, now, now),
                )
            elif changed:
                self.db.execute(
                    "UPDATE items SET source=?, title=?, abstract=?, authors=?, categories=?, "
                    "url=?, published=?, extra=?, content_hash=?, updated_at=? WHERE id=?",
                    (*row, now, item.id),
                )
            self.db.execute(
                "INSERT INTO sightings (item_id, source, run_id, seen_at, content_hash, is_new, "
                "changed) VALUES (?,?,?,?,?,?,?)",
                (item.id, item.source, run_id, now, h, int(is_new), int(changed)),
            )
            # The source itself was read, unless this only points at something: another source's
            # copy of a known item, a link another agent sent, a scouting round's note on a page.
            if not (item.source == "peers" or item.id.startswith("scouting:")) and (
                is_new or not pointer
            ):
                pushed = str(item.extra.get("pushed_at") or "")[:10] or None
                self._fetched(item.id, now, updated=pushed, changed=changed)
        return is_new, changed

    def note_fetch(self, item_id: str, at: str, *, kind: str, mark: str) -> None:
        """The item's evidence was fetched (dates.py). Other words than the last fetch of the same
        kind brought are a change; the first fetch has nothing to be compared with."""
        with self.db:
            prev = self.db.execute(
                "SELECT kind, mark FROM item_fetches WHERE item_id=?", (item_id,)
            ).fetchone()
            changed = prev is not None and prev["kind"] == kind and prev["mark"] != mark
            self._fetched(item_id, at, changed=changed, kind=kind, mark=mark)

    def _fetched(
        self,
        item_id: str,
        at: str,
        *,
        updated: str | None = None,
        changed: bool = False,
        kind: str = "",
        mark: str = "",
    ) -> None:
        """Part of the caller's transaction."""
        self.db.execute(
            "INSERT INTO item_fetches (item_id, fetched_at, updated, changed_at, kind, mark) "
            "VALUES (?,?,?,?,?,?) ON CONFLICT(item_id) DO UPDATE SET "
            "fetched_at = MAX(fetched_at, excluded.fetched_at), "
            "updated = COALESCE(excluded.updated, updated), "
            "changed_at = COALESCE(excluded.changed_at, changed_at), "
            "kind = CASE WHEN excluded.mark = '' THEN kind ELSE excluded.kind END, "
            "mark = CASE WHEN excluded.mark = '' THEN mark ELSE excluded.mark END",
            (item_id, at, updated, at if changed else None, kind, mark),
        )

    @staticmethod
    def _item(row: sqlite3.Row) -> Item:
        return Item(
            id=row["id"],
            source=row["source"],
            title=row["title"],
            abstract=row["abstract"],
            authors=json.loads(row["authors"]),
            categories=json.loads(row["categories"]),
            url=row["url"],
            published=datetime.fromisoformat(row["published"]),
            extra=json.loads(row["extra"]),
        )

    def get_item(self, item_id: str) -> Item | None:
        row = self.db.execute("SELECT * FROM items WHERE id=?", (item_id,)).fetchone()
        return self._item(row) if row else None

    def known_repos(self, source: str = "github") -> dict[str, tuple[int | None, str]]:
        """Every repository the library has from a source: its stars when it was last read, and the `again`
        mark of a repository that came back (sources/github.py), "" for the others. One a scouting
        round brought first counts by its id."""
        rows = self.db.execute(
            "SELECT id, json_extract(extra, '$.stars') AS stars, "
            "json_extract(extra, '$.again') AS again FROM items WHERE source=? OR id LIKE ? || ':%'",
            (source, source),
        )
        return {r["id"]: (r["stars"], r["again"] or "") for r in rows}

    def papers_of(self, days: Iterable[date]) -> dict[date, frozenset[str]]:
        """The arXiv papers the library has of each day they were sent in (UTC). A day of which
        the arXiv source brought none was never read, and is left out."""
        out = {}
        for day in days:
            rows = self.db.execute(
                "SELECT id, source FROM items WHERE id LIKE 'arxiv:%' "
                "AND published >= ? AND published < ?",
                (day.isoformat(), (day + timedelta(days=1)).isoformat()),
            ).fetchall()
            if any(r["source"] == "arxiv" for r in rows):
                out[day] = frozenset(r["id"] for r in rows)
        return out

    def popular_ids(self) -> frozenset[str]:
        """The repositories the popular scan and the narrow searches brought (sources/github.py)."""
        rows = self.db.execute(
            "SELECT id FROM items WHERE source='github' "
            "AND json_extract(extra, '$.found_by') IN ('popular', 'small')"
        )
        return frozenset(r["id"] for r in rows)

    def brought_by(self, source: str) -> frozenset[str]:
        """Everything a source brought, items another source had brought before included."""
        rows = self.db.execute("SELECT DISTINCT item_id FROM sightings WHERE source=?", (source,))
        return frozenset(r["item_id"] for r in rows)

    def found_links(self) -> frozenset[str]:
        """Links of other agents that none of them sent: the avatar saw them in posts it looked up
        itself, by a search or in the feed of those it follows (moltbook.py)."""
        rows = self.db.execute(
            "SELECT c.item_id FROM peer_claims c JOIN peer_exchanges e ON e.id = c.exchange_id "
            f"GROUP BY c.item_id HAVING MIN(COALESCE({FOUND_BY_READING}, 0)) = 1"
        )
        return frozenset(r["item_id"] for r in rows)

    def ids_by_url(self) -> dict[str, str]:
        """The id of the first item at each address."""
        rows = self.db.execute("SELECT url, id FROM items ORDER BY first_seen DESC, id DESC")
        return {r["url"]: r["id"] for r in rows}

    def picked_ids(self) -> frozenset[str]:
        """What Hugging Face brought or picked out (sources/huggingface.py), papers the arXiv
        source had already brought included: those have a sighting from both."""
        return self.brought_by("huggingface")

    def items(self, *, since: datetime | None = None, source: str | None = None) -> Iterator[Item]:
        sql, args = "SELECT * FROM items WHERE 1=1", []
        if since is not None:
            sql += " AND published >= ?"
            args.append(since.astimezone(UTC).isoformat())
        if source is not None:
            sql += " AND source = ?"
            args.append(source)
        for row in self.db.execute(sql + " ORDER BY published DESC", args):
            yield self._item(row)

    def get_items(self, ids: Iterable[str]) -> list[Item]:
        """These items, in this order; an id the library does not have is left out."""
        wanted = list(ids)
        found: dict[str, Item] = {}
        for start in range(0, len(wanted), 500):
            chunk = wanted[start : start + 500]
            marks = ",".join("?" * len(chunk))
            for row in self.db.execute(f"SELECT * FROM items WHERE id IN ({marks})", chunk):
                found[row["id"]] = self._item(row)
        return [found[i] for i in wanted if i in found]

    @staticmethod
    def _unjudged_sql(columns: str, since: datetime | None) -> tuple[str, list[Any]]:
        sql = (
            f"SELECT {columns} FROM items i WHERE NOT EXISTS (SELECT 1 FROM judgements j "
            "WHERE j.item_id=i.id AND j.judge=? AND j.judge_version=? "
            "AND j.content_hash=i.content_hash)"
        )
        args: list[Any] = []
        if since is not None:
            sql += " AND i.published >= ?"
            args.append(since.astimezone(UTC).isoformat())
        return sql + " ORDER BY i.published DESC", args

    def unjudged(
        self, judge: str, version: str, *, since: datetime | None = None
    ) -> Iterator[Item]:
        """Items whose current content has no judgement from this judge version."""
        sql, args = self._unjudged_sql("i.*", since)
        for row in self.db.execute(sql, [judge, version, *args]):
            yield self._item(row)

    def waiting(
        self, judge: str, version: str, *, since: datetime | None = None
    ) -> Iterator[Waiting]:
        """The same items as `unjudged`, in the same order, without their text: what a caller
        that chooses among the whole library holds of each, instead of every abstract."""
        sql, args = self._unjudged_sql("i.id, i.source, i.published", since)
        for row in self.db.execute(sql, [judge, version, *args]):
            yield Waiting(row[0], row[1], datetime.fromisoformat(row[2]))

    # ---- judgements ----------------------------------------------------------------------

    def add_judgement(self, j: Judgement, run_id: str) -> None:
        """Store one judgement and commit it at once. Every judgement that was paid for, in
        money or in a model's calls, comes through here: a crash right after must neither lose
        it nor have it paid for again. Free judgements may go in batches (`add_judgements`)."""
        content_hash = self._content_hash(j.item_id)
        with self.db:
            self._insert_judgement(j, run_id, content_hash)

    def add_judgements(self, judgements: Iterable[Judgement], run_id: str) -> int:
        """Store judgements that cost nothing to make again, the keyword judge's, in one
        transaction: one commit for the batch instead of one for each row. A run killed before
        the commit loses this batch and nothing else, and its items are still unjudged, so
        the next run judges them, once. A judgement that cost money is refused: those go
        through `add_judgement`, which commits each at once."""
        rows = list(judgements)
        paid = [j.item_id for j in rows if j.cost_usd > 0]
        if paid:
            raise ValueError(f"paid judgements are saved one at a time: {paid[:3]}")
        hashes = [self._content_hash(j.item_id) for j in rows]
        with self.db:
            for j, content_hash in zip(rows, hashes, strict=True):
                self._insert_judgement(j, run_id, content_hash)
        return len(rows)

    def _content_hash(self, item_id: str) -> str:
        row = self.db.execute("SELECT content_hash FROM items WHERE id=?", (item_id,)).fetchone()
        if row is None:
            raise KeyError(f"unknown item {item_id}")
        return str(row["content_hash"])

    def _insert_judgement(self, j: Judgement, run_id: str, content_hash: str) -> None:
        self.db.execute(
            "INSERT INTO judgements (item_id, judge, judge_version, run_id, created_at, "
            "content_hash, score, problem_id, payload, cost_usd) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                j.item_id,
                j.judge,
                j.judge_version,
                run_id,
                _now(),
                content_hash,
                j.score,
                j.problem_id,
                json.dumps(j.payload, sort_keys=True, default=str),
                j.cost_usd,
            ),
        )

    def scores(self, judge: str, version: str | None = None) -> dict[str, float]:
        """Latest score per item for a judge (latest version unless one is named)."""
        if version is None:
            version = self.latest_version(judge)
            if version is None:
                return {}
        out: dict[str, float] = {}
        for r in self.db.execute(
            "SELECT item_id, score FROM judgements WHERE judge=? AND judge_version=? ORDER BY id",
            (judge, version),
        ):
            out[r["item_id"]] = float(r["score"])
        return out

    def latest_payload(self, judge: str, item_id: str) -> dict[str, Any]:
        """What this judge last said about an item, whatever its version ({} if nothing).
        A model on trial is not the judge (`on_trial`), so what it said is passed over."""
        for row in self.db.execute(
            "SELECT payload FROM judgements WHERE judge=? AND item_id=? ORDER BY id DESC",
            (judge, item_id),
        ):
            if on_trial(row["payload"]):
                continue
            data = json.loads(row["payload"])
            return data if isinstance(data, dict) else {}
        return {}

    def latest_judgement(self, judge: str, item_id: str) -> Judgement | None:
        """`latest_payload` with the score and the problem that go with it, or None."""
        for r in self.db.execute(
            "SELECT judge_version, score, problem_id, payload FROM judgements "
            "WHERE judge=? AND item_id=? ORDER BY id DESC",
            (judge, item_id),
        ):
            if on_trial(r["payload"]):
                continue
            data = json.loads(r["payload"])
            return Judgement(
                judge=judge,
                judge_version=r["judge_version"],
                item_id=item_id,
                score=r["score"],
                problem_id=r["problem_id"],
                payload=data if isinstance(data, dict) else {},
            )
        return None

    def latest_version(self, judge: str) -> str | None:
        """The version this judge itself last judged under.

        A model on trial writes its judgements under the same judge name and another version
        (`on_trial`). Those rows are a test of the challenger, not the judge's word, so they
        are passed over: otherwise the last trial of a run would become "the latest version",
        and every view built on it (`top`, `judged_since`, so the digest, the drip and the
        feed) would show only the few items the challenger was tried on."""
        for r in self.db.execute(
            "SELECT judge_version, payload FROM judgements WHERE judge=? ORDER BY id DESC",
            (judge,),
        ):
            if not on_trial(r["payload"]):
                return str(r["judge_version"])
        return None

    def top(
        self,
        judge: str,
        *,
        limit: int = 10,
        since: datetime | None = None,
        first_seen_since: datetime | None = None,
        min_score: float | None = None,
    ) -> list[tuple[Item, Judgement]]:
        """Best-scoring items under the judge's latest version.

        `since` filters on when the work was published; `first_seen_since` on when the scout
        first found it (what a "new since yesterday" digest needs).
        """
        version = self.latest_version(judge)
        if version is None:
            return []
        sql = (
            "SELECT i.*, j.score, j.problem_id, j.payload, j.cost_usd FROM items i "
            "JOIN judgements j ON j.item_id=i.id AND j.content_hash=i.content_hash "
            "WHERE j.judge=? AND j.judge_version=? AND j.id = (SELECT MAX(id) FROM judgements "
            "WHERE item_id=i.id AND judge=? AND judge_version=?)"
        )
        args: list[Any] = [judge, version, judge, version]
        if since is not None:
            sql += " AND i.published >= ?"
            args.append(since.astimezone(UTC).isoformat())
        if first_seen_since is not None:
            sql += " AND i.first_seen >= ?"
            args.append(first_seen_since.astimezone(UTC).isoformat())
        if min_score is not None:
            sql += " AND j.score > ?"
            args.append(min_score)
        sql += " ORDER BY j.score DESC, i.published DESC LIMIT ?"
        args.append(limit)
        out = []
        for r in self.db.execute(sql, args):
            out.append(
                (
                    self._item(r),
                    Judgement(
                        judge=judge,
                        judge_version=version,
                        item_id=r["id"],
                        score=r["score"],
                        problem_id=r["problem_id"],
                        payload=json.loads(r["payload"]),
                        cost_usd=r["cost_usd"],
                    ),
                )
            )
        return out

    def judged_since(self, judge: str, since: datetime) -> list[tuple[Item, Judgement]]:
        """Items this judge (latest version) judged since a time, best first. Unlike `top` this
        goes by when the judgement was made, so work on older items is not lost from a report."""
        version = self.latest_version(judge)
        if version is None:
            return []
        rows = self.db.execute(
            "SELECT i.*, j.score, j.problem_id, j.payload, j.cost_usd FROM items i "
            "JOIN judgements j ON j.item_id=i.id AND j.content_hash=i.content_hash "
            "WHERE j.judge=? AND j.judge_version=? AND j.created_at >= ? "
            "AND j.id = (SELECT MAX(id) FROM judgements WHERE item_id=i.id AND judge=? "
            "AND judge_version=?) ORDER BY j.score DESC, i.id",
            (judge, version, since.astimezone(UTC).isoformat(), judge, version),
        )
        return [
            (
                self._item(r),
                Judgement(
                    judge=judge,
                    judge_version=version,
                    item_id=r["id"],
                    score=r["score"],
                    problem_id=r["problem_id"],
                    payload=json.loads(r["payload"]),
                    cost_usd=r["cost_usd"],
                ),
            )
            for r in rows
        ]

    # ---- escalations ---------------------------------------------------------------------

    def add_escalation(
        self,
        *,
        run_id: str,
        item_id: str,
        from_judge: str,
        from_version: str,
        from_score: float,
        to_judge: str,
        to_version: str,
        reason: str,
        outcome: str,
        to_score: float | None = None,
        verdict: str | None = None,
        usd: float = 0.0,
    ) -> None:
        if outcome not in ESCALATION_OUTCOMES:
            raise ValueError(f"outcome must be one of {sorted(ESCALATION_OUTCOMES)}")
        with self.db:
            self.db.execute(
                "INSERT INTO escalations (ts, run_id, item_id, from_judge, from_version, "
                "from_score, to_judge, to_version, reason, outcome, to_score, verdict, usd) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    _now(),
                    run_id,
                    item_id,
                    from_judge,
                    from_version,
                    from_score,
                    to_judge,
                    to_version,
                    reason,
                    outcome,
                    to_score,
                    verdict,
                    usd,
                ),
            )

    def vetted_since(self, to_judge: str, since: datetime) -> dict[str, int]:
        """Paid escalations to this judge since a time, by reason: the slots already used."""
        rows = self.db.execute(
            "SELECT reason, COUNT(*) FROM escalations WHERE to_judge = ? AND ts >= ? "
            "AND outcome = 'judged' GROUP BY reason",
            (to_judge, since.astimezone(UTC).isoformat()),
        )
        return {r[0]: int(r[1]) for r in rows}

    def evidence_waits(self, item_id: str, to_version: str) -> int:
        """How many runs this item has already waited for evidence that could not be fetched."""
        row = self.db.execute(
            "SELECT COUNT(*) FROM escalations WHERE item_id = ? AND to_version = ? "
            "AND outcome = 'no_evidence'",
            (item_id, to_version),
        ).fetchone()
        return int(row[0])

    def first_seen_since(self, since: datetime) -> set[str]:
        """The items the scout saw for the first time at or after `since`."""
        at = since.astimezone(UTC).isoformat()
        rows = self.db.execute("SELECT id FROM items WHERE first_seen >= ?", (at,))
        return {r[0] for r in rows}

    def failed_calls(self, purpose: str, *, judge: str | None = None) -> dict[str, int]:
        """Per item, the paid calls of a judge whose answer was never stored. A call that did not
        get through costs nothing and is not counted: that is the provider's fault.
        `judge` is the judge's name where its calls are booked under another purpose."""
        return {
            r["item_id"]: int(r["n"])
            for r in self.db.execute(
                "SELECT c.item_id, COUNT(*) - (SELECT COUNT(*) FROM judgements j "
                "WHERE j.item_id = c.item_id AND j.judge = ?) AS n "
                "FROM costs c WHERE c.purpose = ? AND c.item_id IS NOT NULL "
                "GROUP BY c.item_id HAVING n > 0",
                (judge or purpose, purpose),
            )
        }

    def failed_escalations(self, to_version: str) -> dict[str, int]:
        """Per item, how often vetting it with this version ended in an error."""
        rows = self.db.execute(
            "SELECT item_id, COUNT(*) FROM escalations WHERE to_version = ? AND outcome = 'error' "
            "GROUP BY item_id",
            (to_version,),
        )
        return {r[0]: int(r[1]) for r in rows}

    def escalations(self, *, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.db.execute("SELECT * FROM escalations ORDER BY id DESC LIMIT ?", (limit,))
        return [dict(r) for r in rows]

    def escalation_summary(self) -> dict[str, Any]:
        """Was escalating worth it? Per reason: how many, what they cost, and how often the
        dearer judge agreed that the item deserved attention."""
        out: dict[str, Any] = {}
        for r in self.db.execute(
            "SELECT reason, COUNT(*) AS n, SUM(outcome='judged') AS judged, "
            "SUM(verdict='surface') AS surfaced, SUM(verdict='drop') AS dropped, "
            "COALESCE(SUM(usd), 0) AS usd, "
            "AVG(CASE WHEN outcome='judged' THEN to_score - from_score END) AS mean_shift "
            "FROM escalations GROUP BY reason"
        ):
            out[r["reason"]] = {
                "n": r["n"],
                "judged": r["judged"] or 0,
                "surfaced": r["surfaced"] or 0,
                "dropped": r["dropped"] or 0,
                "usd": round(float(r["usd"]), 4),
                "mean_shift": None if r["mean_shift"] is None else round(r["mean_shift"], 3),
            }
        return out

    # ---- deliveries ----------------------------------------------------------------------

    def add_delivery_event(
        self,
        item_id: str,
        channel: str,
        event: str,
        detail: str | None = None,
        *,
        ts: datetime | None = None,
    ) -> None:
        if event not in DELIVERY_EVENTS:
            raise ValueError(f"event must be one of {sorted(DELIVERY_EVENTS)}")
        with self.db:
            self.db.execute(
                "INSERT INTO deliveries (ts, item_id, channel, event, detail) VALUES (?,?,?,?,?)",
                (ts.astimezone(UTC).isoformat() if ts else _now(), item_id, channel, event, detail),
            )

    def delivery_state(self) -> dict[str, tuple[str, int]]:
        """Per item: its latest delivery event, and how many definite failures it has had."""
        out: dict[str, tuple[str, int]] = {}
        for r in self.db.execute("SELECT item_id, event FROM deliveries ORDER BY id"):
            _, failures = out.get(r["item_id"], ("", 0))
            out[r["item_id"]] = (r["event"], failures + int(r["event"] == "failed"))
        return out

    def deliveries_since(self, start: datetime) -> int:
        """Items claimed since `start` that may have reached the owner (anything not known to have
        failed). This is what the attention budget counts."""
        state = self.delivery_state()
        rows = self.db.execute(
            "SELECT DISTINCT item_id FROM deliveries WHERE event='claimed' AND ts >= ?",
            (start.astimezone(UTC).isoformat(),),
        )
        return sum(1 for r in rows if state[r["item_id"]][0] != "failed")

    def recent_sent(self, n: int) -> list[str]:
        """The last n items known to have been sent, newest first."""
        rows = self.db.execute(
            "SELECT item_id FROM deliveries WHERE event='sent' ORDER BY id DESC LIMIT ?", (n,)
        )
        return [r["item_id"] for r in rows]

    def rated_item_ids(self) -> set[str]:
        return {r[0] for r in self.db.execute("SELECT DISTINCT item_id FROM feedback")}

    def seen_item_ids(self) -> set[str]:
        """Items he has seen or may have seen: sent as a find, shown in a feed, or rated."""
        in_feed = {r["item_id"] for r in self.db.execute("SELECT item_id FROM feed_cards")}
        return set(self.delivery_state()) | in_feed | self.rated_item_ids()

    # ---- feedback ------------------------------------------------------------------------

    def add_feedback(self, item_id: str, kind: str, note: str | None = None) -> None:
        if kind not in FEEDBACK_KINDS:
            raise ValueError(f"feedback must be one of {sorted(FEEDBACK_KINDS)}")
        if self.get_item(item_id) is None:
            raise KeyError(f"unknown item {item_id}")
        with self.db:
            self.db.execute(
                "INSERT INTO feedback (item_id, ts, kind, note) VALUES (?,?,?,?)",
                (item_id, _now(), kind, note),
            )

    def labels(self) -> dict[str, bool]:
        """Item id -> was it useful, from the owner's latest rating of each item.

        `useful` is True; `not_useful` and `wrong` are False. `knew_it` is left out: it says the
        item was relevant but not new, which is a novelty signal, not a relevance one.
        """
        out: dict[str, bool] = {}
        for r in self.db.execute("SELECT item_id, kind FROM feedback ORDER BY id"):
            if r["kind"] == "useful":
                out[r["item_id"]] = True
            elif r["kind"] in ("not_useful", "wrong"):
                out[r["item_id"]] = False
            else:
                out.pop(r["item_id"], None)
        return out

    def versions(self, judge: str) -> list[str]:
        """Versions of a judge in the order they first appeared."""
        rows = self.db.execute(
            "SELECT judge_version, MIN(id) AS first FROM judgements WHERE judge=? "
            "GROUP BY judge_version ORDER BY first",
            (judge,),
        )
        return [str(r[0]) for r in rows]

    # ---- safe-mode logs -------------------------------------------------------------------

    def log_ingested(self, name: str) -> bool:
        row = self.db.execute("SELECT 1 FROM ingested_logs WHERE name=?", (name,)).fetchone()
        return row is not None

    def mark_log_ingested(self, name: str, items: int) -> None:
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO ingested_logs (name, ingested_at, items) VALUES (?,?,?)",
                (name, _now(), items),
            )

    # ---- cursors -------------------------------------------------------------------------

    def get_cursor(self, source: str) -> str | None:
        row = self.db.execute("SELECT value FROM cursors WHERE source=?", (source,)).fetchone()
        return str(row[0]) if row else None

    def set_cursor(self, source: str, value: str) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO cursors (source, value, updated_at) VALUES (?,?,?) "
                "ON CONFLICT(source) DO UPDATE SET value=excluded.value, "
                "updated_at=excluded.updated_at",
                (source, value, _now()),
            )

    # ---- costs ---------------------------------------------------------------------------

    def model_prices(self) -> dict[str, tuple[float, float]]:
        """Prices learned from a provider's list: model -> (input, output) USD per MTok."""
        return {
            r["model"]: (float(r["usd_in_per_mtok"]), float(r["usd_out_per_mtok"]))
            for r in self.db.execute("SELECT * FROM model_prices")
        }

    def set_model_prices(self, prices: dict[str, tuple[float, float]], source: str) -> None:
        """Replace everything learned from `source` with this list."""
        with self.db:
            self.db.execute("DELETE FROM model_prices WHERE source = ?", (source,))
            self.db.executemany(
                "INSERT OR REPLACE INTO model_prices VALUES (?,?,?,?,?)",
                [(m, pin, pout, source, _now()) for m, (pin, pout) in sorted(prices.items())],
            )

    def record_cost(
        self,
        *,
        run_id: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        usd: float,
        purpose: str,
        item_id: str | None,
    ) -> int:
        with self.db:
            cur = self.db.execute(
                "INSERT INTO costs (ts, run_id, model, input_tokens, output_tokens, usd, purpose, "
                "item_id) VALUES (?,?,?,?,?,?,?,?)",
                (_now(), run_id, model, input_tokens, output_tokens, usd, purpose, item_id),
            )
        return int(cur.lastrowid or 0)

    def spent_between(self, start: datetime, end: datetime) -> float:
        row = self.db.execute(
            "SELECT COALESCE(SUM(usd), 0) FROM costs WHERE ts >= ? AND ts < ?",
            (start.astimezone(UTC).isoformat(), end.astimezone(UTC).isoformat()),
        ).fetchone()
        return float(row[0])

    def capped_between(self, start: datetime, end: datetime) -> float:
        """What counts against the caps of a day and a month: all but the purposes with a budget
        of their own (caps.OWN_BUDGET)."""
        marks = ",".join("?" * len(OWN_BUDGET))
        row = self.db.execute(
            "SELECT COALESCE(SUM(usd), 0) FROM costs WHERE ts >= ? AND ts < ? "
            f"AND purpose NOT IN ({marks})",
            (start.astimezone(UTC).isoformat(), end.astimezone(UTC).isoformat(), *OWN_BUDGET),
        ).fetchone()
        return float(row[0])

    # ---- stats ---------------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        q = self.db.execute
        return {
            "schema_version": self.schema_version(),
            "items": q("SELECT COUNT(*) FROM items").fetchone()[0],
            "items_by_source": {
                r[0]: r[1] for r in q("SELECT source, COUNT(*) FROM items GROUP BY source")
            },
            "judgements_by_judge": {
                f"{r[0]}@{r[1]}": r[2]
                for r in q(
                    "SELECT judge, judge_version, COUNT(*) FROM judgements "
                    "GROUP BY judge, judge_version"
                )
            },
            "runs": q("SELECT COUNT(*) FROM runs").fetchone()[0],
            "usd_total": round(float(q("SELECT COALESCE(SUM(usd),0) FROM costs").fetchone()[0]), 4),
            "cursors": {r[0]: r[1] for r in q("SELECT source, value FROM cursors")},
            "escalations": self.escalation_summary(),
            "deliveries": {
                r[0]: r[1] for r in q("SELECT event, COUNT(*) FROM deliveries GROUP BY event")
            },
            "feedback": {
                r[0]: r[1] for r in q("SELECT kind, COUNT(*) FROM feedback GROUP BY kind")
            },
            # The quiet feed's cards and the held pile, by state.
            "feed_cards": {
                r[0]: r[1] for r in q("SELECT state, COUNT(*) FROM feed_cards GROUP BY state")
            },
            "held": {
                r[0]: r[1] for r in q("SELECT state, COUNT(*) FROM held_items GROUP BY state")
            },
        }
