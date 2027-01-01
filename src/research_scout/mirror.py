"""A read-only copy of the library in BigQuery, refreshed after every scheduled run.

The library file in the bucket stays the one source of truth: the scout reads and writes
only that. This mirror exists so the library can be queried with SQL, joined, charted and
watched without downloading a SQLite file. Nothing reads the mirror back, so a failed or
stale mirror can never corrupt a run, and it is safe to drop the dataset and let the next
run rebuild it.

How it works: after the library is saved, each table on the list below is read from the
saved file and loaded into BigQuery, replacing the table's previous contents. Replacing the
whole table makes the load idempotent (a retry or a repeated run gives the same result) and
keeps the mirror exactly equal to the saved library, including rows that changed. The library
is a few megabytes, so this costs nothing: load jobs are free and the data sits far inside
BigQuery's free storage allowance.

Only the scout's own tables are mirrored. Tables that other parts of the avatar keep in the
same file (what the glasses saw, people, peers, the public notebook) are left out: they are
not needed for analysing the scout and some of them are private in a way this copy should not
widen.

JSON columns are loaded as strings; use PARSE_JSON or JSON_VALUE on them. Times are loaded
as TIMESTAMP in UTC.
"""

from __future__ import annotations

import io
import json
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

# table -> [(column, BigQuery type)]. A column missing from an older library is loaded as
# NULL, and a column not listed here is not mirrored.
TABLES: dict[str, list[tuple[str, str]]] = {
    "items": [
        ("id", "STRING"),
        ("source", "STRING"),
        ("title", "STRING"),
        ("abstract", "STRING"),
        ("authors", "STRING"),
        ("categories", "STRING"),
        ("url", "STRING"),
        ("published", "TIMESTAMP"),
        ("extra", "STRING"),
        ("content_hash", "STRING"),
        ("first_seen", "TIMESTAMP"),
        ("updated_at", "TIMESTAMP"),
    ],
    "runs": [
        ("id", "STRING"),
        ("kind", "STRING"),
        ("started_at", "TIMESTAMP"),
        ("finished_at", "TIMESTAMP"),
        ("status", "STRING"),
        ("config", "STRING"),
        ("summary", "STRING"),
    ],
    "sightings": [
        ("id", "INT64"),
        ("item_id", "STRING"),
        ("source", "STRING"),
        ("run_id", "STRING"),
        ("seen_at", "TIMESTAMP"),
        ("content_hash", "STRING"),
        ("is_new", "INT64"),
        ("changed", "INT64"),
    ],
    "judgements": [
        ("id", "INT64"),
        ("item_id", "STRING"),
        ("judge", "STRING"),
        ("judge_version", "STRING"),
        ("run_id", "STRING"),
        ("created_at", "TIMESTAMP"),
        ("content_hash", "STRING"),
        ("score", "FLOAT64"),
        ("problem_id", "STRING"),
        ("payload", "STRING"),
        ("cost_usd", "FLOAT64"),
    ],
    "costs": [
        ("id", "INT64"),
        ("ts", "TIMESTAMP"),
        ("run_id", "STRING"),
        ("model", "STRING"),
        ("input_tokens", "INT64"),
        ("output_tokens", "INT64"),
        ("usd", "FLOAT64"),
        ("purpose", "STRING"),
        ("item_id", "STRING"),
    ],
    "feedback": [
        ("id", "INT64"),
        ("item_id", "STRING"),
        ("ts", "TIMESTAMP"),
        ("kind", "STRING"),
        ("note", "STRING"),
    ],
    "escalations": [
        ("id", "INT64"),
        ("ts", "TIMESTAMP"),
        ("run_id", "STRING"),
        ("item_id", "STRING"),
        ("from_judge", "STRING"),
        ("from_version", "STRING"),
        ("from_score", "FLOAT64"),
        ("to_judge", "STRING"),
        ("to_version", "STRING"),
        ("reason", "STRING"),
        ("outcome", "STRING"),
        ("to_score", "FLOAT64"),
        ("verdict", "STRING"),
        ("usd", "FLOAT64"),
    ],
    "deliveries": [
        ("id", "INT64"),
        ("ts", "TIMESTAMP"),
        ("item_id", "STRING"),
        ("channel", "STRING"),
        ("event", "STRING"),
        ("detail", "STRING"),
    ],
    # What he was shown without asking, what the avatar forecast of his rating, and what the
    # scoreboard made of both (feed.py, tailwag.py, scoreboard.py).
    "feed_cards": [
        ("id", "INT64"),
        ("item_id", "STRING"),
        ("day", "STRING"),
        ("kind", "STRING"),
        ("state", "STRING"),
        ("ts", "TIMESTAMP"),
    ],
    "rating_forecasts": [
        ("id", "INT64"),
        ("item_id", "STRING"),
        ("made_at", "TIMESTAMP"),
        ("surface", "STRING"),
        ("label", "STRING"),
        ("p_model", "FLOAT64"),
        ("p_base", "FLOAT64"),
        ("p_judge", "FLOAT64"),
        ("n_label", "INT64"),
        ("useful_label", "INT64"),
        ("n_all", "INT64"),
        ("shown", "INT64"),
        ("model", "STRING"),
    ],
    "slots": [
        ("id", "INT64"),
        ("item_id", "STRING"),
        ("surface", "STRING"),
        ("shown_at", "TIMESTAMP"),
        ("lane", "STRING"),
        ("label", "STRING"),
        ("displaced_item", "STRING"),
        ("displaced_lane", "STRING"),
        ("displaced_label", "STRING"),
        ("e_displaced", "FLOAT64"),
        ("e_sd", "FLOAT64"),
        ("e_n", "INT64"),
        ("waiting", "INT64"),
        ("made_at", "TIMESTAMP"),
        ("model", "STRING"),
    ],
    # Its review of itself: one row per scorecard it made (selfreview.py).
    "scorecards": [
        ("id", "INT64"),
        ("kind", "STRING"),
        ("period", "STRING"),
        ("until", "TIMESTAMP"),
        ("made_at", "TIMESTAMP"),
        ("body", "STRING"),
        ("told", "INT64"),
    ],
    "lane_weeks": [
        ("id", "INT64"),
        ("week", "STRING"),
        ("lane", "STRING"),
        ("slots", "INT64"),
        ("rated", "INT64"),
        ("useful", "INT64"),
        ("recorded", "INT64"),
        ("pushed_out", "FLOAT64"),
        ("diff", "FLOAT64"),
        ("diff_sq", "FLOAT64"),
        ("pushed_out_sd", "FLOAT64"),
        ("made_at", "TIMESTAMP"),
    ],
    # What the lanes earned by it: their weights, and what those did to each feed (shares.py).
    "lane_weights": [
        ("id", "INT64"),
        ("week", "STRING"),
        ("lane", "STRING"),
        ("slots", "FLOAT64"),
        ("useful", "FLOAT64"),
        ("expected", "FLOAT64"),
        ("sd", "FLOAT64"),
        ("lift", "FLOAT64"),
        ("weight", "FLOAT64"),
        ("spread", "FLOAT64"),
        ("made_at", "TIMESTAMP"),
        ("model", "STRING"),
    ],
    "feed_shares": [
        ("id", "INT64"),
        ("day", "STRING"),
        ("lane", "STRING"),
        ("weight", "FLOAT64"),
        ("by_judges", "INT64"),
        ("by_weight", "INT64"),
        ("shown", "INT64"),
        ("explored", "INT64"),
        ("made_at", "TIMESTAMP"),
    ],
    "explore_slots": [
        ("id", "INT64"),
        ("day", "STRING"),
        ("item_id", "STRING"),
        ("lane", "STRING"),
        ("place", "INT64"),
        ("unseen_since", "TIMESTAMP"),
        ("made_at", "TIMESTAMP"),
    ],
    # What his useful ratings earned it in dollars, and each look those paid for (allowance.py).
    "allowances": [
        ("id", "INT64"),
        ("week", "STRING"),
        ("useful", "INT64"),
        ("slots", "INT64"),
        ("usd", "FLOAT64"),
        ("floor_usd", "FLOAT64"),
        ("usd_per_useful", "FLOAT64"),
        ("ceiling_usd", "FLOAT64"),
        ("made_at", "TIMESTAMP"),
        ("next_due", "TIMESTAMP"),
        ("model", "STRING"),
    ],
    "earned_looks": [
        ("id", "INT64"),
        ("allowance_id", "INT64"),
        ("looked_at", "TIMESTAMP"),
        ("run_id", "STRING"),
        ("item_id", "STRING"),
        ("lane", "STRING"),
        ("worth", "FLOAT64"),
        ("lane_looks", "INT64"),
        ("lane_passed", "INT64"),
        ("lane_cards", "INT64"),
        ("lane_useful", "INT64"),
        ("triage_score", "FLOAT64"),
        ("outcome", "STRING"),
        ("verdict", "STRING"),
        ("usd", "FLOAT64"),
    ],
    # The goal it set itself each week, and what was done for it (goal.py).
    "weekly_goals": [
        ("id", "INT64"),
        ("week", "STRING"),
        ("lane", "STRING"),
        ("twin", "STRING"),
        ("why", "STRING"),
        ("weeks", "INT64"),
        ("hits", "INT64"),
        ("useful", "INT64"),
        ("chance", "FLOAT64"),
        ("twin_hits", "INT64"),
        ("twin_useful", "INT64"),
        ("twin_chance", "FLOAT64"),
        ("open_lanes", "INT64"),
        ("idle", "STRING"),
        ("slots_cap", "INT64"),
        ("looks_cap", "INT64"),
        ("starts_at", "TIMESTAMP"),
        ("ends_at", "TIMESTAMP"),
        ("set_at", "TIMESTAMP"),
        ("said_at", "TIMESTAMP"),
        ("dropped_at", "TIMESTAMP"),
        ("judged_at", "TIMESTAMP"),
        ("shown", "INT64"),
        ("rated", "INT64"),
        ("got", "INT64"),
        ("aimed", "INT64"),
        ("looks", "INT64"),
        ("met", "INT64"),
        ("twin_shown", "INT64"),
        ("twin_rated", "INT64"),
        ("twin_got", "INT64"),
        ("twin_met", "INT64"),
        ("told_at", "TIMESTAMP"),
        ("model", "STRING"),
        ("need", "INT64"),
        ("had", "INT64"),
        ("twin_need", "INT64"),
        ("twin_had", "INT64"),
    ],
    "goal_slots": [
        ("id", "INT64"),
        ("week", "STRING"),
        ("day", "STRING"),
        ("item_id", "STRING"),
        ("lane", "STRING"),
        ("place", "INT64"),
        ("made_at", "TIMESTAMP"),
    ],
    "goal_looks": [
        ("id", "INT64"),
        ("week", "STRING"),
        ("looked_at", "TIMESTAMP"),
        ("run_id", "STRING"),
        ("item_id", "STRING"),
        ("lane", "STRING"),
        ("verdict", "STRING"),
    ],
    # What became of each setting proposal, and where each kind stands (trust.py).
    "trust_decisions": [
        ("number", "INT64"),
        ("kind", "STRING"),
        ("outcome", "STRING"),
        ("decided_at", "TIMESTAMP"),
        ("undone_at", "TIMESTAMP"),
        ("url", "STRING"),
        ("seen_at", "TIMESTAMP"),
    ],
    "trust_standing": [
        ("id", "INT64"),
        ("made_at", "TIMESTAMP"),
        ("kind", "STRING"),
        ("eligible", "INT64"),
        ("bar", "FLOAT64"),
        ("ask_minutes", "FLOAT64"),
        ("undo_minutes", "FLOAT64"),
        ("decided", "INT64"),
        ("approved", "INT64"),
        ("evidence", "FLOAT64"),
        ("unlocked", "INT64"),
        ("balance", "FLOAT64"),
        ("alone", "INT64"),
        ("undone", "INT64"),
        ("low_end", "FLOAT64"),
        ("needs", "INT64"),
        ("fresh_starts", "INT64"),
        ("model", "STRING"),
    ],
    "prompt_candidates": [
        ("tag", "STRING"),
        ("guidance", "STRING"),
        ("parent_tag", "STRING"),
        ("model", "STRING"),
        ("created_at", "TIMESTAMP"),
        ("status", "STRING"),
    ],
}

# Views over the mirrored tables, for the questions asked most often. `{ds}` is the dataset.
VIEWS: dict[str, str] = {
    # The newest judgement of each item by each judge version.
    "latest_judgements": """
        SELECT * EXCEPT (rn) FROM (
          SELECT *, ROW_NUMBER() OVER (
            PARTITION BY item_id, judge, judge_version ORDER BY id DESC) AS rn
          FROM `{ds}.judgements`)
        WHERE rn = 1""",
    # the owner's newest rating of each item.
    "ratings": """
        SELECT * EXCEPT (rn) FROM (
          SELECT *, ROW_NUMBER() OVER (PARTITION BY item_id ORDER BY id DESC) AS rn
          FROM `{ds}.feedback`)
        WHERE rn = 1""",
    # Every judge's score next to the rating, the raw material for any accuracy measure.
    "scores_vs_ratings": """
        SELECT j.item_id, j.judge, j.judge_version, j.score, j.cost_usd, r.kind AS rating,
               r.kind = 'useful' AS useful, i.source, i.title
        FROM `{ds}.latest_judgements` AS j
        JOIN `{ds}.ratings` AS r USING (item_id)
        JOIN `{ds}.items` AS i ON i.id = j.item_id""",
    # Vetted items whose verdict names an experiment that could test a claim. The job's
    # experiments/latest.md is the curated list; this is the raw material for queries.
    "testable_claims": """
        SELECT j.item_id, i.title, i.url, j.problem_id, j.score, j.created_at,
               JSON_VALUE(j.payload, '$.testable') AS test,
               JSON_VALUE(j.payload, '$.verdict') AS verdict,
               JSON_VALUE(j.payload, '$.evidence') AS evidence
        FROM `{ds}.latest_judgements` AS j
        JOIN `{ds}.items` AS i ON i.id = j.item_id
        WHERE j.judge = 'vet' AND JSON_VALUE(j.payload, '$.testable') IS NOT NULL
          AND JSON_VALUE(j.payload, '$.challenge') IS NULL""",
    # Model spend per day (Eastern time), model and purpose.
    "spend_by_day": """
        SELECT DATE(ts, 'America/New_York') AS day, model, purpose,
               COUNT(*) AS calls, SUM(input_tokens) AS input_tokens,
               SUM(output_tokens) AS output_tokens, SUM(usd) AS usd
        FROM `{ds}.costs`
        GROUP BY day, model, purpose""",
}


class Loader(Protocol):
    def load(self, table: str, schema: list[tuple[str, str]], ndjson: bytes) -> None:
        """Replace `table` with these rows."""
        ...

    def create_view(self, name: str, sql: str) -> None: ...


def _timestamp(value: Any) -> str | None:
    """SQLite text time -> BigQuery's canonical UTC form. A time with no zone is UTC (that is
    what SQLite's datetime('now') writes). Unreadable text becomes NULL, not a failed load."""
    if value in (None, ""):
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    except (ValueError, OverflowError):
        return None
    return dt.strftime("%Y-%m-%d %H:%M:%S.%f UTC")


def table_rows(db: sqlite3.Connection, table: str, schema: list[tuple[str, str]]) -> bytes:
    """One table as newline-delimited JSON, or b"" when the library has no such table yet."""
    have = [r[1] for r in db.execute(f"PRAGMA table_info({table})")]  # noqa: S608 - fixed names
    if not have:
        return b""
    cols = [c for c, _ in schema if c in have]
    kinds = dict(schema)
    # Row by row into one buffer: a list of every row, their join and its bytes held the largest
    # table three times over, in a job whose memory is small (2027-01-01).
    out = io.BytesIO()
    for row in db.execute(f"SELECT {', '.join(cols)} FROM {table}"):  # noqa: S608 - fixed names
        rec = {
            c: (_timestamp(v) if kinds[c] == "TIMESTAMP" else v)
            for c, v in zip(cols, row, strict=True)
        }
        out.write(json.dumps(rec, ensure_ascii=False).encode() + b"\n")
    return out.getvalue()


def mirror(library_path: Path, loader: Loader, dataset: str) -> dict[str, Any]:
    """Copy the saved library into BigQuery. Returns rows per table and any errors; one
    table failing does not stop the others."""
    out: dict[str, Any] = {"rows": {}, "errors": {}}
    db = sqlite3.connect(f"{library_path.absolute().as_uri()}?mode=ro", uri=True)
    try:
        for table, schema in TABLES.items():
            try:
                data = table_rows(db, table, schema)
                loader.load(table, schema, data)
                out["rows"][table] = data.count(b"\n")
            except Exception as exc:  # noqa: BLE001 - the mirror never fails a run
                out["errors"][table] = f"{type(exc).__name__}: {exc}"[:200]
    finally:
        db.close()
    for name, sql in VIEWS.items():
        try:
            loader.create_view(name, " ".join(sql.format(ds=dataset).split()))
        except Exception as exc:  # noqa: BLE001
            out["errors"][f"view {name}"] = f"{type(exc).__name__}: {exc}"[:200]
    if not out["errors"]:
        del out["errors"]
    return out


class BigQueryLoader:
    """Loads into `project.dataset` with the job's own service account."""

    def __init__(self, dataset: str, client: Any = None) -> None:
        from google.cloud import bigquery

        self._bq = bigquery
        self.dataset = dataset
        self.client = client or bigquery.Client(project=dataset.split(".")[0])

    def load(self, table: str, schema: list[tuple[str, str]], ndjson: bytes) -> None:
        bq = self._bq
        config = bq.LoadJobConfig(
            schema=[bq.SchemaField(name, kind) for name, kind in schema],
            source_format=bq.SourceFormat.NEWLINE_DELIMITED_JSON,
            write_disposition=bq.WriteDisposition.WRITE_TRUNCATE,
        )
        job = self.client.load_table_from_file(
            io.BytesIO(ndjson), f"{self.dataset}.{table}", job_config=config
        )
        job.result(timeout=300)

    def create_view(self, name: str, sql: str) -> None:
        self.client.query(f"CREATE OR REPLACE VIEW `{self.dataset}.{name}` AS {sql}").result(
            timeout=120
        )


def from_env() -> tuple[Loader, str] | None:
    """The loader for AVATAR_BQ_DATASET ("project.dataset"), or None when it is not set."""
    dataset = os.environ.get("AVATAR_BQ_DATASET", "").strip()
    if not dataset:
        return None
    if dataset.count(".") != 1:
        raise ValueError("AVATAR_BQ_DATASET must look like project.dataset")
    return BigQueryLoader(dataset), dataset
