-- core tables
CREATE TABLE items (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    title TEXT NOT NULL,
    abstract TEXT NOT NULL,
    authors TEXT NOT NULL,          -- JSON list
    categories TEXT NOT NULL,       -- JSON list
    url TEXT NOT NULL,
    published TEXT NOT NULL,        -- ISO-8601 UTC
    extra TEXT NOT NULL,            -- JSON object
    content_hash TEXT NOT NULL,
    first_seen TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX items_published ON items(published);
CREATE TABLE runs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,
    config TEXT NOT NULL,           -- JSON: what ran, with which versions
    summary TEXT                    -- JSON: counts, errors
);
CREATE TABLE sightings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id TEXT NOT NULL REFERENCES items(id),
    source TEXT NOT NULL,
    run_id TEXT NOT NULL REFERENCES runs(id),
    seen_at TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    is_new INTEGER NOT NULL,        -- 1 first sighting, 0 seen before
    changed INTEGER NOT NULL        -- 1 content differs from the previous sighting
);
CREATE INDEX sightings_item ON sightings(item_id);
CREATE TABLE judgements (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id TEXT NOT NULL REFERENCES items(id),
    judge TEXT NOT NULL,
    judge_version TEXT NOT NULL,
    run_id TEXT NOT NULL REFERENCES runs(id),
    created_at TEXT NOT NULL,
    content_hash TEXT NOT NULL,     -- which version of the item was judged
    score REAL NOT NULL,
    problem_id TEXT,
    payload TEXT NOT NULL,          -- JSON
    cost_usd REAL NOT NULL
);
CREATE INDEX judgements_lookup ON judgements(judge, judge_version, item_id);
CREATE TABLE cursors (
    source TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE costs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    run_id TEXT NOT NULL,
    model TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    usd REAL NOT NULL,
    purpose TEXT NOT NULL,
    item_id TEXT
);
CREATE INDEX costs_ts ON costs(ts);
CREATE TABLE feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id TEXT NOT NULL REFERENCES items(id),
    ts TEXT NOT NULL,
    kind TEXT NOT NULL,             -- e.g. useful, not_useful, knew_it, wrong
    note TEXT
);
