-- every hand-off from a cheaper judge to a dearer one, and what came of it
CREATE TABLE escalations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    run_id TEXT NOT NULL REFERENCES runs(id),
    item_id TEXT NOT NULL REFERENCES items(id),
    from_judge TEXT NOT NULL,
    from_version TEXT NOT NULL,
    from_score REAL NOT NULL,
    to_judge TEXT NOT NULL,
    to_version TEXT NOT NULL,
    reason TEXT NOT NULL,           -- threshold or exploration
    outcome TEXT NOT NULL,          -- judged, refused_budget or error
    to_score REAL,                  -- NULL unless judged
    verdict TEXT,
    usd REAL NOT NULL
);
CREATE INDEX escalations_item ON escalations(item_id);
