-- A find he had lost, or had only partly, comes back (predict.py, docs/depth.md). `recalls`
-- keeps the first question about each find and its grade, as before, so how much he has after a
-- week stays comparable over time. Each later question about the same find is one row here.
CREATE TABLE recall_repeats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket TEXT NOT NULL,
    item_id TEXT NOT NULL,
    asked_at TEXT NOT NULL,
    shown_at TEXT,
    grade TEXT,                     -- 'had_it', 'partly' or 'lost_it'
    graded_at TEXT
);
CREATE INDEX recall_repeats_item ON recall_repeats (item_id);
