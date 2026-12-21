-- which safe-mode capture logs have been merged into the library
CREATE TABLE ingested_logs (
    name TEXT PRIMARY KEY,
    ingested_at TEXT NOT NULL,
    items INTEGER NOT NULL
);
