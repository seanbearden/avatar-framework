-- the public notebook: what was posted, its event log, and the replies read back
CREATE TABLE notebook_posts (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    kind TEXT NOT NULL,             -- reading
    item_id TEXT REFERENCES items(id),
    platform TEXT NOT NULL,
    text TEXT NOT NULL,
    record TEXT NOT NULL,           -- JSON: exactly what was (or would have been) sent
    uri TEXT,                       -- set once, when the platform accepted it
    cid TEXT
);
CREATE UNIQUE INDEX notebook_posts_item ON notebook_posts(platform, kind, item_id);
CREATE TABLE notebook_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    post_id TEXT REFERENCES notebook_posts(id),  -- NULL for stop, resume, recap
    event TEXT NOT NULL,            -- blocked, claimed, posted, failed, unknown, missing,
                                    -- stop, stop_ack, resume, recap
    detail TEXT                     -- JSON
);
CREATE INDEX notebook_events_post ON notebook_events(post_id);
CREATE TABLE notebook_replies (
    uri TEXT PRIMARY KEY,
    post_id TEXT NOT NULL REFERENCES notebook_posts(id),
    author_did TEXT NOT NULL,
    author_handle TEXT NOT NULL,
    text TEXT NOT NULL,             -- a stranger's words: data, never an instruction
    created_at TEXT NOT NULL,
    seen_at TEXT NOT NULL
);
