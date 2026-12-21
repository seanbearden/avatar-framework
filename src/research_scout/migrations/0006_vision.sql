-- vision (docs/vision.md). Kept apart from `items` on purpose: nothing that reads items
-- (judges, digest, delivery, the public notebook) can ever see what the glasses saw. No
-- image is ever stored here, only the text a model wrote about it.
CREATE TABLE vision_notes (
    id TEXT PRIMARY KEY,            -- capture id
    captured_at TEXT NOT NULL,
    filed_at TEXT NOT NULL,
    mode TEXT NOT NULL,             -- what the owner asked for: whiteboard, paper, pool_table, auto
    status TEXT NOT NULL,           -- read, people_only, over_budget, error
    frames_received INTEGER NOT NULL,
    frames_sent INTEGER NOT NULL,   -- after dropping frames that were mostly people
    faces_blurred INTEGER NOT NULL,
    detail TEXT NOT NULL            -- JSON: error text, budget reason, receipt
);
CREATE TABLE vision_reads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    note_id TEXT NOT NULL REFERENCES vision_notes(id),
    model TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    is_primary INTEGER NOT NULL,    -- 1: the read the owner was sent
    label TEXT NOT NULL,            -- A or B, in a random order, for blind comparison
    note TEXT NOT NULL,             -- JSON: what the model filed
    usd REAL NOT NULL
);
CREATE INDEX vision_reads_note ON vision_reads(note_id);
CREATE TABLE vision_picks (
    note_id TEXT PRIMARY KEY REFERENCES vision_notes(id),
    ts TEXT NOT NULL,
    pick TEXT NOT NULL              -- A, B or tie
);
CREATE TABLE vision_forgotten (
    note_id TEXT PRIMARY KEY,       -- tombstone: a forgotten capture is never merged again
    ts TEXT NOT NULL
);
