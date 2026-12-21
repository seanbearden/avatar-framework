-- Reader boxes (reader.py): what a local model at home scored for an item the cloud triage
-- judge had already scored. Kept apart from `judgements`: nothing reads these to decide.
CREATE TABLE reader_reads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,       -- the public service's clock, UTC ISO 8601
    box_id TEXT NOT NULL,
    batch TEXT NOT NULL,
    job_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    model TEXT NOT NULL,            -- the local model's name, as planned
    cloud TEXT NOT NULL,            -- JSON: the cloud judge's relevance, merit, score, version
    answer TEXT NOT NULL,           -- JSON: {relevance, merit, problem_id, hook, reason} or {error}
    seconds REAL NOT NULL,
    tokens_in INTEGER NOT NULL,
    tokens_out INTEGER NOT NULL,
    machine TEXT NOT NULL,          -- JSON: board, arch, system, python, ollama
    UNIQUE (box_id, batch, job_id)
);
CREATE INDEX reader_reads_box ON reader_reads (box_id, model, created_at);
