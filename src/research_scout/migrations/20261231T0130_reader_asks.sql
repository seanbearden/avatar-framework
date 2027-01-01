-- Questions the avatar leaves in the line of a reader box, and what the model there answered
-- (docs/home-model.md). A model's words: never given to a model that has tools.
CREATE TABLE reader_asks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,       -- UTC ISO 8601
    box_id TEXT NOT NULL,
    batch TEXT NOT NULL,
    model TEXT NOT NULL,
    urgent INTEGER NOT NULL,        -- 1: before everything that waits
    job_id TEXT NOT NULL,
    job TEXT NOT NULL,              -- JSON: id and system, prompt, schema, temperature, ...
    answered_at TEXT,               -- the public service's clock
    answer TEXT,                    -- JSON: {text, seconds, tokens_in, tokens_out} or {error}
    UNIQUE (batch, job_id)
);
