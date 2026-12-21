-- triage guidance the arena drafted and is testing (arena.py). The text is kept so a winner
-- can be proposed word for word; `tag` is the fingerprint its judgements carry.
CREATE TABLE prompt_candidates (
    tag TEXT PRIMARY KEY,
    guidance TEXT NOT NULL,
    parent_tag TEXT NOT NULL,
    model TEXT NOT NULL,            -- the free model that drafted it and that tests it
    created_at TEXT NOT NULL,
    status TEXT NOT NULL            -- testing, won, lost
);
