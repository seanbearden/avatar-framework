-- Taking a find he rated useful further (follow.py, docs/follow.md): one row per try of a find.
CREATE TABLE follows (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id TEXT NOT NULL REFERENCES items(id),
    round INTEGER NOT NULL,            -- 1, then one more for each Useful on a result
    state TEXT NOT NULL,               -- unread (the source did not open), running, lab, done
    route TEXT NOT NULL DEFAULT '',    -- experiment, repo, lab, read_only
    plan TEXT NOT NULL DEFAULT '{}',   -- JSON: the claim, the program, the bars set beforehand
    job_id TEXT NOT NULL DEFAULT '',   -- the sandbox job it waits for
    tries INTEGER NOT NULL DEFAULT 0,  -- sandbox runs of this plan, or failed reads
    result TEXT NOT NULL DEFAULT '{}', -- JSON: what came back
    outcome TEXT NOT NULL DEFAULT '',  -- held_up, did_not, unclear, measured, could_not_run,
                                       -- read_only
    ran INTEGER NOT NULL DEFAULT 0,    -- 1 when something was actually measured
    card TEXT NOT NULL DEFAULT '',     -- what he is sent
    started_at TEXT NOT NULL,
    done_at TEXT,
    sent_at TEXT,
    rating TEXT,                       -- his latest rating of the result
    rated_at TEXT,
    UNIQUE (item_id, round)
);
CREATE INDEX follows_state ON follows(state, started_at);
