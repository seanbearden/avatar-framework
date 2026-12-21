-- how the owner shows up on GitHub (presence.py): each week's public snapshot, the checks that
-- failed and the suggestions given, so next week can say what was fixed and what moved.
CREATE TABLE presence_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    login TEXT NOT NULL,
    snapshot TEXT NOT NULL,         -- JSON: public profile, repos, READMEs as read
    suggestions TEXT NOT NULL       -- JSON list: what the model suggested (grounded only)
);
CREATE TABLE presence_findings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES presence_runs(id),
    key TEXT NOT NULL,              -- stable across weeks, e.g. no-license:spinsat
    severity TEXT NOT NULL,
    subject TEXT NOT NULL,
    text TEXT NOT NULL
);
CREATE INDEX presence_findings_run ON presence_findings(run_id);
