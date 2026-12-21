-- One row per experiment the lab ran (lab.py). The spec is everything needed to run it
-- again: kind, sizes, seed. Results are pooled across rows with the same parameters.
CREATE TABLE lab_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    kind TEXT NOT NULL,                 -- threshold, scaling or spinsat
    spec TEXT NOT NULL,                 -- JSON
    result TEXT NOT NULL,               -- JSON
    seconds REAL NOT NULL,
    ok INTEGER NOT NULL,                -- 0 when the worker failed; result then holds the error
    solver TEXT NOT NULL DEFAULT ''     -- e.g. "spinsat 0.5.3"; empty for the built-in solvers
);
CREATE INDEX lab_runs_kind ON lab_runs(kind, id);
