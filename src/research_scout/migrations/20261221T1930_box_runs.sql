-- Lab boxes (box.py): what each spare computer at home reported for a job the avatar planned.
-- Kept apart from lab_runs: seconds on one machine are not seconds on another.
CREATE TABLE box_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,       -- the public service's clock, UTC ISO 8601
    box_id TEXT NOT NULL,
    batch TEXT NOT NULL,
    job_id TEXT NOT NULL,
    spec TEXT NOT NULL,             -- JSON: the planned job (family, n, alpha, seed, variant, ...)
    result TEXT NOT NULL,           -- JSON: {runs: [{claimed, verified, seconds}], version} or {error}
    machine TEXT NOT NULL,          -- JSON: cpu, arch, cores, system, python
    UNIQUE (box_id, batch, job_id)
);
CREATE INDEX box_runs_box ON box_runs (box_id, created_at);
