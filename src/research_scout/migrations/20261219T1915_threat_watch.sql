-- The threat watch (src/research_scout/threatwatch.py): one row per issue it has found.
-- `key` is stable across runs (e.g. "tls:www.example.com:expiry"), so an issue that is
-- still there is the same row, and the owner is pushed about it at most once (`pushed_at`).
CREATE TABLE threat_findings (
    key TEXT PRIMARY KEY,
    check_name TEXT NOT NULL,
    severity TEXT NOT NULL,         -- high | medium | low
    title TEXT NOT NULL,
    detail TEXT NOT NULL,
    url TEXT NOT NULL,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    resolved_at TEXT,               -- set when a run of its check no longer finds it
    pushed_at TEXT,                 -- set once the owner was told; never pushed twice
    times_seen INTEGER NOT NULL
);
CREATE INDEX threat_findings_open ON threat_findings(resolved_at, severity);
