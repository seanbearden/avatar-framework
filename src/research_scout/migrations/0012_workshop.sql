-- the workshop (workshop.py, docs/workshop.md): pull requests to other people's projects.
-- Every attempt is recorded, including the ones that never left the sandbox, so the merge
-- rate is honest about what it cost.
CREATE TABLE workshop_repos (
    repo TEXT PRIMARY KEY,          -- owner/name
    checked_at TEXT NOT NULL,
    allowed INTEGER NOT NULL,
    verdict TEXT NOT NULL,          -- JSON: reasons, evidence, sources
    cooldown_until TEXT             -- no new attempt before this (after a closed PR)
);
CREATE TABLE workshop_attempts (
    id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    repo TEXT NOT NULL,
    issue_number INTEGER NOT NULL,
    issue_url TEXT NOT NULL,
    topic TEXT NOT NULL,
    status TEXT NOT NULL,           -- opened, gave_up, invalid, tests_failed,
                                    -- rejected_in_review, budget, error, push_failed
    reason TEXT NOT NULL,
    usd REAL NOT NULL,
    pr_url TEXT,
    detail TEXT NOT NULL            -- JSON: tests, sandbox summary, review
);
CREATE INDEX workshop_attempts_issue ON workshop_attempts(repo, issue_number);
CREATE TABLE workshop_prs (
    url TEXT PRIMARY KEY,
    repo TEXT NOT NULL,
    number INTEGER NOT NULL,
    attempt_id TEXT NOT NULL REFERENCES workshop_attempts(id),
    opened_at TEXT NOT NULL,
    state TEXT NOT NULL,            -- open, merged, closed
    state_at TEXT NOT NULL,         -- when it reached that state
    checked_at TEXT NOT NULL,
    title TEXT NOT NULL
);
