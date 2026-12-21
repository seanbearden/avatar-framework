-- the workshop talks (workshop_talk.py): asking first on projects that want it, one revision
-- after a review, and every comment it posts, so the daily comment cap is counted from the
-- record and not from memory.
ALTER TABLE workshop_prs ADD COLUMN fork TEXT;
ALTER TABLE workshop_prs ADD COLUMN branch TEXT;
ALTER TABLE workshop_prs ADD COLUMN base_sha TEXT;
ALTER TABLE workshop_prs ADD COLUMN issue_number INTEGER;
ALTER TABLE workshop_prs ADD COLUMN revisions INTEGER NOT NULL DEFAULT 0;
ALTER TABLE workshop_prs ADD COLUMN feedback_seen TEXT;  -- newest review already handled
CREATE TABLE workshop_asks (
    repo TEXT NOT NULL,
    issue_number INTEGER NOT NULL,
    comment_url TEXT NOT NULL,
    asked_at TEXT NOT NULL,
    state TEXT NOT NULL,            -- asked, approved, declined, expired, used
    decided_at TEXT,
    PRIMARY KEY (repo, issue_number)
);
CREATE TABLE workshop_comments (
    url TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    repo TEXT NOT NULL,
    number INTEGER NOT NULL,
    kind TEXT NOT NULL              -- ask, revision
);
