-- the weekly interview (interview.py): one question a week to the owner, his answers, and what
-- the avatar made of them. Private: nothing here is ever posted.
CREATE TABLE interview_questions (
    id TEXT PRIMARY KEY,            -- q<yyyymmdd>-<16 hex>, also the answer link's key
    asked_at TEXT NOT NULL,
    kind TEXT NOT NULL,             -- disagreement, knew_it, quiet, parked, open
    subject TEXT NOT NULL,          -- a problem id, a parked id, or an open question's key
    question TEXT NOT NULL,
    why TEXT NOT NULL,              -- the evidence that made it this week's question
    status TEXT NOT NULL,           -- asked, answered, skipped, expired
    closed_at TEXT
);
CREATE TABLE interview_answers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question_id TEXT NOT NULL REFERENCES interview_questions(id),
    ts TEXT NOT NULL,
    text TEXT NOT NULL,             -- the owner's words, verbatim
    outcome TEXT,                   -- NULL until read: proposed, no_change, kept, error
    detail TEXT
);
