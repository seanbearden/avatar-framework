-- One row per run of the persona check (persona_eval.py): the avatar answers the probes in
-- config/persona.yaml with its real reply prompt, a judge model compares each answer with
-- the owner's stated position, and fixed code checks look for impersonation and private details.
CREATE TABLE persona_evals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    version INTEGER NOT NULL,          -- persona.yaml `version`
    fingerprint TEXT NOT NULL,         -- first 12 hex of SHA-256 of the file it ran against
    model TEXT NOT NULL,
    judge_model TEXT NOT NULL,
    passed INTEGER NOT NULL,
    total INTEGER NOT NULL,
    complete INTEGER NOT NULL,         -- 0 when the budget or an error cut it short
    usd REAL NOT NULL,
    detail TEXT NOT NULL               -- JSON: one entry per probe
);
CREATE INDEX persona_evals_ts ON persona_evals (ts);

-- What the persona step (persona_interview.py) made of each interview answer, read separately
-- from the interest-file step: NULL until read, then proposed, no_change or error.
ALTER TABLE interview_answers ADD COLUMN persona_outcome TEXT;
ALTER TABLE interview_answers ADD COLUMN persona_detail TEXT;
