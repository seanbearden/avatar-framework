-- what it earns (trust.py): acting without asking.
--
-- `trust_decisions` is the avatar's copy of what GitHub says became of each setting proposal
-- its account opened: one row a pull request, written again whenever the scout run reads it.
-- The record itself is GitHub's, and the workflow that merges anything counts from there,
-- never from this table. The table saves the job the calls for what can no longer change.
CREATE TABLE trust_decisions (
    number INTEGER PRIMARY KEY,     -- the pull request
    kind TEXT NOT NULL,             -- keywords, vetting-bar, model or guidance
    outcome TEXT NOT NULL,          -- approved, declined, alone or open
    decided_at TEXT,                -- when it was merged or closed
    undone_at TEXT,                 -- when a revert of one it did alone was merged
    url TEXT NOT NULL,
    seen_at TEXT NOT NULL           -- when the job last read it from GitHub
);

-- Where each kind stood, one row whenever that changed: the bar, his decisions, the evidence,
-- whether the kind is unlocked, and the account in his minutes. The newest row of a kind is
-- where it stands now.
CREATE TABLE trust_standing (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    made_at TEXT NOT NULL,
    kind TEXT NOT NULL,
    eligible INTEGER NOT NULL,      -- 1 when the kind was on his list
    bar REAL NOT NULL,              -- 1 - ask / undo, the share of approvals it has to beat
    ask_minutes REAL NOT NULL,      -- the costs as they stood when the row was made
    undo_minutes REAL NOT NULL,
    decided INTEGER NOT NULL,       -- his decisions since the account last ran dry
    approved INTEGER NOT NULL,
    evidence REAL NOT NULL,         -- as odds against "his share is at or under the bar"
    unlocked INTEGER NOT NULL,
    balance REAL NOT NULL,          -- minutes in the account; 0 once it has run dry
    alone INTEGER NOT NULL,         -- changes made without asking, ever
    undone INTEGER NOT NULL,        -- of those, the ones he undid
    low_end REAL NOT NULL,          -- the low end of the range for his share at the same odds
    needs INTEGER,                  -- approvals in a row that would unlock it; NULL if unlocked
    fresh_starts INTEGER NOT NULL,  -- times the account ran dry
    model TEXT NOT NULL             -- which rule made it
);
CREATE INDEX trust_standing_kind ON trust_standing (kind, id);
