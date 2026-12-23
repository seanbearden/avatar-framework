-- what it earns (allowance.py): dollars for exploration.
--
-- `allowances` holds one row per week that has ended, written once, by the scout run that
-- makes the week's board: what the owner's useful ratings of that week earned the avatar for extra
-- vetting calls. The newest row is the one being spent, until the next is made.
CREATE TABLE allowances (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    week TEXT NOT NULL UNIQUE,      -- the week it was earned in: its first day on the owner's clock
    useful INTEGER NOT NULL,        -- cards shown in that week that he rated useful
    slots INTEGER NOT NULL,         -- cards shown in that week
    usd REAL NOT NULL,              -- min(ceiling, floor + usd_per_useful * useful)
    floor_usd REAL NOT NULL,        -- the rule as it stood when the row was made
    usd_per_useful REAL NOT NULL,
    ceiling_usd REAL NOT NULL,
    made_at TEXT NOT NULL,
    next_due TEXT NOT NULL,         -- from when the next one is due; the pace runs to here
    model TEXT NOT NULL             -- which rule made it
);

-- One row per vetting call that an allowance paid for, written when the call returns: which
-- item, of which lane, the lane's record that sent the look there, what the vetter said and
-- what the call cost. An allowance is spent when its rows add up to it.
CREATE TABLE earned_looks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    allowance_id INTEGER NOT NULL,
    looked_at TEXT NOT NULL,
    run_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    lane TEXT NOT NULL,             -- the problem triage filed the item under
    worth REAL NOT NULL,            -- what a look in the lane was taken to be worth, from:
    lane_looks INTEGER NOT NULL,    --   its looks in the window that the vetter answered
    lane_passed INTEGER NOT NULL,   --   of those, the items it passed
    lane_cards INTEGER NOT NULL,    --   its vetted cards in the window he had time to rate
    lane_useful INTEGER NOT NULL,   --   of those, the ones he rated useful
    triage_score REAL NOT NULL,
    outcome TEXT NOT NULL,          -- judged or error
    verdict TEXT,                   -- NULL unless judged
    usd REAL NOT NULL               -- what the call cost, also when its answer could not be read
);
CREATE INDEX earned_looks_allowance ON earned_looks (allowance_id);
CREATE INDEX earned_looks_item ON earned_looks (item_id);
