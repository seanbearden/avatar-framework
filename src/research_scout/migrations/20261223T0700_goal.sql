-- one goal a week (goal.py): the lane the avatar tries to bring the owner one useful card from.
--
-- `weekly_goals` holds one row per week in which a goal was set, or in which none could be
-- (`lane` is NULL then and `why` says why). The first columns are written when the goal is
-- set, by the scout run that makes the board of the week before. The columns from `judged_at`
-- on are written once, when the goal's own week has ended and has had its day of grace.
CREATE TABLE weekly_goals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    week TEXT NOT NULL UNIQUE,   -- the week the goal is for: its first day on the owner's clock
    lane TEXT,                   -- the goal: one card of this lane that he rates useful
    twin TEXT,                   -- the lane nothing is done for, to compare with; NULL without
    why TEXT NOT NULL,           -- with no lane: why no goal was set
    weeks INTEGER NOT NULL,      -- weeks of record the numbers below were counted over
    hits INTEGER,                -- of those, the weeks in which the lane had a useful card
    useful INTEGER,              -- the lane's useful cards in those weeks
    chance REAL,                 -- what that record gives as the chance of one in the days left
    twin_hits INTEGER,
    twin_useful INTEGER,
    twin_chance REAL,
    open_lanes INTEGER NOT NULL, -- lanes a goal could have been set for
    idle TEXT NOT NULL,          -- the lanes with nothing in line, as a JSON list
    slots_cap INTEGER NOT NULL,  -- the terms it was set under: last slots of evening feeds,
    looks_cap INTEGER NOT NULL,  --   and looks by the vetter, at most
    starts_at TEXT NOT NULL,     -- the week on his clock, as moments
    ends_at TEXT NOT NULL,
    set_at TEXT NOT NULL,
    said_at TEXT,                -- when the closing message of a feed said the goal
    dropped_at TEXT,             -- when the goal was switched off under it; NULL otherwise
    judged_at TEXT,
    shown INTEGER,               -- the lane's cards of the week
    rated INTEGER,
    got INTEGER,                 -- of those, rated useful by then; the goal is met from 1 on
    aimed INTEGER,               -- cards that came in through the goal's slot and were shown
    looks INTEGER,               -- looks made for the goal
    met INTEGER,
    twin_shown INTEGER,
    twin_rated INTEGER,
    twin_got INTEGER,
    twin_met INTEGER,
    told_at TEXT,                -- when the closing message of a feed said how it ended
    model TEXT NOT NULL          -- which rule set it
);

-- One row per card that came into a feed through the goal's slot: the best waiting card of
-- the goal's lane, in the feed's last slot. A day's rows replace those of an earlier claim of
-- the same day (a feed Telegram refused whole), as in `explore_slots`. A row is written when
-- the feed is claimed. Whether the card went out is `feed_cards`' to say (the same item and
-- day, in state sent or unknown), and only then has the goal used one of its slots.
CREATE TABLE goal_slots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    week TEXT NOT NULL,
    day TEXT NOT NULL,          -- the feed's day on the owner's clock, YYYY-MM-DD
    item_id TEXT NOT NULL,
    lane TEXT NOT NULL,
    place INTEGER NOT NULL,     -- its place in the judges' line, 1 being the top
    made_at TEXT NOT NULL
);
CREATE INDEX goal_slots_week ON goal_slots (week);
CREATE INDEX goal_slots_day ON goal_slots (day);

-- One row per look by the vetter that went to the goal's lane ahead of the lane the looks'
-- own rule had next (allowance.py). The look itself, with its cost, is a row of
-- `earned_looks` like any other.
CREATE TABLE goal_looks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    week TEXT NOT NULL,
    looked_at TEXT NOT NULL,
    run_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    lane TEXT NOT NULL,
    verdict TEXT                -- NULL when the look failed
);
CREATE INDEX goal_looks_week ON goal_looks (week);
