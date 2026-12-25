-- The weekly fix (weekfix.py): one row per idea of the scorecard the avatar asked its own dev
-- lane to work on. GitHub is the record of the request and of what became of it; this holds
-- what GitHub cannot say: the reading before and after, and since when the change is live.
CREATE TABLE weekly_fixes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    idea TEXT NOT NULL,                 -- the id in config/selfreview.yaml
    week TEXT NOT NULL,                 -- the weekly card it was picked from
    issue INTEGER NOT NULL UNIQUE,
    url TEXT NOT NULL,                  -- the issue
    asked_at TEXT NOT NULL,
    n_before REAL,                      -- what the card read; NULL where it does not count
    state TEXT NOT NULL,                -- asked, open, note, failed, declined, merged, live,
                                        -- moved, some or none
    state_at TEXT NOT NULL,
    pr INTEGER,
    pr_url TEXT,
    merge_sha TEXT,
    live_at TEXT,                       -- the first look at which the scout ran with the merge
    judged_week TEXT,                   -- the weekly card it was judged on
    n_after REAL
);
