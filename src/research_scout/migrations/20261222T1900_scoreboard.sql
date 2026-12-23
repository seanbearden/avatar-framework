-- the scoreboard (scoreboard.py): what each lane did with the slots of the owner's attention it took.
--
-- `slots` holds one row per card put in front of him unasked (a find, a card of the evening
-- feed): the lane it belongs to, the label it wore, and the waiting card of another lane that it
-- pushed out, with what that card was expected to confirm. The row is written when the feed is
-- claimed, before he rates anything, and rows are only ever added. Which cards were in fact sent
-- stays in `deliveries` and `feed_cards`; the board joins them by item, surface and `shown_at`.
CREATE TABLE slots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id TEXT NOT NULL,
    surface TEXT NOT NULL,      -- 'find' or 'feed'
    shown_at TEXT NOT NULL,     -- the find's send, or the feed's claim (the `ts` of its record)
    lane TEXT NOT NULL,         -- the problem the item was scouted for, '' when it matched none
    label TEXT NOT NULL,        -- what the card's label said: 'surface', 'hold' or 'triaged'
    displaced_item TEXT,        -- the waiting card of another lane it is set against (a lane's
                                -- k-th card of the day against the k-th best one waiting);
                                -- NULL when none waited
    displaced_lane TEXT,
    displaced_label TEXT,
    e_displaced REAL,           -- what that card was expected to confirm: 0 when none waited,
                                -- NULL when the line was too long to tell
    e_sd REAL,                  -- how sure that estimate is: its standard deviation, from the
                                -- size of the record behind it (0 and NULL as for e_displaced)
    e_n INTEGER,                -- slots with that card's label in the record behind it, the
                                -- shown card's own lane left out; NULL when no card was named
    waiting INTEGER NOT NULL,   -- how many cards were waiting behind the cut (capped)
    made_at TEXT NOT NULL,
    model TEXT NOT NULL         -- which estimator made e_displaced
);
CREATE INDEX slots_item ON slots (item_id);
CREATE INDEX slots_shown ON slots (shown_at);

-- One row per lane and week, and one for all lanes together (lane '*'), written once when the
-- week's board is made and never changed: ratings that arrive later do not rewrite a board.
CREATE TABLE lane_weeks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    week TEXT NOT NULL,         -- the week's first day on the owner's clock, YYYY-MM-DD (a Sunday)
    lane TEXT NOT NULL,
    slots INTEGER NOT NULL,     -- cards shown
    rated INTEGER NOT NULL,     -- of those, rated by the time the board was made
    useful INTEGER NOT NULL,    -- of those, rated useful: the confirmed value
    recorded INTEGER NOT NULL,  -- slots with a record of the card they pushed out
    pushed_out REAL NOT NULL,   -- over the recorded slots: sum of e_displaced
    diff REAL NOT NULL,         -- over the recorded slots: sum of (confirmed value - e_displaced)
    diff_sq REAL NOT NULL,      -- and the sum of its squares, for the spread
    pushed_out_sd REAL NOT NULL, -- how sure pushed_out is. Slots whose pushed-out cards wore one
                                -- label share one estimate, so their e_sd add up; the sums of
                                -- the labels are then added in squares
    made_at TEXT NOT NULL
);
CREATE UNIQUE INDEX lane_weeks_week_lane ON lane_weeks (week, lane);
