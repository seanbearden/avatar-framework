-- what a lane earns (shares.py): its place in the feed's line follows its record.
--
-- `lane_weights` holds one row per lane and week, written once, by the scout run that makes
-- the week's board. The feed uses the rows of the newest week for as long as they are fresh.
CREATE TABLE lane_weights (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    week TEXT NOT NULL,         -- the last week counted: its first day on the owner's clock (a Sunday)
    lane TEXT NOT NULL,
    slots REAL NOT NULL,        -- the lane's slots up to the end of that week, old ones fading
    useful REAL NOT NULL,       -- of those, confirmed useful
    expected REAL NOT NULL,     -- what cards with the same labels confirmed in the other lanes
    sd REAL NOT NULL,           -- one standard deviation of useful - expected for a lane that
                                -- is no different from the others
    lift REAL NOT NULL,         -- (useful - expected) / (slots + prior * V / V0), V being
                                -- sd squared and V0 its part from the lane's own cards
    weight REAL NOT NULL,       -- exp(gain * lift), within [1 / cap, cap]
    spread REAL NOT NULL,       -- by chance alone such a lane's weight lies within
                                -- [1 / spread, spread] (two standard deviations)
    made_at TEXT NOT NULL,
    model TEXT NOT NULL         -- which rule made the lift
);
CREATE UNIQUE INDEX lane_weights_week_lane ON lane_weights (week, lane);

-- One row per feed and lane: what the weights and the last slot did, written with the feed's
-- claim. The counts are of the feed as it was claimed; which cards were in fact sent stays in
-- `feed_cards`.
CREATE TABLE feed_shares (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    day TEXT NOT NULL,          -- the feed's day on the owner's clock, YYYY-MM-DD
    lane TEXT NOT NULL,
    weight REAL NOT NULL,       -- the lane's weight in force (1 when it had none)
    by_judges INTEGER NOT NULL, -- cards the judges' order alone gave it
    by_weight INTEGER NOT NULL, -- cards the weighted order alone gave it
    shown INTEGER NOT NULL,     -- cards it had in the feed
    explored INTEGER NOT NULL,  -- of those, the ones only the last slot brought in
    made_at TEXT NOT NULL
);
CREATE UNIQUE INDEX feed_shares_day_lane ON feed_shares (day, lane);

-- One row per card that came in through the last slot: the best waiting card of the lane he
-- had seen nothing from for the longest.
CREATE TABLE explore_slots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    day TEXT NOT NULL,
    item_id TEXT NOT NULL,
    lane TEXT NOT NULL,
    place INTEGER NOT NULL,     -- its place in the judges' line, 1 being the top
    unseen_since TEXT,          -- when the lane last had a card shown; NULL when never
    made_at TEXT NOT NULL
);
CREATE INDEX explore_slots_day ON explore_slots (day);
