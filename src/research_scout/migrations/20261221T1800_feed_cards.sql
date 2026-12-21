-- the quiet feed (feed.py): every card it has shown or may have shown, so that an item is in
-- at most one feed, and the long read each feed closed with.
CREATE TABLE feed_cards (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id TEXT NOT NULL,
    day TEXT NOT NULL,      -- the feed's day on the owner's clock, YYYY-MM-DD
    kind TEXT NOT NULL,     -- 'vetted', 'triaged' or 'long_read'
    state TEXT NOT NULL,    -- 'claimed' (saved before the send), 'sent', 'unknown' (may have arrived)
    ts TEXT NOT NULL
);
CREATE INDEX feed_cards_item ON feed_cards (item_id);
CREATE INDEX feed_cards_day ON feed_cards (day);
