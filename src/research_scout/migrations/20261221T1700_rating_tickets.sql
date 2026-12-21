-- rating buttons in Telegram (ratings.py). A ticket stands for one item the avatar showed the owner
-- with buttons; the buttons carry the ticket, never the item. A tap is an object in the chat
-- bucket, read once and recorded here with what became of it.
CREATE TABLE rating_tickets (
    ticket TEXT PRIMARY KEY,
    item_id TEXT NOT NULL,
    issued_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
CREATE INDEX rating_tickets_item ON rating_tickets (item_id, expires_at);

CREATE TABLE rating_taps (
    name TEXT PRIMARY KEY,      -- the tap object's name in the chat bucket
    ticket TEXT,
    kind TEXT,
    tapped_at TEXT,
    outcome TEXT NOT NULL,      -- 'rated', or why the tap was not recorded as a rating
    seen_at TEXT NOT NULL
);
