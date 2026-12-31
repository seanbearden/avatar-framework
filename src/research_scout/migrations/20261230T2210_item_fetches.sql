-- when each item's own text was last fetched, and when it was last seen to change (dates.py).
-- Kept from this migration on: an item fetched only before it has no row, and its cards say
-- nothing of the kind rather than guess.
CREATE TABLE item_fetches (
    item_id TEXT PRIMARY KEY,
    fetched_at TEXT NOT NULL,       -- the last fetch that brought text; a failed one is not here
    updated TEXT,                   -- the day the source itself says it was last updated
    changed_at TEXT,                -- the last fetch that brought other words than the one before
    kind TEXT NOT NULL DEFAULT '',  -- what the evidence was: readme, paper_html, page, ...
    mark TEXT NOT NULL DEFAULT ''   -- its fingerprint (details.fingerprint)
);
