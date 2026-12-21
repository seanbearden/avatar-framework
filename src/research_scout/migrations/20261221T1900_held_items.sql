-- the held pile (held.py): every item the vetter called promising but thin, and what became
-- of it. One row per item; an item that is held again after it was settled starts over.
CREATE TABLE held_items (
    item_id TEXT PRIMARY KEY,
    held_at TEXT NOT NULL,              -- when the vetter said "hold": its time counts from here
    judgement_id INTEGER NOT NULL,      -- the vetting judgement this row last took account of
    fingerprint TEXT NOT NULL,          -- of the evidence the vetter last read; '' when none was kept
    sketch TEXT NOT NULL DEFAULT '',    -- of the same text: a JSON list of hashes, to say how much changed
    evidence TEXT NOT NULL,             -- what that was: paper_html, paper_pdf, readme, page, abstract_only
    checked_at TEXT,                    -- the last free look for new evidence
    checks INTEGER NOT NULL DEFAULT 0,  -- free looks so far
    looks INTEGER NOT NULL DEFAULT 0,   -- second looks by the vetter so far (these cost money)
    state TEXT NOT NULL,                -- 'waiting', 'graduated', 'dropped' or 'closed'
    reason TEXT NOT NULL DEFAULT '',    -- why it left the pile, in words
    settled_at TEXT                     -- when it left the pile
);
CREATE INDEX held_items_state ON held_items (state);
