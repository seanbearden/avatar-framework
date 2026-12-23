-- the papers the avatar keeps for the owner (bibliography.py): one row per paper, written once.
CREATE TABLE bibliography (
    paper_id TEXT PRIMARY KEY,      -- 'arxiv:2612.01234', also when a link on another site led to it
    item_id TEXT NOT NULL,          -- the library item it was kept for
    citekey TEXT NOT NULL UNIQUE,   -- never changes, so a \cite{} of it never breaks
    title TEXT NOT NULL,
    abstract TEXT NOT NULL,
    authors TEXT NOT NULL,          -- JSON list
    categories TEXT NOT NULL,       -- JSON list, the paper's primary category first
    published TEXT NOT NULL,        -- ISO-8601 UTC
    kept_at TEXT NOT NULL,
    zotero_key TEXT,                -- its item in the owner's Zotero library; NULL until filed
    zotero_at TEXT                  -- when it was filed; never filed twice, also if he deletes it
);
