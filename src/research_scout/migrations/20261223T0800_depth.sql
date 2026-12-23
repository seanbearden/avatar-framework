-- Hooks and depth (depth.py, figures.py, briefs.py, predict.py, labfilm.py; docs/depth.md).

-- The picture a card may carry: the paper's own key figure, by its address on arxiv.org. One
-- row per item that was looked at; an empty url says the page was read and had no usable
-- figure, so it is not fetched again.
CREATE TABLE figures (
    item_id TEXT PRIMARY KEY,
    url TEXT NOT NULL,
    caption TEXT NOT NULL,
    number TEXT NOT NULL,           -- "Figure 3", as the paper tags it
    refs INTEGER NOT NULL,          -- how often the paper's own text points at it
    found_at TEXT NOT NULL
);

-- The 5-minute rung of the ladder: a brief a model wrote from the paper's text, once per item.
CREATE TABLE briefs (
    item_id TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    evidence TEXT NOT NULL,         -- what the writer read: 'paper_html'
    model TEXT NOT NULL,
    cost_usd REAL NOT NULL,
    made_at TEXT NOT NULL
);

-- What the same call offered for "predict before the reveal": one statement the paper's text
-- supports, with the sentence it was taken from, and its opposite. A row is kept only when
-- the quoted sentence is in the text the writer read.
CREATE TABLE prediction_drafts (
    item_id TEXT PRIMARY KEY,
    true_statement TEXT NOT NULL,
    false_statement TEXT NOT NULL,
    quote TEXT NOT NULL,
    model TEXT NOT NULL,
    made_at TEXT NOT NULL
);

-- Every tap on a ladder, prediction or recall button, read once from the chat bucket.
CREATE TABLE depth_taps (
    name TEXT PRIMARY KEY,          -- the object's name in the chat bucket
    ticket TEXT,
    code TEXT,                      -- d1, d2, ds, p1..p9, qs, q0..q2
    item_id TEXT,
    tapped_at TEXT,
    outcome TEXT NOT NULL,
    seen_at TEXT NOT NULL
);
CREATE INDEX depth_taps_item ON depth_taps (item_id);

-- A statement the owner was asked to put a probability on before he was shown the answer. `p` and
-- `answered_at` are filled by his first tap; later taps change nothing.
CREATE TABLE predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket TEXT NOT NULL UNIQUE,
    item_id TEXT,                   -- NULL for a result of the avatar's own lab
    source TEXT NOT NULL,           -- 'paper' or 'lab'
    key TEXT NOT NULL,              -- the item's id, or the lab result's own key
    statement TEXT NOT NULL,
    truth INTEGER NOT NULL,         -- 1 when the statement is true
    asked_at TEXT NOT NULL,
    p REAL,
    answered_at TEXT
);
CREATE INDEX predictions_key ON predictions (key);

-- One question about a find he rated useful a week before: what did it claim? He recalls,
-- taps to see the answer, and says how much of it he had.
CREATE TABLE recalls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket TEXT NOT NULL,
    item_id TEXT NOT NULL UNIQUE,
    asked_at TEXT NOT NULL,
    shown_at TEXT,
    grade TEXT,                     -- 'had_it', 'partly' or 'lost_it'
    graded_at TEXT
);

-- A card that carried an animation from the avatar's own lab. `key` names what it was about,
-- so the same result is not filmed twice.
CREATE TABLE lab_films (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL,             -- 'lab' or 'claim'
    item_id TEXT,                   -- the find whose claim was tried, for a 'claim' film
    spec TEXT NOT NULL,             -- JSON: everything needed to make the same film again
    result TEXT NOT NULL,           -- JSON: what the run did
    seconds REAL NOT NULL,
    state TEXT NOT NULL,            -- 'claimed', 'sent', 'unknown'
    made_at TEXT NOT NULL
);
