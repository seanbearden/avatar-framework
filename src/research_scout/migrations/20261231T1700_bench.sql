-- The avatar's own benchmark for judging finds (bench.py, docs/bench.md).
CREATE TABLE bench_items (
    bench TEXT NOT NULL,            -- the plan's id in config/reader.yaml
    item_id TEXT NOT NULL,
    useful INTEGER,                 -- his rating when the test began: 1, 0, or NULL for none
    round INTEGER,                  -- the round of the blind part it is in, or NULL
    PRIMARY KEY (bench, item_id)
);
CREATE TABLE bench_answers (
    bench TEXT NOT NULL,
    item_id TEXT NOT NULL,
    model TEXT NOT NULL,
    asked TEXT NOT NULL,            -- a fingerprint of the question, the same for every model
    score REAL,                     -- relevance x merit, or NULL when no usable answer came
    seconds REAL NOT NULL DEFAULT 0,
    usd REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (bench, item_id, model)
);
CREATE TABLE bench_cards (
    bench TEXT NOT NULL,
    model TEXT NOT NULL,            -- the model on trial
    pair INTEGER NOT NULL,          -- one find only it picked, and one only today's model picked
    side TEXT NOT NULL,             -- 'new' or 'now'
    item_id TEXT NOT NULL,
    place INTEGER NOT NULL,         -- the shuffled order the cards go out in
    sent_at TEXT,
    rating TEXT,                    -- useful, not_useful, knew_it; from an earlier rating or the card
    earlier INTEGER NOT NULL DEFAULT 0,  -- 1: he had rated it before the card was due
    PRIMARY KEY (bench, model, item_id)
);
