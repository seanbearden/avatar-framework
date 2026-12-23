-- the self-review (selfreview.py): the avatar's scorecard of itself, one row per card it made.
--
-- A card reads one probe for each idea of the owner's brainstorm (config/selfreview.yaml) and the
-- pass marks of the 30-day test. `kind` is 'first' (the first card ever, made once), 'week'
-- (the card of a week that has ended) or 'test' (the 30-day test's verdict, made once and never
-- made again). Rows are only ever added: a card is what was true when it was made.
CREATE TABLE scorecards (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,         -- 'first', 'week' or 'test'
    period TEXT NOT NULL,       -- the week's Sunday, or the day the card stands for
    until TEXT NOT NULL,        -- the moment the probes read up to
    made_at TEXT NOT NULL,
    body TEXT NOT NULL,         -- JSON: {"status": {idea: status}, "n": {idea: number},
                                -- "marks": {mark: passed}, "numbers": {...}}
    told INTEGER NOT NULL,      -- 1 when the owner was pushed about it, 0 when nothing had changed
    UNIQUE (kind, period)
);
