-- the tail-wag (tailwag.py): the avatar's own forecast that the owner will rate an item useful. A row
-- is written with the card's claim, before the card that carries the forecast is sent. Rows are
-- only ever added: a later card for the item repeats its latest forecast, and gets a new row
-- when the card's label has changed since. The latest row of an item is the forecast that his
-- rating scores. The rating itself stays in `feedback`; the score joins the two.
CREATE TABLE rating_forecasts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id TEXT NOT NULL,
    made_at TEXT NOT NULL,
    surface TEXT NOT NULL,          -- where the card went: 'find', 'feed' or 'digest'
    label TEXT NOT NULL,            -- what the card's label said: 'surface', 'hold' or 'triaged'
    p_model REAL NOT NULL,          -- the label's record of useful ratings, shrunk to the base rate
    p_base REAL NOT NULL,           -- the base rate of useful ratings then (the baseline to beat)
    p_judge REAL,                   -- the judge's score the card showed, kept as a rival forecast
    n_label INTEGER NOT NULL,       -- rated items with this label that the forecast was built on
    useful_label INTEGER NOT NULL,  -- how many of them he had rated useful
    n_all INTEGER NOT NULL,         -- all rated items at that moment
    shown INTEGER NOT NULL,         -- 1 when the card showed the forecast, 0 when it was held back
    model TEXT NOT NULL             -- which forecaster made it
);
CREATE INDEX rating_forecasts_item ON rating_forecasts (item_id);
CREATE INDEX rating_forecasts_made ON rating_forecasts (made_at);
