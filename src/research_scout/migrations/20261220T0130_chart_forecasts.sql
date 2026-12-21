-- One row per chart-pattern signal the chart scout logged (charts.py). Paper forecasts only:
-- nothing here is an order. Every row forecasts the same kind of event, "the adjusted close
-- `horizon` trading days after bar_date is above the close on bar_date", three ways:
--   p_model  the pattern's own past hit rate, shrunk toward the base rate
--   p_base   the symbol's base rate of that event (the baseline every forecast must beat)
--   p_lore   the textbook reading of the pattern (bullish 0.60 up, bearish 0.40 up)
CREATE TABLE chart_forecasts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    made_at TEXT NOT NULL,
    symbol TEXT NOT NULL,
    bar_date TEXT NOT NULL,            -- the daily bar the pattern completed on (YYYY-MM-DD)
    pattern TEXT NOT NULL,
    direction TEXT NOT NULL,           -- bullish or bearish, as the textbooks read the pattern
    horizon INTEGER NOT NULL,          -- trading days
    close0 REAL NOT NULL,
    p_model REAL NOT NULL,
    p_base REAL NOT NULL,
    p_lore REAL NOT NULL,
    n_hist INTEGER NOT NULL,           -- past signals of this pattern the estimate is built on
    up_hist INTEGER NOT NULL,          -- how many of them were followed by a higher close
    resolved_at TEXT,
    close_h REAL,
    outcome INTEGER,                   -- 1 when the close went up, 0 otherwise; NULL until resolved
    UNIQUE (symbol, bar_date, pattern)
);
CREATE INDEX chart_forecasts_open ON chart_forecasts(outcome, bar_date);
