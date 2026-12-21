-- Prices the bot learned from a provider's own price list (gateway.py), per million tokens.
-- Only prices that passed the calibration check against known Claude prices are stored.
CREATE TABLE model_prices (
    model TEXT PRIMARY KEY,             -- as the scout names it, e.g. arena/gpt-6.3-astra
    usd_in_per_mtok REAL NOT NULL,
    usd_out_per_mtok REAL NOT NULL,
    source TEXT NOT NULL,
    fetched_at TEXT NOT NULL
);
