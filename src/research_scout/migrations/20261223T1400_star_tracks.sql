-- How a repository's stars arrived (stars.py): the picture on a repository's card. One row per
-- repository item, written once by the scout run that first had it in line for the feed.
-- `points` is a JSON list of [ISO time, stars by then]; an empty list means GitHub was asked
-- and gave nothing usable, so no later run asks again.
CREATE TABLE IF NOT EXISTS star_tracks (
    item_id TEXT PRIMARY KEY,
    points TEXT NOT NULL,
    stars INTEGER NOT NULL,
    fetched_at TEXT NOT NULL
);
