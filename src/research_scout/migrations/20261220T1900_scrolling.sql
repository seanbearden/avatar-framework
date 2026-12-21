-- The displaced-scrolling measure (scrolling.py): app open and close events from the owner's
-- iPhone automations, and the weekly summaries. Private: nothing here is ever posted.
CREATE TABLE scroll_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,               -- the public page's clock, UTC ISO 8601
    app TEXT NOT NULL,              -- instagram, ...
    event TEXT NOT NULL,            -- open or close
    UNIQUE (ts, app, event)
);
CREATE INDEX scroll_events_ts ON scroll_events (ts);
CREATE TABLE scroll_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    week TEXT NOT NULL,             -- ISO week, e.g. 2026-W52
    summary TEXT NOT NULL           -- JSON: what the report page said, as numbers
);
