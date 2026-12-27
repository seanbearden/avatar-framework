-- The avatar's own expedition (docs/expedition.md, expedition.py).
CREATE TABLE trip_legs (
    id TEXT PRIMARY KEY,             -- <trip>/<leg>: rehearsal, choose, choose-blank, day-01..., rerun, home
    trip TEXT NOT NULL,
    leg TEXT NOT NULL,
    state TEXT NOT NULL,             -- claimed (being started), running, done
    session TEXT NOT NULL DEFAULT '',
    usd_limit REAL NOT NULL,
    usd REAL,                        -- what the platform says it cost; NULL until known
    report TEXT NOT NULL DEFAULT '', -- JSON as the avatar wrote it, checked; '' when there was none
    why TEXT NOT NULL DEFAULT '',    -- why there was no report
    started_at TEXT NOT NULL,
    done_at TEXT,
    told_at TEXT                     -- when the owner was sent its message
);
CREATE INDEX trip_legs_trip ON trip_legs(trip, started_at);

CREATE TABLE trip_questions (
    id TEXT PRIMARY KEY,             -- <leg id>#<n>
    trip TEXT NOT NULL,
    ts TEXT NOT NULL,
    place TEXT NOT NULL,             -- comment (a Moltbook thread), post (a new one), issue (GitHub)
    target TEXT NOT NULL,            -- the thread's id, the submolt, or owner/name
    title TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL,              -- its words: a wish for the writer, or exactly what would go out
    why TEXT NOT NULL DEFAULT ''     -- why it was not taken on; '' while it may still go out
);
