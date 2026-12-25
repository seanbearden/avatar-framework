-- What the avatar's conversations bring back to the owner (asks.py, docs/audience.md): one row per
-- message read for him and per held draft, so each is read, shown and answered once.
CREATE TABLE asks (
    id TEXT PRIMARY KEY,            -- also the ticket in the chat bucket
    key TEXT NOT NULL UNIQUE,       -- read:<message>, or draft:<table>:<row>
    ts TEXT NOT NULL,
    venue TEXT NOT NULL,            -- moltbook, bluesky, a2a
    actor TEXT NOT NULL,
    kind TEXT NOT NULL,             -- idea, offer, question, draft; none (nothing for the owner)
    status TEXT NOT NULL,           -- none; pending, asked, skipped, built, approved, posted,
                                    -- unknown, failed, refused, expired
    target TEXT NOT NULL,           -- JSON: where an answer goes
    card TEXT NOT NULL,             -- JSON: what he is shown
    text TEXT NOT NULL DEFAULT '',  -- the words he approved, exactly
    why TEXT NOT NULL DEFAULT '',
    tries INTEGER NOT NULL DEFAULT 0,
    reply_id TEXT,
    asked_at TEXT,
    answered_at TEXT,
    told INTEGER NOT NULL DEFAULT 0 -- 1: he was told that an approved answer did not go out
);
CREATE INDEX asks_status ON asks (status, ts);
CREATE INDEX asks_actor ON asks (actor, ts);
