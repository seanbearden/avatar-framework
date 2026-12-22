-- Bluesky conversations (bsky_talk.py, docs/audience.md): one row per message addressed to the
-- avatar that it decided about, so each is decided once and answered at most once.
CREATE TABLE bsky_talk (
    event_id TEXT PRIMARY KEY,  -- audience_events.id
    ts TEXT NOT NULL,
    actor TEXT NOT NULL,
    status TEXT NOT NULL,       -- claimed, posted, failed, unknown; declined (the writer had
                                -- nothing to say), dropped (a gate refused the draft); flagged,
                                -- not_for_me, gone, closed, opted_out (no model was called)
    root_uri TEXT,              -- the thread it belongs to
    text TEXT NOT NULL DEFAULT '',  -- what it said, or the refused draft
    why TEXT NOT NULL DEFAULT '',
    uri TEXT,                   -- our reply
    cid TEXT
);
CREATE INDEX bsky_talk_actor ON bsky_talk (actor, status, ts);
