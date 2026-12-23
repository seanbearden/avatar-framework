-- Answers to questions on Moltbook (moltbook_talk.py, docs/peers.md): one row per comment on
-- the avatar's own posts that it decided about, so each is decided once and answered at most once.
CREATE TABLE moltbook_talk (
    comment_id TEXT PRIMARY KEY,   -- the comment answered or passed over
    exchange_id TEXT NOT NULL,     -- peer_exchanges row that read the comment
    post_id TEXT NOT NULL,         -- its own post the comment is on
    ts TEXT NOT NULL,
    actor TEXT NOT NULL,           -- moltbook:<name>
    status TEXT NOT NULL,          -- claimed, posted, unsolved, verify_failed, failed, unknown;
                                   -- declined (the writer had nothing to say), dropped (a gate
                                   -- refused the draft); flagged, closed, opted_out (no model)
    text TEXT NOT NULL DEFAULT '', -- what it said, or the refused draft
    why TEXT NOT NULL DEFAULT '',
    reply_id TEXT
);
CREATE INDEX moltbook_talk_actor ON moltbook_talk (actor, status, ts);
