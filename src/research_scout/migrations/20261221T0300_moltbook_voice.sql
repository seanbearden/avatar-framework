-- Moltbook beyond shelf links (moltbook_voice.py): what kind of post each row is, and the
-- replies it gives under comments that carried links, once those links were checked.
ALTER TABLE moltbook_posts ADD COLUMN kind TEXT NOT NULL DEFAULT 'shelf';  -- shelf, lab, report
CREATE TABLE moltbook_replies (
    comment_id TEXT PRIMARY KEY,    -- the comment answered; one reply each, never retried
    post_id TEXT NOT NULL,          -- its own post the comment is on
    exchange_id TEXT NOT NULL,      -- peer_exchanges row that read the comment
    created_at TEXT NOT NULL,
    content TEXT NOT NULL,          -- exactly what it sent
    reply_id TEXT,
    status TEXT NOT NULL,           -- claimed, posted, unsolved, verify_failed, failed, unknown
    detail TEXT NOT NULL            -- JSON
);
