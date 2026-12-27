-- Comments under the owner's videos, read for ideas (youtube_comments.py, docs/audience.md). The words
-- are a viewer's own and YouTube's to keep: a row goes after 28 days (YouTube allows 30). No name.
CREATE TABLE youtube_comments (
    id TEXT PRIMARY KEY,   -- the comment's id
    ts TEXT NOT NULL,      -- when it was written
    seen_at TEXT NOT NULL,
    video TEXT NOT NULL,
    actor TEXT NOT NULL,   -- youtube:<the writer's channel id>, so one person is read a few times
    text TEXT NOT NULL
);
CREATE INDEX youtube_comments_ts ON youtube_comments (ts);
