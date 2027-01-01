-- Comments under the owner's videos are shown to him with a drafted reply (youtube_replies.py,
-- docs/youtube.md). A viewer's answer to a reply of his is kept too, under its first comment.
ALTER TABLE youtube_comments ADD COLUMN parent TEXT NOT NULL DEFAULT '';  -- '' for a first comment
ALTER TABLE youtube_comments ADD COLUMN thread TEXT NOT NULL DEFAULT '';  -- what was said before it
ALTER TABLE youtube_comments ADD COLUMN state TEXT NOT NULL DEFAULT '';   -- '', shown, answered
ALTER TABLE youtube_comments ADD COLUMN shown_at TEXT;
