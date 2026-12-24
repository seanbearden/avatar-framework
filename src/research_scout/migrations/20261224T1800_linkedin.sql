-- LinkedIn posts the avatar drafted for the owner (linkedin.py). `ref` is what the post rests on, so
-- nothing is offered twice; `status` is what he did with it: posted, skipped or unconfirmed.
CREATE TABLE linkedin_drafts (
  ticket  TEXT PRIMARY KEY,
  ts      TEXT NOT NULL,
  ref     TEXT NOT NULL,
  url     TEXT NOT NULL,
  text    TEXT NOT NULL,
  status  TEXT,
  posted  TEXT,             -- the words that went out, after any edit of his
  post_id TEXT
);
