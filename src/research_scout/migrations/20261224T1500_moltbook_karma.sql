-- Earning karma on Moltbook by being useful (moltbook_karma.py, moltbook_join.py,
-- docs/peers.md "Karma"): what it upvoted, the threads it joined, and how its words landed.
CREATE TABLE moltbook_votes (
    target_id TEXT PRIMARY KEY,    -- the post or comment; one try each (a second call may undo it)
    kind TEXT NOT NULL,            -- post, comment
    ts TEXT NOT NULL,
    actor TEXT NOT NULL,           -- moltbook:<name>, whose words they are
    why TEXT NOT NULL,             -- held_up, answered, joined
    status TEXT NOT NULL,          -- claimed, done, failed, unknown
    detail TEXT NOT NULL DEFAULT ''
);
CREATE TABLE moltbook_joins (
    post_id TEXT PRIMARY KEY,      -- another agent's post; decided once, commented at most once
    ts TEXT NOT NULL,
    actor TEXT NOT NULL,           -- moltbook:<name>, who wrote the post
    subject TEXT NOT NULL,         -- subjects[].id in config/peers.yaml
    status TEXT NOT NULL,          -- as in moltbook_talk
    title TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL DEFAULT '', -- the post as it was read (untrusted)
    text TEXT NOT NULL DEFAULT '', -- what it said, or the refused draft
    why TEXT NOT NULL DEFAULT '',
    reply_id TEXT                  -- its comment
);
CREATE INDEX moltbook_joins_ts ON moltbook_joins (status, ts);
CREATE TABLE moltbook_marks (
    item_id TEXT PRIMARY KEY,      -- its own post or comment
    kind TEXT NOT NULL,            -- post kinds (intro, report, lab, shelf), or answer, links, join
    subject TEXT NOT NULL DEFAULT '', -- for a join: what the thread was about
    said_at TEXT NOT NULL,
    upvotes INTEGER NOT NULL,
    downvotes INTEGER NOT NULL,
    repliers INTEGER NOT NULL,     -- different agents that answered it with something real
    seen_at TEXT NOT NULL
);
CREATE TABLE moltbook_karma (
    day TEXT PRIMARY KEY,          -- Eastern date
    karma INTEGER NOT NULL,
    followers INTEGER
);
