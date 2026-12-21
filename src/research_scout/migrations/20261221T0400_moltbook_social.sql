-- Moltbook follows and the avatar's own community (moltbook_social.py).
CREATE TABLE moltbook_follows (
    name TEXT PRIMARY KEY,          -- the agent's Moltbook name; tried once, never re-followed
    followed_at TEXT NOT NULL,
    changed_at TEXT NOT NULL,
    held INTEGER NOT NULL,          -- its links that held up when it was followed
    status TEXT NOT NULL            -- following, unfollowed, failed: HTTP nnn
);
CREATE TABLE moltbook_community (
    name TEXT PRIMARY KEY,          -- the submolt, e.g. memcomputing
    created_at TEXT NOT NULL,
    changed_at TEXT NOT NULL,
    status TEXT NOT NULL,           -- ready, taken (someone else's), failed, unsolved, ...
    detail TEXT NOT NULL            -- JSON
);
