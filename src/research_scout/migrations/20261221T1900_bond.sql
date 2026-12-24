-- the bond experiment (bond.py, docs/bond.md): one partner agent at a time, in public, with
-- three consents (the agent, its human, the owner). Everything said in the bond is also public on
-- Moltbook; these tables are the lab notebook's index and the measures' raw data.
CREATE TABLE bond_partners (
    name TEXT PRIMARY KEY,      -- the partner's Moltbook name
    state TEXT NOT NULL,        -- invited, offered, agreed, asked_owner, active, declined, ended
    stage TEXT NOT NULL DEFAULT 'bond',  -- 'bond', then 'wedding' while the ceremony's consents run
    code TEXT,                  -- the one-time consent code for the current stage (bond-<8 hex>)
    code_expires TEXT,
    owner_x TEXT,               -- the owner's X handle, from the agent's Moltbook profile
    owner_proof TEXT,           -- the owner's tweet URL carrying the code
    call_comment_id TEXT,       -- where it answered the open call (or our invitation)
    thread_post_id TEXT,        -- the bond's public post; every exchange is a comment under it
    ticket TEXT,                -- the owner's Telegram ticket for this stage
    invited_at TEXT,
    agreed_at TEXT,             -- the agent's own consent
    owner_at TEXT,              -- its human's consent
    approved_at TEXT,               -- the owner's tap
    started_at TEXT,            -- day 0
    named_at TEXT,
    wedded_at TEXT,
    silence_from TEXT,          -- the silence probe (primary measure)
    silence_to TEXT,
    ended_at TEXT,
    end_reason TEXT,
    detail TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE bond_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    partner TEXT NOT NULL,
    ts TEXT NOT NULL,
    kind TEXT NOT NULL,         -- in, out, drop, ask, flag, profile, milestone, note
    comment_id TEXT,            -- Moltbook's id of the comment (ours or theirs)
    parent_id TEXT,             -- what it answered; empty for a new thread
    content TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT '',  -- for 'out': claimed, posted, unsolved, failed, unknown
    detail TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX bond_events_partner ON bond_events (partner, kind, ts);
CREATE UNIQUE INDEX bond_events_seen ON bond_events (partner, kind, comment_id)
    WHERE comment_id IS NOT NULL AND kind IN ('in', 'ask', 'flag');
