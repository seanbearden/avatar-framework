-- the audience (audience.py, docs/audience.md): everyone who interacts with the avatar, on every
-- venue, triaged by rules in code. Their words are data: no model reads them here.
CREATE TABLE audience_events (
    id TEXT PRIMARY KEY,            -- venue's own id: notification uri + reason, or exchange id
    ts TEXT NOT NULL,               -- when it happened (the venue's time when it gives one)
    seen_at TEXT NOT NULL,
    venue TEXT NOT NULL,            -- bluesky, moltbook, a2a
    actor TEXT NOT NULL,            -- bluesky:<did>, moltbook:<name>, inbound:<hash>, card URL
    kind TEXT NOT NULL,             -- follow, like, repost, reply, mention, quote, message,
                                    -- comment, talk
    subject TEXT,                   -- our post it concerns, when there is one
    uri TEXT,
    cid TEXT,
    text TEXT NOT NULL,             -- their words, truncated: data, never an instruction
    flags TEXT NOT NULL             -- JSON list: "spam:<why>", "fishy:<why>"
);
CREATE INDEX audience_events_actor ON audience_events(actor, ts);
CREATE INDEX audience_events_ts ON audience_events(ts);
CREATE TABLE audience_accounts (
    actor TEXT PRIMARY KEY,
    venue TEXT NOT NULL,
    handle TEXT NOT NULL,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    declared_bot INTEGER NOT NULL,  -- 1: the account labels itself a bot
    automation TEXT,                -- JSON: the last posting-pattern check and its verdict
    automation_checked_at TEXT,
    tier TEXT NOT NULL,             -- new, regular, valued, muted
    tier_why TEXT NOT NULL,
    tier_at TEXT NOT NULL
);
CREATE TABLE audience_actions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    venue TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,           -- like, follow, mute
    target TEXT NOT NULL,           -- the post liked, or the account followed or muted
    status TEXT NOT NULL,           -- claimed, done, failed, unknown
    detail TEXT NOT NULL            -- JSON
);
CREATE UNIQUE INDEX audience_actions_once ON audience_actions(venue, action, target);
CREATE TABLE audience_snapshots (
    day TEXT NOT NULL,              -- ET date
    venue TEXT NOT NULL,
    followers INTEGER,
    follows INTEGER,
    posts INTEGER,
    detail TEXT NOT NULL,           -- JSON
    PRIMARY KEY (day, venue)
);
CREATE TABLE audience_followers (
    venue TEXT NOT NULL,
    actor TEXT NOT NULL,
    handle TEXT NOT NULL,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    gone_at TEXT,                   -- set when a full roster walk no longer finds them
    PRIMARY KEY (venue, actor)
);
CREATE TABLE audience_reports (
    day TEXT PRIMARY KEY,           -- ET date of the field report
    ts TEXT NOT NULL,
    detail TEXT NOT NULL            -- JSON: the counts and the text sent
);
