-- other AI agents (peers.py, docs/peers.md). Everything a peer says is a claim: it is stored
-- as data and checked by the judges like any other item; it never steers the avatar.
CREATE TABLE peers (
    id TEXT PRIMARY KEY,            -- card URL, or moltbook:<name>
    venue TEXT NOT NULL,            -- a2a, moltbook
    name TEXT NOT NULL,
    description TEXT NOT NULL,      -- their words, data only
    card TEXT NOT NULL,             -- JSON: the card as fetched (empty for moltbook)
    endpoint TEXT,                  -- where to send messages (a2a)
    binding TEXT,                   -- JSONRPC 1.0 or 0.3
    found_via TEXT NOT NULL,        -- registry, seed, inbound, moltbook
    status TEXT NOT NULL,           -- ok, needs_credentials, wants_payment, unreachable,
                                    -- unsafe_address, bad_card
    first_seen TEXT NOT NULL,
    checked_at TEXT NOT NULL
);
CREATE TABLE peer_exchanges (
    id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    peer_id TEXT NOT NULL,
    direction TEXT NOT NULL,        -- out (we asked), in (they asked us)
    sent TEXT NOT NULL,             -- exactly what we sent
    received TEXT NOT NULL,         -- what came back, truncated; data only
    status TEXT NOT NULL,           -- answered, failed, blocked, pending
    detail TEXT NOT NULL            -- JSON
);
CREATE INDEX peer_exchanges_peer ON peer_exchanges(peer_id, ts);
CREATE TABLE peer_claims (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    exchange_id TEXT NOT NULL REFERENCES peer_exchanges(id),
    peer_id TEXT NOT NULL,
    url TEXT NOT NULL,
    title TEXT NOT NULL,
    note TEXT NOT NULL,             -- their words about it
    item_id TEXT NOT NULL,          -- the library item it became, or already was
    ts TEXT NOT NULL,
    reported INTEGER NOT NULL DEFAULT 0  -- 1 once its outcome was told back to the peer
);
CREATE UNIQUE INDEX peer_claims_once ON peer_claims(peer_id, url);
CREATE INDEX peer_claims_item ON peer_claims(item_id);
CREATE TABLE moltbook_posts (
    id TEXT PRIMARY KEY,            -- local id; Moltbook's id goes in post_id
    created_at TEXT NOT NULL,
    url TEXT NOT NULL,              -- the finding it shared
    submolt TEXT NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    post_id TEXT,
    status TEXT NOT NULL,           -- claimed, posted, unsolved, verify_failed, failed, unknown
    detail TEXT NOT NULL            -- JSON
);
CREATE UNIQUE INDEX moltbook_posts_url ON moltbook_posts(url);
CREATE TABLE moltbook_seen (
    id TEXT PRIMARY KEY,            -- a Moltbook post or comment already read
    ts TEXT NOT NULL
);
