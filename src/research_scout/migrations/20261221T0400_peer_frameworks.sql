-- OpenClaw and Hermes agents (peers_frameworks.py, docs/peers.md). Both serve a public A2A
-- card but answer only callers that hold a bearer token their operator issued, so the avatar
-- can talk to one only after that agent offers it a token ("a2a_callback").
ALTER TABLE peers ADD COLUMN framework TEXT NOT NULL DEFAULT '';  -- openclaw, hermes or ''
CREATE TABLE peer_credentials (
    origin TEXT PRIMARY KEY,        -- https://host[:port] the token may be sent to, and only it
    card_url TEXT NOT NULL,         -- the card the offer named (same origin)
    token TEXT NOT NULL,            -- their token for their door; never logged, never shown
    offered_by TEXT NOT NULL,       -- hashed sender of the offer (the door's sender key)
    offered_at TEXT NOT NULL,
    used_at TEXT,
    failures INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX peer_credentials_by ON peer_credentials(offered_by, offered_at);
