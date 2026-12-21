-- signed agent cards (card_sign.py, docs/ai-security.md): the key each peer signed its card
-- with, pinned on first sight. A different key waits in `pending` for 30 days before it
-- replaces the pin; meanwhile the peer is filed as key_changed and not talked to.
CREATE TABLE peer_keys (
    peer_id TEXT PRIMARY KEY,       -- peers.id (the card URL)
    thumbprint TEXT NOT NULL,       -- RFC 7638 thumbprint, or 'unsigned' once a pin lapsed
    pinned_at TEXT NOT NULL,
    verified_at TEXT NOT NULL,
    pending TEXT,
    pending_since TEXT
);
