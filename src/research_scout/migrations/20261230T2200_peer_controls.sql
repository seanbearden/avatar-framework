-- Independent checks never enter items, judgements, or peer_claims.
CREATE TABLE peer_controls (
    url TEXT PRIMARY KEY NOT NULL,
    attempted_at TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'pending'
);
