-- fix pull requests the presence lane opened on the owner's public repos (presence_fix.py): one row
-- per pull request, so a fix waiting on him is not opened twice and one he closed is never
-- opened again.
CREATE TABLE presence_fixes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    key TEXT NOT NULL,              -- the finding it fixes, e.g. no-license:spinsat
    repo TEXT NOT NULL,             -- owner/name
    number INTEGER NOT NULL,
    url TEXT NOT NULL,
    state TEXT NOT NULL             -- open, merged or closed
);
CREATE INDEX presence_fixes_key ON presence_fixes(key, repo);
