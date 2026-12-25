-- Every verification puzzle Moltbook set and how it ended (moltbook_solver.py, docs/peers.md):
-- the avatar's own record of what the grader accepts. Moltbook serves the same text again, and
-- never says what the right answer was, so this is the only way to learn from a wrong one.
CREATE TABLE moltbook_puzzles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    text TEXT NOT NULL,     -- the challenge as served
    rules TEXT,             -- what the fixed rules read, if anything
    sent TEXT,              -- the answer sent, if any
    outcome TEXT NOT NULL   -- right, wrong, unknown (no reply to the answer), unsolved (none sent)
);
CREATE INDEX moltbook_puzzles_text ON moltbook_puzzles (text, outcome);
