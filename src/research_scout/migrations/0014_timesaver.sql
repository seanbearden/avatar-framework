-- where AI could save the owner time (timesaver.py): the ideas it gave, so none repeats.
CREATE TABLE timesaver_ideas (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    key TEXT NOT NULL,              -- a hash of the idea's title words, for "not again"
    title TEXT NOT NULL,
    idea TEXT NOT NULL              -- JSON: the whole idea, with the evidence ids it cited
);
