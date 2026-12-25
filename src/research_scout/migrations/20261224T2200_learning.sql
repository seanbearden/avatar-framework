-- The line of questions on a find (learning.py, docs/follow.md): how hard this try was set, 1 to 3.
ALTER TABLE follows ADD COLUMN level INTEGER NOT NULL DEFAULT 1;
