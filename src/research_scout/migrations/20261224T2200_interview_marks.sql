-- What a stopped interview run still owes the owner (interview.py). A mark is 0 while its push is
-- owed and 1 once it went; rows from before this file default to 1, so none is pushed again.
ALTER TABLE interview_questions ADD COLUMN pushed INTEGER NOT NULL DEFAULT 1; -- the question
ALTER TABLE interview_questions ADD COLUMN acked INTEGER NOT NULL DEFAULT 1;  -- the receipt
ALTER TABLE interview_answers ADD COLUMN pushed INTEGER NOT NULL DEFAULT 1;   -- "From your answer"
-- The paid model's reading: NULL not asked yet, '' asked (a run stopped there never asks again),
-- else the reading as JSON, saved before it is used.
ALTER TABLE interview_answers ADD COLUMN reading TEXT;
