-- where AI could save the owner time (timesaver.py): an idea he can have built carries a ticket
-- (chat bucket, timesaver/tickets/); his tap sets the status: built or set_aside.
ALTER TABLE timesaver_ideas ADD COLUMN ticket TEXT;
ALTER TABLE timesaver_ideas ADD COLUMN status TEXT;
