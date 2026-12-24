-- Indexes for lookups that would read a large table end to end once the library holds a year.
-- `python scripts/library_growth.py compare` measures each, before and after.
-- judgements by item: failed_calls' per-item count, and every "this item's latest <judge>"
-- lookup (latest_payload, held.work_held, scoreboard, bibliography). judgements_lookup leads
-- with judge_version, so these could only use its judge prefix: all of one judge's rows.
CREATE INDEX IF NOT EXISTS judgements_item ON judgements (item_id, judge);
-- costs by run: chat.merge_spend asks once for every spend record still in the bucket.
CREATE INDEX IF NOT EXISTS costs_run ON costs (run_id);
-- items by when the scout first saw them: the digest's and flow's counts of a day.
CREATE INDEX IF NOT EXISTS items_first_seen ON items (first_seen);
