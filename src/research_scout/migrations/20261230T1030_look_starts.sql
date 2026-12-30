-- A look that has started and whose row in earned_looks is not written yet. It is deleted in the
-- commit that writes that row. One left behind is a job stopped mid-look: what the call cost is
-- then read from `costs` (rows after cost_from of the same run and item), so the allowance still
-- sees a paid look that never got its verdict.
CREATE TABLE look_starts (
    id INTEGER PRIMARY KEY,
    allowance_id INTEGER NOT NULL,
    run_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    cost_from INTEGER NOT NULL
);
