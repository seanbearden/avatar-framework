-- which library item a photographed paper is. UNUSED since 2026-12-19 (the owner: he will never
-- photograph papers); kept because migrations only grow.
CREATE TABLE vision_links (
    note_id TEXT NOT NULL REFERENCES vision_notes(id),
    item_id TEXT NOT NULL REFERENCES items(id),
    how TEXT NOT NULL,              -- arxiv_id or title
    ts TEXT NOT NULL,
    PRIMARY KEY (note_id, item_id)
);
CREATE INDEX vision_links_item ON vision_links(item_id);
