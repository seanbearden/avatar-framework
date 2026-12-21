-- what was pushed to the owner. An event log: claimed, then sent, failed or unknown.
CREATE TABLE deliveries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    item_id TEXT NOT NULL REFERENCES items(id),
    channel TEXT NOT NULL,
    event TEXT NOT NULL,
    detail TEXT
);
CREATE INDEX deliveries_item ON deliveries(item_id);
