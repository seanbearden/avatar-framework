-- The hardware lane (hardware.py): each device design the avatar made, by revision, and what
-- its devices reported. Private: nothing here is ever posted.
CREATE TABLE hw_designs (
    device_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    status TEXT NOT NULL,           -- proposed | declined | merged | built
    design TEXT NOT NULL,           -- JSON: hardware.Design
    pr_number INTEGER,
    pr_url TEXT,
    extra TEXT,                     -- JSON: merged_at, built_at, order_page, online_said, ...
    updated TEXT NOT NULL,
    PRIMARY KEY (device_id, revision)
);
CREATE TABLE hw_readings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,               -- the public service's clock, UTC ISO 8601
    device_id TEXT NOT NULL,
    key TEXT NOT NULL,              -- an ESPHome id the device declares, e.g. scd40_co2
    value REAL NOT NULL,
    UNIQUE (ts, device_id, key)
);
CREATE INDEX hw_readings_device_ts ON hw_readings (device_id, ts);
