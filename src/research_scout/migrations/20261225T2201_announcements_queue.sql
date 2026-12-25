-- Posts in words the owner approved with a tap, for the notebook to send once each beside the
-- announcements in config/memory.yaml.
CREATE TABLE announcements_queue (
    key TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    record TEXT NOT NULL            -- JSON: notebook.Announcement
);
