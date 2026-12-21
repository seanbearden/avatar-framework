-- the people log (people.py). Names come from text in view, public schedules and rosters, or
-- the owner's calendar; never from a face. Private like the rest of vision.
CREATE TABLE people (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    name_key TEXT NOT NULL UNIQUE,  -- folded spelling, so "Dr. Dana Smith" is "dana smith"
    org TEXT,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    brief TEXT,                     -- the last public-web brief
    brief_at TEXT
);
CREATE TABLE people_sightings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id INTEGER NOT NULL REFERENCES people(id),
    note_id TEXT NOT NULL,          -- the capture; no foreign key, results merge in any order
    at TEXT NOT NULL,
    how TEXT NOT NULL,              -- in_view, schedule, roster, calendar
    confidence TEXT NOT NULL,
    context TEXT NOT NULL
);
CREATE INDEX people_sightings_person ON people_sightings(person_id);
CREATE INDEX people_sightings_note ON people_sightings(note_id);
