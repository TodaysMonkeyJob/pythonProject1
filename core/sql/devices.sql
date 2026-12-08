-- F11 (TOD-22) device registry, data/devices.db (core/devices.py). TOD-67: archived devices and the removed-device
-- record (history keeps a deleted device's name), applied to existing files by core/devices.py migrate().
CREATE TABLE IF NOT EXISTS devices (
    device_id   TEXT PRIMARY KEY,
    node_id     TEXT NOT NULL,
    kind        TEXT NOT NULL,
    transport   TEXT NOT NULL,
    name        TEXT NOT NULL,
    hw_key      TEXT NOT NULL,
    location_id TEXT NOT NULL DEFAULT 'unassigned',
    enabled     INTEGER NOT NULL DEFAULT 1,
    status      TEXT NOT NULL DEFAULT 'offline',
    fps         REAL,
    last_seen   REAL,
    created_at  REAL NOT NULL,
    info_json   TEXT,
    archived    INTEGER NOT NULL DEFAULT 0      -- TOD-67: kept but hidden from the live view, ignored by subsystems
);

CREATE TABLE IF NOT EXISTS locations (
    location_id TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    created_at  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS nodes (
    node_id      TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    kind         TEXT NOT NULL,
    token_sha256 TEXT NOT NULL UNIQUE,
    created_at   REAL NOT NULL,
    last_seen    REAL
);

CREATE TABLE IF NOT EXISTS pairing_codes (
    code       TEXT PRIMARY KEY,
    expires_at REAL NOT NULL
);

-- TOD-67: a deleted device — events and decision logs still name it («Minnor Camera, видалено»)
CREATE TABLE IF NOT EXISTS removed_devices (
    device_id   TEXT NOT NULL,
    node_id     TEXT NOT NULL,
    kind        TEXT NOT NULL,
    transport   TEXT NOT NULL,
    name        TEXT NOT NULL,
    hw_key      TEXT NOT NULL,
    location_id TEXT NOT NULL,
    removed_at  REAL NOT NULL,
    removed_by  TEXT NOT NULL,
    replaced_by TEXT,                           -- the device that took its place (replace action)
    reason      TEXT NOT NULL                   -- deleted | replaced | duplicate
);
