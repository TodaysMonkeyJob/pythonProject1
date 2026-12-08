"""
Device registry (F11 / TOD-22): every camera, microphone and sensor of the network, with its location.

SQLite ``data/devices.db`` (WAL, like the identity registry): the orchestrator writes what discovery finds, the
dashboard Devices page changes locations / names / ``enabled``, modules read it. A device is identified by a stable
``device_id`` = kind + hash of (node, hardware key), so the same USB camera keeps its id and location across
re-plugs and restarts. New devices are registered as ``unassigned`` and ``enabled``.

Changes are published as ``device_online`` / ``device_offline`` / ``device_updated`` events (source ``system``).

TOD-67 device management: a device can be **archived** (kept, ``enabled`` off, hidden from the live view, ignored by
every subsystem), **deleted** (its row goes to ``removed_devices``, so history still names it, ``device_removed``
event) or **replaced** by a new one (the new device takes the old one's location and ``enabled``; the old one is
archived or deleted). The same physical device is never registered twice: a new hardware key whose identity — serial
number / MAC in its info, or an RTSP URL without credentials — matches a known device updates that device instead.
Schema: ``core/sql/devices.sql``.
"""
import hashlib
import json
import os
import re
import secrets
import sqlite3
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from urllib.parse import urlsplit

from core.events import UNASSIGNED, Event, make_event

KINDS = ("camera", "mic", "gas")
TRANSPORTS = ("local", "continuity", "browser", "rtsp", "edge", "picamera")
SCHEMA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sql", "devices.sql")
COLUMNS = ("device_id", "node_id", "kind", "transport", "name", "hw_key", "location_id", "enabled", "status", "fps",
           "last_seen", "created_at", "info_json", "archived")
REMOVED_COLUMNS = ("device_id", "node_id", "kind", "transport", "name", "hw_key", "location_id", "removed_at",
                   "removed_by", "replaced_by", "reason")
IDENTITY_FIELDS = ("serial", "serial_number", "mac", "mac_address")
DEFAULT_PORTS = {"rtsp": 554, "rtsps": 322, "http": 80, "https": 443}


def identity_key(kind: str, info: Optional[Dict[str, Any]]) -> Optional[str]:
    """
    TOD-67: what makes two hardware keys the same physical device — its serial number or MAC (from the device
    info), else a stream URL without credentials, default port and trailing slash. None = no such identity.
    """
    info = info or {}
    for field in IDENTITY_FIELDS:
        value = str(info.get(field) or "").strip().lower().replace("-", ":")
        if value:
            return f"{kind}|{field.split('_')[0]}|{value}"
    source = info.get("source")
    if isinstance(source, str) and "://" in source:
        url = urlsplit(source.strip())
        scheme, host = url.scheme.lower(), (url.hostname or "").lower()
        port = url.port if url.port and url.port != DEFAULT_PORTS.get(scheme) else None
        path = url.path.rstrip("/") + (f"?{url.query}" if url.query else "")
        return f"{kind}|url|{scheme}://{host}{f':{port}' if port else ''}{path}"
    return None


def make_device_id(kind: str, node_id: str, hw_key: str) -> str:
    """Stable id, e.g. ``camera-3f2a9c01d4``."""
    return f"{kind}-{hashlib.sha1(f'{node_id}|{hw_key}'.encode()).hexdigest()[:10]}"


def slug(name: str) -> str:
    """Location id from a name: ``Room B`` → ``room_b`` (Cyrillic kept)."""
    value = re.sub(r"[^\w]+", "_", name.strip().lower(), flags=re.UNICODE).strip("_")
    return value[:64] or UNASSIGNED


class DeviceRegistry:
    def __init__(self, path: str = "data/devices.db", node_id: Optional[str] = None,
                 publish: Optional[Callable[[Event], None]] = None, clock: Callable[[], float] = time.time):
        """
        :param node_id: This machine (devices it registers belong to it)
        :param publish: Called with every device_* event; None = no bus
        """
        from core.events import default_node_id

        self.path = path
        self.node_id = node_id or default_node_id()
        self.publish = publish
        self.clock = clock
        if path != ":memory:":
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._lock = threading.RLock()
        self.db = sqlite3.connect(path, timeout=10, isolation_level=None, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA busy_timeout=10000")
        self.migrate()
        self.db.execute("INSERT OR IGNORE INTO locations (location_id, name, created_at) VALUES (?, ?, ?)",
                        (UNASSIGNED, "Unassigned", self.clock()))

    def migrate(self) -> None:
        """Creates the tables (``core/sql/devices.sql``) and adds TOD-67's ``archived`` to an older file."""
        with self._lock:
            columns = {row[1] for row in self.db.execute("PRAGMA table_info(devices)")}
            if columns and "archived" not in columns:
                self.db.execute("ALTER TABLE devices ADD COLUMN archived INTEGER NOT NULL DEFAULT 0")
            with open(SCHEMA_FILE, encoding="utf-8") as f:
                self.db.executescript(f.read())

    def close(self) -> None:
        with self._lock:
            self.db.close()

    # --- reads ------------------------------------------------------------------------------------------------------

    def _row(self, row) -> Dict[str, Any]:
        device = dict(zip(COLUMNS, row, strict=True))
        device["enabled"] = bool(device["enabled"])
        device["archived"] = bool(device["archived"])
        device["info"] = json.loads(device.pop("info_json") or "{}")
        return device

    def get(self, device_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self.db.execute(f"SELECT {', '.join(COLUMNS)} FROM devices WHERE device_id = ?",
                                  (device_id,)).fetchone()
        return self._row(row) if row else None

    def list_devices(self, kind: Optional[str] = None, status: Optional[str] = None,
                     node_id: Optional[str] = None, include_archived: bool = False) -> List[Dict[str, Any]]:
        """:param include_archived: TOD-67 — archived devices only for the Devices page and the registry itself;
        every subsystem reads the active ones"""
        query, args = f"SELECT {', '.join(COLUMNS)} FROM devices WHERE 1=1", []
        if not include_archived:
            query += " AND archived = 0"
        for column, value in (("kind", kind), ("status", status), ("node_id", node_id)):
            if value is not None:
                query += f" AND {column} = ?"
                args.append(value)
        with self._lock:
            rows = self.db.execute(query + " ORDER BY kind, created_at", args).fetchall()
        return [self._row(r) for r in rows]

    def active_ids(self) -> set:
        """:return: ids of the devices that feed the system (not archived; deleted ones are gone)"""
        with self._lock:
            return {r[0] for r in self.db.execute("SELECT device_id FROM devices WHERE archived = 0")}

    def removed(self) -> List[Dict[str, Any]]:
        """:return: deleted devices (newest first) — history keeps their names"""
        with self._lock:
            rows = self.db.execute(f"SELECT {', '.join(REMOVED_COLUMNS)} FROM removed_devices "
                                   "ORDER BY removed_at DESC").fetchall()
        return [dict(zip(REMOVED_COLUMNS, r, strict=True)) for r in rows]

    def replacement_candidates(self, device_id: str) -> List[Dict[str, Any]]:
        """
        :return: devices the given one probably replaced: same node, kind and name, and silent since before this one
                 first appeared (a camera swapped for a new one of the same model) — the dashboard offers «Replace»
        """
        device = self.get(device_id)
        if device is None:
            return []
        out = []
        for other in self.list_devices(kind=device["kind"], node_id=device["node_id"]):
            if other["device_id"] == device_id or other["status"] == "online":
                continue
            if other["name"].strip().lower() != device["name"].strip().lower():
                continue
            if (other["last_seen"] or other["created_at"]) <= device["created_at"]:
                out.append(other)
        return out

    def list_locations(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self.db.execute("SELECT location_id, name FROM locations ORDER BY location_id = ? DESC, name",
                                   (UNASSIGNED,)).fetchall()
        return [{"location_id": r[0], "name": r[1]} for r in rows]

    # --- writes -----------------------------------------------------------------------------------------------------

    def seen(self, kind: str, transport: str, name: str, hw_key: str, info: Optional[Dict[str, Any]] = None,
             location_id: Optional[str] = None, enabled: Optional[bool] = None,
             node_id: Optional[str] = None) -> Tuple[Dict[str, Any], bool]:
        """
        Registers (if new) and marks a device online.

        :param node_id: The node the device belongs to (a paired phone / Pi); this registry's node by default
        :param location_id: Location for a NEW device (a seed / the node's choice); existing devices keep theirs
        :param enabled: ``enabled`` for a NEW device
        :return: (device, changed) — changed = it was new, offline before, or its info changed
        """
        if kind not in KINDS or transport not in TRANSPORTS:
            raise ValueError(f"kind {kind!r} / transport {transport!r} not supported")
        node_id = node_id or self.node_id
        device_id = make_device_id(kind, node_id, hw_key)
        now, info_json = self.clock(), json.dumps(info or {}, sort_keys=True)
        with self._lock:
            old = self.get(device_id) or self._by_hw_key(kind, node_id, hw_key)
            if old is None:                         # TOD-67: the same physical device under a new hardware key
                old = self._by_identity(kind, node_id, identity_key(kind, info))
                if old is not None:
                    self.db.execute("UPDATE devices SET hw_key = ? WHERE device_id = ?", (hw_key, old["device_id"]))
            if old is not None:
                device_id = old["device_id"]
            if old is None:
                location = location_id or UNASSIGNED
                self._ensure_location(location)
                self.db.execute(f"INSERT INTO devices ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})",
                                (device_id, node_id, kind, transport, name, hw_key, location,
                                 1 if enabled is None else int(enabled), "online", None, now, now, info_json, 0))
            else:
                self.db.execute("UPDATE devices SET status = 'online', last_seen = ?, transport = ?, info_json = ? "
                                "WHERE device_id = ?", (now, transport, info_json, device_id))
        device = self.get(device_id)
        changed = old is None or old["status"] != "online" or old["info"] != device["info"]
        if old is None or old["status"] != "online":
            self._emit("device_online", device, new=old is None)
        return device, changed

    def _by_hw_key(self, kind: str, node_id: str, hw_key: str) -> Optional[Dict[str, Any]]:
        row = self.db.execute(f"SELECT {', '.join(COLUMNS)} FROM devices WHERE kind = ? AND node_id = ? AND "
                              "hw_key = ?", (kind, node_id, hw_key)).fetchone()
        return self._row(row) if row else None

    def _by_identity(self, kind: str, node_id: str, key: Optional[str]) -> Optional[Dict[str, Any]]:
        if key is None:
            return None
        for device in self.list_devices(kind=kind, node_id=node_id, include_archived=True):
            if identity_key(kind, device["info"]) == key:
                return device
        return None

    def offline(self, device_id: str, status: str = "offline") -> Optional[Dict[str, Any]]:
        """Marks a device offline (unplugged) or ``error`` (its pipeline keeps failing)."""
        with self._lock:
            old = self.get(device_id)
            if old is None or old["status"] == status:
                return old
            self.db.execute("UPDATE devices SET status = ? WHERE device_id = ?", (status, device_id))
        device = self.get(device_id)
        self._emit("device_offline", device)
        return device

    def update(self, device_id: str, location_id: Optional[str] = None, name: Optional[str] = None,
               enabled: Optional[bool] = None, fps: Optional[float] = None) -> Dict[str, Any]:
        """Dashboard / node edits; emits ``device_updated`` (fps-only updates are silent)."""
        old = self.get(device_id)
        if old is None:
            raise KeyError(f"Unknown device {device_id!r}")
        # Only real changes (an echo of the same values from a node must not bounce back and forth)
        location_id = None if location_id == old["location_id"] else location_id
        name = None if name is not None and name.strip() == old["name"] else name
        enabled = None if enabled is not None and bool(enabled) == old["enabled"] else enabled
        sets, args = [], []
        if location_id is not None:
            self._ensure_location(location_id)
            sets.append("location_id = ?")
            args.append(location_id)
        if name is not None:
            if not name.strip():
                raise ValueError("Empty device name")
            sets.append("name = ?")
            args.append(name.strip()[:80])
        if enabled is not None:
            sets.append("enabled = ?")
            args.append(int(enabled))
        if fps is not None:
            sets.append("fps = ?")
            args.append(round(float(fps), 1))
        if sets:
            with self._lock:
                self.db.execute(f"UPDATE devices SET {', '.join(sets)} WHERE device_id = ?", (*args, device_id))
        device = self.get(device_id)
        if location_id is not None or name is not None or enabled is not None:
            self._emit("device_updated", device)
        return device

    # --- TOD-67: archive, delete, replace, duplicates -------------------------------------------------------------

    def archive(self, device_id: str, archived: bool = True) -> Dict[str, Any]:
        """Archive (kept, switched off, hidden from the live view, ignored by the subsystems) or bring back."""
        old = self.get(device_id)
        if old is None:
            raise KeyError(f"Unknown device {device_id!r}")
        if old["archived"] == bool(archived):
            return old
        with self._lock:
            self.db.execute("UPDATE devices SET archived = ?, enabled = ? WHERE device_id = ?",
                            (int(archived), 0 if archived else 1, device_id))
        device = self.get(device_id)
        self._emit("device_updated", device)        # enabled off → its pipeline stops, modules drop it
        return device

    def delete(self, device_id: str, by: str = "dashboard", replaced_by: Optional[str] = None,
               reason: str = "deleted", force: bool = False) -> Dict[str, Any]:
        """
        Removes a device; its name stays in ``removed_devices`` for the history. A connected device would be found
        again by the next scan, so it is refused unless ``force`` — archive it instead.

        :raise KeyError: unknown device. :raise ValueError: the device is online
        """
        device = self.get(device_id)
        if device is None:
            raise KeyError(f"Unknown device {device_id!r}")
        if device["status"] == "online" and not force:
            raise ValueError("пристрій підключений: від'єднайте його або заархівуйте")
        if device["enabled"]:
            device = self.update(device_id, enabled=False)          # stop pipelines / readers first
        with self._lock:
            self.db.execute(f"INSERT INTO removed_devices ({', '.join(REMOVED_COLUMNS)}) VALUES "
                            f"({', '.join('?' * len(REMOVED_COLUMNS))})",
                            (device_id, device["node_id"], device["kind"], device["transport"], device["name"],
                             device["hw_key"], device["location_id"], self.clock(), by, replaced_by, reason))
            self.db.execute("DELETE FROM devices WHERE device_id = ?", (device_id,))
        self._emit("device_removed", device, reason=reason, replaced_by=replaced_by)
        return device

    def replace(self, new_id: str, old_id: str, by: str = "dashboard", old_action: str = "archive"
                ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        The new device takes the old one's place: its location (so the microphone of that location wakes for it and
        it joins the same fuzzy inputs) and ``enabled``; the old one is archived or deleted. The calibration is
        copied by the caller (``core.sensor_calibration``), it lives outside this registry.

        :return: (new device, old device as it was)
        """
        new, old = self.get(new_id), self.get(old_id)
        if new is None or old is None:
            raise KeyError(f"Unknown device {new_id if new is None else old_id!r}")
        if new_id == old_id or new["kind"] != old["kind"]:
            raise ValueError("a device is replaced by another device of the same kind")
        if old_action not in ("archive", "delete"):
            raise ValueError("old_action: archive | delete")
        with self._lock:
            info = {**new["info"], "replaces": old_id}
            self.db.execute("UPDATE devices SET info_json = ? WHERE device_id = ?",
                            (json.dumps(info, sort_keys=True), new_id))
        new = self.update(new_id, location_id=old["location_id"], enabled=True)
        if old_action == "delete":
            self.delete(old_id, by=by, replaced_by=new_id, reason="replaced", force=True)
        else:
            self.archive(old_id)
            with self._lock:
                info = {**old["info"], "replaced_by": new_id}
                self.db.execute("UPDATE devices SET info_json = ? WHERE device_id = ?",
                                (json.dumps(info, sort_keys=True), old_id))
        return self.get(new_id), old

    def merge_duplicates(self, by: str = "migration") -> List[Tuple[str, str]]:
        """
        Devices registered twice before TOD-67 (same node, kind and identity: serial / MAC / URL without
        credentials): the most recently seen one is kept and takes the location of the older one when it has none;
        the others are deleted with ``reason`` duplicate. :return: [(removed id, kept id)]
        """
        groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
        for device in self.list_devices(include_archived=True):
            key = identity_key(device["kind"], device["info"])
            if key is not None:
                groups.setdefault((device["node_id"], device["kind"], key), []).append(device)
        merged = []
        for devices in groups.values():
            if len(devices) < 2:
                continue
            devices.sort(key=lambda d: (d["status"] == "online", d["last_seen"] or 0), reverse=True)
            keep = devices[0]
            for duplicate in devices[1:]:
                if keep["location_id"] == UNASSIGNED and duplicate["location_id"] != UNASSIGNED:
                    keep = self.update(keep["device_id"], location_id=duplicate["location_id"])
                self.delete(duplicate["device_id"], by=by, replaced_by=keep["device_id"], reason="duplicate",
                            force=True)
                merged.append((duplicate["device_id"], keep["device_id"]))
        return merged

    # --- pairing (nodes in other rooms: phones, Raspberry Pis) ---------------------------------------------------

    def pairing_code(self, ttl_sec: float = 600) -> str:
        """A one-time 6-digit code shown on the dashboard; a node exchanges it for a token within ``ttl_sec``."""
        code = f"{secrets.randbelow(1_000_000):06d}"
        with self._lock:
            self.db.execute("DELETE FROM pairing_codes WHERE expires_at < ?", (self.clock(),))
            self.db.execute("INSERT OR REPLACE INTO pairing_codes VALUES (?, ?)", (code, self.clock() + ttl_sec))
        return code

    def pair(self, code: str, name: str, kind: str = "browser") -> Tuple[str, str]:
        """
        :return: (node_id, token) — the token is shown once; only its hash is stored
        :raise PermissionError: wrong or expired code
        """
        with self._lock:
            row = self.db.execute("SELECT expires_at FROM pairing_codes WHERE code = ?",
                                  (str(code).strip(),)).fetchone()
            self.db.execute("DELETE FROM pairing_codes WHERE code = ?", (str(code).strip(),))  # one-time
            if row is None or row[0] < self.clock():
                raise PermissionError("wrong or expired pairing code")
            token = secrets.token_urlsafe(32)
            node_id = f"{kind}-{slug(name)[:24]}-{secrets.token_hex(3)}"
            self.db.execute("INSERT INTO nodes VALUES (?, ?, ?, ?, ?, ?)",
                            (node_id, name.strip()[:64] or node_id, kind, _sha256(token), self.clock(), None))
        return node_id, token

    def node_for_token(self, token: Optional[str]) -> Optional[Dict[str, Any]]:
        if not token:
            return None
        with self._lock:
            row = self.db.execute("SELECT node_id, name, kind FROM nodes WHERE token_sha256 = ?",
                                  (_sha256(token),)).fetchone()
            if row:
                self.db.execute("UPDATE nodes SET last_seen = ? WHERE node_id = ?", (self.clock(), row[0]))
        return {"node_id": row[0], "name": row[1], "kind": row[2]} if row else None

    def list_nodes(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self.db.execute("SELECT node_id, name, kind, created_at, last_seen FROM nodes "
                                   "ORDER BY name").fetchall()
        return [dict(zip(("node_id", "name", "kind", "created_at", "last_seen"), r, strict=True)) for r in rows]

    def revoke_node(self, node_id: str) -> bool:
        """Forgets a node's token (lost phone): it has to pair again."""
        with self._lock:
            return self.db.execute("DELETE FROM nodes WHERE node_id = ?", (node_id,)).rowcount > 0

    def add_location(self, name: str) -> Dict[str, Any]:
        location_id = slug(name)
        with self._lock:
            self.db.execute("INSERT OR IGNORE INTO locations (location_id, name, created_at) VALUES (?, ?, ?)",
                            (location_id, name.strip()[:64], self.clock()))
        return {"location_id": location_id, "name": name.strip()[:64]}

    def _ensure_location(self, location_id: str) -> None:
        with self._lock:
            self.db.execute("INSERT OR IGNORE INTO locations (location_id, name, created_at) VALUES (?, ?, ?)",
                            (location_id, location_id.replace("_", " ").title(), self.clock()))

    def _emit(self, type: str, device: Dict[str, Any], **extra) -> None:
        if self.publish is None:
            return
        payload = {key: device[key] for key in ("device_id", "node_id", "kind", "transport", "name", "location_id",
                                                "enabled", "status", "archived")}
        self.publish(make_event("system", type, {**payload, **extra}, device_id=device["device_id"],
                                node_id=device["node_id"], location_id=device["location_id"]))


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()
