"""TOD-67: delete, archive, replace and edit devices; the same physical device is never registered twice."""
import queue
import sqlite3

import pytest
from fastapi.testclient import TestClient

from core.devices import DeviceRegistry, identity_key
from core.events import Event, make_event

AUTH = ("admin", "s3cret")


class Clock:
    def __init__(self, now: float = 1_000_000.0):
        self.now = now

    def __call__(self):
        return self.now


@pytest.fixture
def bus():
    return []


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def registry(tmp_path, bus, clock):
    reg = DeviceRegistry(str(tmp_path / "devices.db"), "mac", publish=bus.append, clock=clock)
    yield reg
    reg.close()


def phone_swap(registry, clock):
    """The user's case: «Minnor Camera» of the old iPhone in test2, silent since; a new iPhone's camera appears."""
    old, _ = registry.seen("camera", "continuity", "Minnor Camera", "avfoundation:OLD", {"model": "iPhone18,1"},
                           location_id="test2")
    registry.offline(old["device_id"])
    clock.now += 30 * 86400
    new, _ = registry.seen("camera", "continuity", "Minnor Camera", "avfoundation:NEW", {"model": "iPhone19,2"})
    return registry.get(old["device_id"]), new


# --- registry -------------------------------------------------------------------------------------------------------

def test_the_replaced_camera_is_offered_and_replaced(registry, clock, bus):
    old, new = phone_swap(registry, clock)
    assert new["location_id"] == "unassigned" and new["device_id"] != old["device_id"]
    assert [c["device_id"] for c in registry.replacement_candidates(new["device_id"])] == [old["device_id"]]
    assert registry.replacement_candidates(old["device_id"]) == []              # the old one replaces nothing
    replaced, before = registry.replace(new["device_id"], old["device_id"])
    assert replaced["location_id"] == "test2" and replaced["enabled"]
    assert replaced["info"]["replaces"] == old["device_id"]
    archived = registry.get(old["device_id"])
    assert archived["archived"] and not archived["enabled"] and archived["info"]["replaced_by"] == new["device_id"]
    assert [d["device_id"] for d in registry.list_devices(kind="camera")] == [new["device_id"]]   # subsystems
    assert len(registry.list_devices(kind="camera", include_archived=True)) == 2                  # Devices page
    assert registry.replacement_candidates(new["device_id"]) == []


def test_replace_can_delete_the_old_one(registry, clock, bus):
    old, new = phone_swap(registry, clock)
    registry.replace(new["device_id"], old["device_id"], by="admin", old_action="delete")
    assert registry.get(old["device_id"]) is None
    (removed,) = registry.removed()
    assert removed["name"] == "Minnor Camera" and removed["reason"] == "replaced"
    assert removed["replaced_by"] == new["device_id"] and removed["removed_by"] == "admin"
    events = [e.type for e in bus]
    assert "device_removed" in events


def test_delete_keeps_the_name_for_the_history_and_refuses_a_connected_device(registry, bus):
    mic, _ = registry.seen("mic", "local", "USB Mic", "mic:USB Mic")
    with pytest.raises(ValueError):
        registry.delete(mic["device_id"])                                       # still connected
    registry.offline(mic["device_id"])
    registry.delete(mic["device_id"], by="admin")
    assert registry.get(mic["device_id"]) is None and registry.list_devices(include_archived=True) == []
    assert registry.removed()[0]["name"] == "USB Mic"
    removed = [e for e in bus if e.type == "device_removed"]
    assert removed and removed[-1].payload["device_id"] == mic["device_id"]
    disabled = [e for e in bus if e.type == "device_updated"]
    assert disabled and disabled[-1].payload["enabled"] is False            # pipelines stop before it goes
    with pytest.raises(KeyError):
        registry.delete(mic["device_id"])


def test_archive_hides_and_switches_off_until_brought_back(registry, bus):
    cam, _ = registry.seen("camera", "local", "Old cam", "avfoundation:X", location_id="hall")
    registry.archive(cam["device_id"])
    assert registry.list_devices() == [] and registry.active_ids() == set()
    assert bus[-1].type == "device_updated" and bus[-1].payload["archived"] and not bus[-1].payload["enabled"]
    again, _ = registry.seen("camera", "local", "Old cam", "avfoundation:X")    # plugged in again: stays archived
    assert again["archived"] and not again["enabled"]
    back = registry.archive(cam["device_id"], archived=False)
    assert not back["archived"] and back["enabled"] and back["location_id"] == "hall"


def test_edit_rename_and_unassign(registry):
    cam, _ = registry.seen("camera", "local", "Cam", "avfoundation:Y", location_id="hall")
    assert registry.update(cam["device_id"], name="Вхід").get("name") == "Вхід"
    assert registry.update(cam["device_id"], location_id="unassigned")["location_id"] == "unassigned"


# --- the same physical device is registered once ----------------------------------------------------------------

def test_identity_key():
    assert identity_key("camera", {"source": "rtsp://admin:old@192.168.0.50:554/stream1/"}) == \
        identity_key("camera", {"source": "rtsp://admin:NEW@192.168.0.50/stream1"})
    assert identity_key("camera", {"serial": "AB-12"}) == "camera|serial|ab:12"
    assert identity_key("mic", {"mac": "AA-BB-CC-00-11-22"}) == "mic|mac|aa:bb:cc:00:11:22"
    assert identity_key("camera", {"model": "iPhone19,2"}) is None


def test_a_reconnected_device_is_the_existing_record(registry):
    first, _ = registry.seen("camera", "rtsp", "Gate", "rtsp:hash-of-old-url",
                             {"source": "rtsp://admin:old@10.0.0.7:554/live"}, location_id="gate")
    again, _ = registry.seen("camera", "rtsp", "Gate", "rtsp:hash-of-new-url",
                             {"source": "rtsp://admin:changed@10.0.0.7/live"})        # the password changed
    assert again["device_id"] == first["device_id"] and again["location_id"] == "gate"
    assert len(registry.list_devices(include_archived=True)) == 1
    third, _ = registry.seen("camera", "rtsp", "Gate", "rtsp:hash-of-new-url", {"source": "rtsp://10.0.0.7/live"})
    assert third["device_id"] == first["device_id"]                            # found by the stored key now
    serial_a, _ = registry.seen("gas", "local", "EC", "i2c:0x74", {"serial": "SN-1"})
    serial_b, _ = registry.seen("gas", "local", "EC", "i2c:0x75", {"serial": "SN-1"})   # moved to another address
    assert serial_a["device_id"] == serial_b["device_id"]


def test_duplicates_registered_before_are_merged(tmp_path, clock):
    path = str(tmp_path / "devices.db")
    reg = DeviceRegistry(path, "mac", clock=clock)
    reg.seen("camera", "rtsp", "Gate", "rtsp:a", {"source": "rtsp://u:p@10.0.0.7/live"}, location_id="gate")
    with reg._lock:                                    # a second record, as the old registry made it
        reg.db.execute("INSERT INTO devices SELECT 'camera-dup', node_id, kind, transport, name, 'rtsp:b', "
                       "'unassigned', enabled, 'online', fps, last_seen + 5, created_at, info_json, 0 FROM devices")
    merged = reg.merge_duplicates()
    assert len(merged) == 1 and len(reg.list_devices(include_archived=True)) == 1
    (kept,) = reg.list_devices()
    assert kept["location_id"] == "gate" and reg.removed()[0]["reason"] == "duplicate"
    reg.close()


def test_an_old_registry_file_gains_the_archive_column(tmp_path):
    path = str(tmp_path / "old.db")
    db = sqlite3.connect(path)
    db.executescript("""CREATE TABLE devices (device_id TEXT PRIMARY KEY, node_id TEXT NOT NULL, kind TEXT NOT NULL,
        transport TEXT NOT NULL, name TEXT NOT NULL, hw_key TEXT NOT NULL, location_id TEXT NOT NULL DEFAULT
        'unassigned', enabled INTEGER NOT NULL DEFAULT 1, status TEXT NOT NULL DEFAULT 'offline', fps REAL,
        last_seen REAL, created_at REAL NOT NULL, info_json TEXT);
        INSERT INTO devices VALUES ('camera-1', 'mac', 'camera', 'local', 'Cam', 'k', 'hall', 1, 'offline', NULL,
        1, 1, '{}');""")
    db.close()
    reg = DeviceRegistry(path, "mac")
    assert reg.get("camera-1")["archived"] is False and reg.removed() == []
    reg.close()


# --- subsystems ---------------------------------------------------------------------------------------------------

def test_the_new_camera_wakes_the_microphone_of_the_old_ones_location(registry, clock):
    from modules.audio.mic_controller import MicController

    old, new = phone_swap(registry, clock)
    mic, _ = registry.seen("mic", "local", "MacBook Pro Microphone", "mic:MacBook", location_id="test2")
    replaced, _ = registry.replace(new["device_id"], old["device_id"])
    config = {"audio": {"mic": {"transcript_log": False}},
              "_device": {"device_id": mic["device_id"], "location_id": mic["location_id"]}}
    controller = MicController(queue.Queue(), queue.Queue(), config, frame_source=object(), vad=lambda f: False,
                               transcriber=lambda a, sr: {"text": ""})
    controller.handle_control(make_event("camera", "scene_active", {"active": True}, device_id=replaced["device_id"],
                                         location_id=replaced["location_id"]).to_json())
    assert controller.scene_active and controller.state.state == "active"


def test_device_manager_stops_the_pipeline_of_a_deleted_device(tmp_path):
    from core.device_manager import DeviceManager

    class Orchestrator:
        def __init__(self):
            self.removed = []

        def add_module(self, spec, buffer=None):
            pass

        def remove_module(self, name):
            self.removed.append(name)

        def emit(self, event):
            pass

    orchestrator = Orchestrator()
    manager = DeviceManager(orchestrator, {"network": {"devices_path": str(tmp_path / "d.db")}}, scan=lambda cfg: [])
    manager.pipelines["mic-gone"] = "audio@mic-gone"
    manager.devices["mic:Gone"] = "mic-gone"
    manager.on_event(make_event("system", "device_removed", {"device_id": "mic-gone", "kind": "mic"}))
    assert orchestrator.removed == ["audio@mic-gone"] and "mic:Gone" not in manager.devices


def test_hfs_forgets_a_deleted_device():
    from modules.hfs.worker import HierarchicalFuzzySystem

    hfs = HierarchicalFuzzySystem({})
    forgotten = []
    for subsystem in hfs.subsystems.values():
        subsystem.forget_device = forgotten.append
    hfs.excluded["gas-x"] = {"device_id": "gas-x", "reasons": ["offline"]}
    hfs.observe(make_event("system", "device_removed", {"device_id": "gas-x", "kind": "gas"}, device_id="gas-x"))
    assert forgotten.count("gas-x") == len(hfs.subsystems) and "gas-x" not in hfs.excluded


# --- dashboard ----------------------------------------------------------------------------------------------------

def dashboard(tmp_path, registry):
    from dashboard.server import DashboardState, create_app

    cfg = {"dashboard": {"user": AUTH[0], "password": AUTH[1], "viewers": "guest:look"},
           "logging": {"dir": str(tmp_path / "logs")},
           "aggregator": {"export_dir": str(tmp_path / "exports"),
                          "outbox_path": str(tmp_path / "exports" / "outbox.db")},
           "identity": {"registry_path": str(tmp_path / "identity.db"), "faces_dir": str(tmp_path / "persons")},
           "network": {"devices_path": str(tmp_path / "devices.db"), "node_port": 0},
           "locations": {"notify": {"path": str(tmp_path / "notifications.db")}},
           "sensor_calibration": {"dir": str(tmp_path / "calibration")},
           "trust": {"registry_db": str(tmp_path / "trust.db")}}
    state = DashboardState(cfg)
    state.devices = registry
    return TestClient(create_app(state, cfg)), state


def test_dashboard_cleans_up_the_duplicate_camera(tmp_path, registry, clock):
    from core.sensor_calibration import CalibrationStore, device_uid

    old, new = phone_swap(registry, clock)
    store = CalibrationStore(str(tmp_path / "calibration"))
    store.save(device_uid("camera", old["device_id"]), "camera", old["device_id"], {"noise_level": 2.5}, "measured")
    http, state = dashboard(tmp_path, registry)
    listed = {d["device_id"]: d for d in http.get("/api/devices", auth=AUTH).json()["devices"]}
    assert [c["device_id"] for c in listed[new["device_id"]]["replace_candidates"]] == [old["device_id"]]
    body = {"old_id": old["device_id"], "calibration": True, "old": "delete"}
    assert http.post(f"/api/devices/{new['device_id']}/replace", json=body, auth=("guest", "look")).status_code == 403
    r = http.post(f"/api/devices/{new['device_id']}/replace", json=body, auth=AUTH).json()
    assert r["device"]["location_id"] == "test2" and r["calibration"] == device_uid("camera", new["device_id"])
    copied = store.load(device_uid("camera", new["device_id"]))
    assert copied["values"] == {"noise_level": 2.5} and copied["method"].startswith("transferred from")
    after = http.get("/api/devices", auth=AUTH).json()
    assert [d["device_id"] for d in after["devices"]] == [new["device_id"]]
    assert after["removed"][0]["name"] == "Minnor Camera" and after["removed"][0]["reason"] == "replaced"


def test_dashboard_delete_archive_and_edit(tmp_path, registry):
    http, state = dashboard(tmp_path, registry)
    cam, _ = registry.seen("camera", "local", "Cam", "avfoundation:Z", location_id="hall")
    url = f"/api/devices/{cam['device_id']}"
    assert http.delete(url, auth=AUTH).status_code == 409                       # connected: archive it instead
    assert http.post(f"{url}/archive", json={"archived": True}, auth=AUTH).json()["archived"] is True
    assert http.post(f"{url}/archive", json={"archived": False}, auth=AUTH).json()["archived"] is False
    assert http.patch(url, json={"name": "Хол", "location_id": "unassigned"}, auth=AUTH).json()["location_id"] \
        == "unassigned"
    registry.offline(cam["device_id"])
    assert http.delete(url, auth=("guest", "look")).status_code == 403
    assert http.delete(url, auth=AUTH).status_code == 200
    assert http.delete(url, auth=AUTH).status_code == 404


def test_deleted_and_archived_devices_leave_trust_and_calibration_lists(tmp_path, registry, monkeypatch):
    import modules.trust.registry as trust

    gone, _ = registry.seen("mic", "local", "Gone", "mic:Gone")
    kept, _ = registry.seen("mic", "local", "Kept", "mic:Kept")
    registry.archive(gone["device_id"])
    monkeypatch.setattr(trust, "read_channels", lambda path: [
        {"channel_id": "a", "device_id": gone["device_id"]}, {"channel_id": "b", "device_id": kept["device_id"]},
        {"channel_id": "c", "device_id": "llm"}])
    (tmp_path / "trust.db").write_bytes(b"")                                    # exists (read_channels is faked)
    http, state = dashboard(tmp_path, registry)
    channels = http.get("/api/trust", auth=AUTH).json()["channels"]
    assert [c["channel_id"] for c in channels] == ["b", "c"]
    state.calibration = {gone["device_id"]: {"status": "ready"}, kept["device_id"]: {"status": "ready"}}
    rows = http.get("/api/calibration", auth=AUTH).json()["devices"]
    assert [r["name"] for r in rows] == ["Kept"]


def test_device_removed_is_a_known_event_type():
    event = make_event("system", "device_removed", {"device_id": "x"})
    assert Event.from_json(event.to_json()).type == "device_removed"
