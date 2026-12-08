"""TOD-68: device trust and calibration status do not depend on the mode (autonomous ↔ multiagent, restarts)."""
import copy
import os
import time

import pytest
from fastapi.testclient import TestClient

from core.device_trust import (LOW_CALIBRATION, UNMEASURED, DeviceTrustBoard, calibration_state, device_trust,
                               measured_accuracy)
from core.devices import DeviceRegistry
from core.events import make_event
from core.mode import apply_mode
from core.sensor_calibration import CalibrationStore, device_uid, policy_of

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUTH = ("admin", "s3cret")
DAY = 86400


def base_config(tmp_path, mode="autonomous"):
    import yaml

    with open(os.path.join(REPO, "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["mode"] = mode
    cfg["sensor_calibration"] = {**cfg["sensor_calibration"], "dir": str(tmp_path / "calibration")}
    cfg["hfs"] = {**cfg["hfs"], "uncertainty": os.path.join(REPO, "config", "uncertainty.yaml")}
    cfg["hfs"]["camera"] = {**cfg["hfs"]["camera"],
                            "identification_report": os.path.join(REPO, "reports", "identity_eval_lfw.json")}
    return cfg


def store_calibration(cfg, kind, device_id, days_old=0.0):
    store = CalibrationStore.from_config(cfg)
    record = store.save(device_uid(kind, device_id), kind, device_id, {"background_db": -60.0}, "measured")
    if days_old:
        record["date"] = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(time.time() - days_old * DAY))
        store._write(record["uid"], record)
    return store


# --- calibration status: the store only ------------------------------------------------------------------------------

def test_calibration_status_comes_from_the_stored_record():
    policy = {"max_age_days": 30}
    now = time.time()
    fresh = {"date": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(now - 2 * DAY)), "values": {"x": 1}}
    old = {**fresh, "date": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(now - 40 * DAY))}
    assert calibration_state(fresh, policy, now=now)["status"] == "calibrated"
    assert calibration_state(old, policy, now=now)["status"] == "expired"
    assert calibration_state({**fresh, "values": {}}, policy, now=now)["status"] == "invalid"
    assert calibration_state(None, policy, now=now)["status"] == "missing"
    assert calibration_state(None, {"factory": True}, now=now)["status"] == "factory"
    checking = calibration_state(fresh, policy, {"status": "checking", "uncertainty_factor": 2.0}, now=now)
    assert checking["status"] == "calibrated" and checking["live_text"] == "перевірка" and checking["factor"] == 0.5
    assert calibration_state(None, policy, {"status": "ready"}, now=now)["factor"] == LOW_CALIBRATION


def test_trust_is_accuracy_times_calibration_times_health():
    calibrated = calibration_state({"date": "2099-01-01T00:00:00+00:00", "values": {"x": 1}}, {"max_age_days": 30})
    trust = device_trust("camera", {"value": 0.99, "source": "LFW"}, calibrated)
    assert trust["value"] == pytest.approx(0.99) and trust["accuracy"]["measured"]
    unmeasured = device_trust("mic", {}, calibrated)
    assert unmeasured["value"] == UNMEASURED and not unmeasured["accuracy"]["measured"]
    dead = device_trust("mic", {"value": 0.6}, calibrated, {"failing": {"no_signal": {}}})
    assert dead["value"] == 0.0 and dead["health"]["failing"] == ["no_signal"]


def test_accuracy_is_measured_not_typed():
    accuracy = measured_accuracy({
        "hfs": {"uncertainty": os.path.join(REPO, "config", "uncertainty.yaml"),
                "camera": {"identification_report": os.path.join(REPO, "reports", "identity_eval_lfw.json")}}})
    assert 0.9 < accuracy["camera"]["value"] <= 1 and "LFW" in accuracy["camera"]["source"]
    assert 0 < accuracy["mic"]["value"] < 1 and accuracy["gas"]["value"] > 0.8


# --- the acceptance criteria -----------------------------------------------------------------------------------------

def test_autonomous_mode_with_a_stored_calibration_is_calibrated_and_trusted(tmp_path):
    cfg = apply_mode(base_config(tmp_path, "autonomous"))
    store_calibration(cfg, "mic", "mic-1")
    board = DeviceTrustBoard(cfg)
    result = board.device({"device_id": "mic-1", "kind": "mic"}, live=None, health=None)
    assert result["calibration"]["status"] == "calibrated" and result["trust"]["value"] > 0


def test_a_mode_switch_and_a_restart_keep_calibration_and_trust(tmp_path):
    autonomous = apply_mode(base_config(tmp_path, "autonomous"))
    store_calibration(autonomous, "camera", "camera-1")
    before = DeviceTrustBoard(autonomous).device({"device_id": "camera-1", "kind": "camera"}, None, None)
    multiagent = copy.deepcopy(base_config(tmp_path, "multiagent"))
    after = DeviceTrustBoard(multiagent).device({"device_id": "camera-1", "kind": "camera"}, None, None)   # new board
    assert before["calibration"]["status"] == after["calibration"]["status"] == "calibrated"
    assert before["trust"]["value"] == after["trust"]["value"] > 0.9


def test_no_calibration_is_not_calibrated_and_trusted_less(tmp_path):
    cfg = apply_mode(base_config(tmp_path, "autonomous"))
    store_calibration(cfg, "camera", "camera-1")
    board = DeviceTrustBoard(cfg)
    calibrated = board.device({"device_id": "camera-1", "kind": "camera"}, None, None)
    missing = board.device({"device_id": "camera-2", "kind": "camera"}, None, None)
    store_calibration(cfg, "camera", "camera-3", days_old=45)
    expired = board.device({"device_id": "camera-3", "kind": "camera"}, None, None)
    assert missing["calibration"]["status"] == "missing" and missing["calibration"]["text"] == "не відкалібровано"
    assert expired["calibration"]["status"] == "expired"
    assert 0 < missing["trust"]["value"] < calibrated["trust"]["value"]
    assert expired["trust"]["value"] < calibrated["trust"]["value"]


def test_trust_can_be_switched_off_without_the_mode(tmp_path):
    cfg = base_config(tmp_path, "multiagent")
    cfg["trust"] = {**cfg.get("trust", {}), "enabled": False}
    store_calibration(cfg, "mic", "mic-1")
    result = DeviceTrustBoard(cfg).device({"device_id": "mic-1", "kind": "mic"}, None, None)
    assert result["trust"] is None and result["calibration"]["status"] == "calibrated"


def test_policy_of_gas_driver_records(tmp_path):
    cfg = base_config(tmp_path)
    assert policy_of(cfg, "electrochemical").get("factory") is True


# --- dashboard ----------------------------------------------------------------------------------------------------

def test_dashboard_shows_calibration_and_trust_per_device_in_autonomous_mode(tmp_path):
    from dashboard.server import DashboardState, create_app

    cfg = apply_mode(base_config(tmp_path, "autonomous"))
    cfg.update({"dashboard": {"user": AUTH[0], "password": AUTH[1]}, "logging": {"dir": str(tmp_path / "logs")},
                "aggregator": {"export_dir": str(tmp_path / "exports"),
                               "outbox_path": str(tmp_path / "exports" / "outbox.db")},
                "identity": {"registry_path": str(tmp_path / "identity.db"), "faces_dir": str(tmp_path / "persons")},
                "network": {"devices_path": str(tmp_path / "devices.db"), "node_port": 0},
                "locations": {"notify": {"path": str(tmp_path / "notifications.db")}},
                "trust": {"registry_db": str(tmp_path / "trust.db")}})
    registry = DeviceRegistry(str(tmp_path / "devices.db"), "mac")
    mic, _ = registry.seen("mic", "local", "MacBook Pro Microphone", "mic:MacBook", location_id="test2")
    cam, _ = registry.seen("camera", "continuity", "Minnor Camera", "avfoundation:NEW")
    store_calibration(cfg, "mic", mic["device_id"])
    state = DashboardState(cfg)
    state.devices = registry
    http = TestClient(create_app(state, cfg))
    devices = {d["device_id"]: d for d in http.get("/api/devices", auth=AUTH).json()["devices"]}
    assert devices[mic["device_id"]]["calibration"]["status"] == "calibrated"
    assert devices[mic["device_id"]]["trust"]["value"] > 0 and devices[mic["device_id"]]["trust"]["text"]
    assert devices[cam["device_id"]]["calibration"]["status"] == "missing"
    # after a restart nobody has reported yet: the stored state is listed, not "not calibrated"
    rows = {r["device_id"]: r for r in http.get("/api/calibration", auth=AUTH).json()["devices"]}
    assert rows[mic["device_id"]]["status"] == "calibrated" and rows[mic["device_id"]]["stored_only"]
    # a live status and a failing health check refine it
    state.on_event(make_event("audio", "calibration_status", {"device_id": mic["device_id"], "status": "checking",
                                                              "uncertainty_factor": 2.0},
                              device_id=mic["device_id"], location_id="test2").to_json())
    state.on_event(make_event("audio", "device_health", {"kind": "mic", "failing": {"no_signal": {}}},
                              device_id=mic["device_id"], location_id="test2").to_json())
    live = {d["device_id"]: d for d in http.get("/api/devices", auth=AUTH).json()["devices"]}[mic["device_id"]]
    assert live["calibration"]["status"] == "calibrated" and live["calibration"]["live"] == "checking"
    assert live["trust"]["value"] == 0.0
    registry.close()
