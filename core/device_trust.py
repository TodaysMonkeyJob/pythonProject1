"""
B3 (TOD-68): device trust and calibration status that do not depend on the mode.

The calibration status of a device comes from the persistent calibration store (C1 / TOD-54) alone — a stored
record with a date and values younger than the kind's ``max_age_days`` is **calibrated**, an older one **expired**, a
record without values **invalid**, none **missing** (factory-calibrated kinds: **factory**). The live
``calibration_status`` of the worker (checking, calibrating, needs check …) is shown next to it, never instead of it,
so a restart or a mode switch cannot make a calibrated device look uncalibrated.

Device trust is part of the autonomous system too (Article 1): it needs no agents. It is built from what is measured
about the sensor — the same evidence as the HFS interval type-2 corridor (TOD-45) — and from its calibration:

    τ = accuracy × calibration × health

* accuracy — the measured accuracy of the kind (Wilson lower bound where counts exist): camera = face identification
  on LFW at the configured threshold and 1 − δ of motion; microphone = danger words said vs heard
  (``config/uncertainty.yaml`` audio.keyword_danger); gas = the classifier's test accuracy
  (``reports/gas_metrics.json``).
  Not measured → 0.5, the uninformed prior of the Beta trust (TOD-33: no hand-picked degree);
* calibration — calibrated / factory 1; a stored calibration under check (warming up, checking, needs check) 1 / the
  uncertainty factor of the worker (C1: δ × factor); expired, invalid, missing or calibrating 0.5;
* health — 0 while a ``device_health`` check that excludes the device fails (HFS ``hfs.health.exclude``), 0.75 for
  other failing checks, else 1.

Agent reputation (the Beta trust registry of the multiagent mode, F23) is a different thing and stays there.
``trust.enabled: false`` turns device trust off — independently of the mode.
"""
import json
import os
import time
from typing import Any, Dict, Optional

import yaml

from core.calibration import wilson_lower
from core.sensor_calibration import (CALIBRATING, CHECKING, FACTORY, NEEDS_CHECK, READY, WARMING_UP, age_days,
                                     policy_of)

UNMEASURED = 0.5
LOW_CALIBRATION = 0.5
SOFT_HEALTH = 0.75
EXCLUDING = ("no_frames", "frozen_frame", "lens_covered", "stuck_silence", "wrong_sample_rate", "sensor_error",
             "flat_readings", "out_of_range", "no_signal", "open_failed")
STATUS_UK = {"calibrated": "відкалібровано", "factory": "заводська калібровка", "expired": "калібровка застаріла",
             "invalid": "калібровка пошкоджена", "missing": "не відкалібровано"}
LIVE_UK = {READY: "перевірено", FACTORY: "заводська", WARMING_UP: "прогрів", CHECKING: "перевірка",
           NEEDS_CHECK: "потрібна перевірка", CALIBRATING: "калібрування", "uncalibrated": "без калібровки"}


def _read(path: str) -> Dict[str, Any]:
    if not path or not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return (yaml.safe_load(f) if path.endswith((".yaml", ".yml")) else json.load(f)) or {}


def measured_accuracy(config: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """:return: {kind: {value (None = not measured), source}} from the committed measurements"""
    hfs = config.get("hfs") or {}
    uncertainty = _read(hfs.get("uncertainty", "config/uncertainty.yaml"))
    out: Dict[str, Dict[str, Any]] = {}

    parts, sources = [], []
    lfw = _read((hfs.get("camera") or {}).get("identification_report", "reports/identity_eval_lfw.json"))
    threshold = lfw.get("config_threshold")
    row = next((r for r in lfw.get("by_threshold") or [] if r.get("threshold") == threshold), None)
    if row is not None:
        known, strangers = int(lfw.get("known_test_images") or 0), int(lfw.get("stranger_images") or 0)
        correct = known * float(row["known_accuracy"]) + strangers * (1 - float(row["false_accept_rate"]))
        parts.append(wilson_lower(round(correct), known + strangers))
        sources.append(f"обличчя LFW: {known + strangers} знімків, поріг {threshold}")
    motion = (uncertainty.get("camera") or {}).get("motion_intensity") or {}
    if motion.get("status") == "measured" and motion.get("delta") is not None:
        parts.append(1 - float(motion["delta"]))
        sources.append(f"рух: δ {motion['delta']}")
    out["camera"] = {"value": round(min(parts), 4) if parts else None, "source": "; ".join(sources)}

    words = (uncertainty.get("audio") or {}).get("keyword_danger") or {}
    out["mic"] = {"value": words.get("accuracy_lower") if words.get("status") == "measured" else None,
                  "source": f"небезпечні слова: {words.get('n')} сказано / почуто (нижня межа Вілсона)"
                  if words.get("status") == "measured" else ""}

    gas = _read("reports/gas_metrics.json")
    accuracy, n = (gas.get("classifier") or {}).get("test_accuracy"), (gas.get("data") or {}).get("test_rows")
    out["gas"] = {"value": round(wilson_lower(round(float(accuracy) * int(n)), int(n)), 4) if accuracy is not None
                  and n else None, "source": f"класифікатор газу: тест {n} рядків" if accuracy is not None else ""}
    return out


def calibration_state(record: Optional[Dict[str, Any]], policy: Dict[str, Any],
                      live: Optional[Dict[str, Any]] = None, now: Optional[float] = None) -> Dict[str, Any]:
    """
    :param record: the stored calibration of the device (``CalibrationStore.load``) or None
    :param live: the latest ``calibration_status`` payload of its worker (or None: not running / not reported)
    :return: {status, text, date, age_days, max_age_days, live, live_text, factor}
    """
    now = time.time() if now is None else now
    max_age = policy.get("max_age_days")
    if policy.get("factory") and record is None:
        status = "factory"
    elif record is None:
        status = "missing"
    elif not record.get("values") or not record.get("date"):
        status = "invalid"
    else:
        age = age_days(record, now)
        status = "expired" if age is not None and max_age is not None and age > float(max_age) else "calibrated"
    live_state = (live or {}).get("status")
    if status in ("calibrated", "factory"):
        factor = 1.0
        if live_state in (WARMING_UP, CHECKING, NEEDS_CHECK):
            factor = 1.0 / max(1.0, float((live or {}).get("uncertainty_factor") or 1.0))
        if live_state == CALIBRATING:
            factor = LOW_CALIBRATION
    else:
        factor = LOW_CALIBRATION
    age = age_days(record, now) if record else None
    return {"status": status, "text": STATUS_UK[status], "date": (record or {}).get("date"),
            "age_days": None if age is None else round(age, 1), "max_age_days": max_age,
            "live": live_state, "live_text": LIVE_UK.get(live_state) if live_state else None,
            "factor": round(factor, 4)}


def health_factor(health: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    failing = (health or {}).get("failing") or {}
    excluding = [c for c in failing if c in EXCLUDING]
    value = 0.0 if excluding else SOFT_HEALTH if failing else 1.0
    return {"value": value, "failing": sorted(failing)}


def device_trust(kind: str, accuracy: Dict[str, Any], calibration: Dict[str, Any],
                 health: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """:return: {value, accuracy, calibration, health, text} — τ = accuracy × calibration × health"""
    measured = accuracy.get("value")
    a = float(measured) if measured is not None else UNMEASURED
    h = health_factor(health)
    value = round(a * calibration["factor"] * h["value"], 4)
    parts = [f"точність {a:.2f}" + ("" if measured is not None else " (не виміряно)"),
             f"калібрування {calibration['factor']:.2f} ({calibration['text']})",
             f"стан {h['value']:.2f}" + (f" ({', '.join(h['failing'])})" if h["failing"] else "")]
    return {"value": value, "accuracy": {"value": a, "measured": measured is not None,
                                         "source": accuracy.get("source") or "не виміряно"},
            "calibration": calibration["factor"], "health": h, "text": " × ".join(parts).replace(".", ",")}


class DeviceTrustBoard:
    """Device trust for the dashboard: stored calibrations + the live calibration / health events of the workers."""

    def __init__(self, config: Dict[str, Any], store=None):
        from core.sensor_calibration import CalibrationStore

        self.config = config
        self.enabled = bool((config.get("trust") or {}).get("enabled", True))
        self.store = store if store is not None else CalibrationStore.from_config(config)
        self.accuracy = measured_accuracy(config)

    def records_by_device(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for summary in self.store.records():
            device_id = summary.get("device_id")
            if device_id and summary.get("uid"):
                record = self.store.load(summary["uid"])
                if record is not None and (device_id not in out or str(record.get("date") or "")
                                           > str(out[device_id].get("date") or "")):
                    out[device_id] = record
        return out

    def device(self, device: Dict[str, Any], live: Optional[Dict[str, Any]], health: Optional[Dict[str, Any]],
               records: Optional[Dict[str, Dict[str, Any]]] = None, now: Optional[float] = None) -> Dict[str, Any]:
        """:return: {calibration: {...}, trust: {...} or None when trust.enabled is false}"""
        records = self.records_by_device() if records is None else records
        record = records.get(device["device_id"])
        policy_kind = (record or {}).get("kind") or (live or {}).get("kind") or device["kind"]
        calibration = calibration_state(record, policy_of(self.config, policy_kind), live, now)
        trust = device_trust(device["kind"], self.accuracy.get(device["kind"]) or {}, calibration, health) \
            if self.enabled else None
        return {"calibration": calibration, "trust": trust}
