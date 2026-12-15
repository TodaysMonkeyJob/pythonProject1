"""
T1 (TOD-73) events of one scenario: what the drivers / workers of its sensors would publish, in time order.

* gas — one ``gas_reading`` per sensor every ``sample_s`` in the sensor's native unit (the same payload the gas worker
  and the TOD-48 drivers publish), multiplicative noise; a location with a gas sensor but no gas listed gets the
  default kit: CO₂ (asphyxiant), NH₃ (irritant), PM2.5 (particles) at clean background levels.
* camera — ``object_detected`` (appeared / disappeared) + ``person_identified`` 2 s later (known / unknown_N; ``face:
  none`` = never decided) per person, ``motion_level`` every 2 s (the adaptive detector's moving share).
* microphone — ``audio_level`` every 2 s (dB above the background), ``speech`` per fragment with ``loudness_db``.

Gas readings start ``preroll_s`` (60 s = the dynamics window Δt) before the scenario: the situation at t = 0 has
lasted a while, so a gas present from the start is not read as rising. ``preroll_s: 0`` = the hub (re)starts at t = 0.

Faults (T3) change what a sensor sends from ``start`` on: dropout (nothing), freeze (the value at ``start``), zero,
spikes (random short peaks), drift (+rate per minute), noise (large noise), delay (each event arrives ``delay_s``
late), stuck_max (the sensor's full scale), black (camera: no persons, no motion), silence (mic: 0 dB, no speech),
clipping (mic: loudness pinned at the top of the range, speech unreadable).
"""
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from core.events import Event, make_event
from tests.campaign.scenario import Scenario, value

DEFAULT_KIT = ({"gas": "carbon_dioxide", "unit": "ppm", "profile": {"kind": "const", "value": 450}, "noise": 0.02},
               {"gas": "ammonia", "unit": "ppm", "profile": {"kind": "const", "value": 0.5}, "noise": 0.05},
               {"gas": "pm2_5", "unit": "ug_m3", "profile": {"kind": "const", "value": 8}, "noise": 0.05})
FULL_SCALE = {"ppm": 1000.0, "ug_m3": 1000.0, "mg_m3": 100.0, "vol_pct": 5.0}   # typical sensor ranges (stuck_max)
LOUDNESS_MAX = 40.0
STEP = 2.0
GAS_KINDS = ("dropout", "freeze", "zero", "spikes", "drift", "noise", "delay", "stuck_max")
CAMERA_KINDS = ("dropout", "freeze", "black", "noise", "delay")
MIC_KINDS = ("dropout", "silence", "clipping", "noise", "delay")


def gas_sensors(scenario: Scenario) -> List[Dict[str, Any]]:
    if not scenario.location.get("gas", True):
        return []
    return [dict(s) for s in (scenario.gas or DEFAULT_KIT)]


def devices_of(scenario: Scenario, location: str) -> List[Dict[str, Any]]:
    out = [{"device_id": f"{location}-gas-{i}", "kind": "gas", "location_id": location, "status": "online"}
           for i, _ in enumerate(gas_sensors(scenario))]
    if scenario.location.get("camera", True):
        out.append({"device_id": f"{location}-cam", "kind": "camera", "location_id": location, "status": "online"})
    if scenario.location.get("mic", True):
        out.append({"device_id": f"{location}-mic", "kind": "mic", "location_id": location, "status": "online"})
    return out


def _fault(scenario: Scenario, sensor: str, index: int = 0) -> Optional[Dict[str, Any]]:
    for f in scenario.faults:
        if f.get("sensor") == sensor and int(f.get("index", 0)) == index:
            return f
    return None


def _faulty(fault: Optional[Dict[str, Any]], t: float) -> bool:
    return fault is not None and t >= float(fault.get("start", 0))


def events_of(scenario: Scenario, location: str, rng: np.random.Generator) -> List[Tuple[float, Event]]:
    """:return: [(arrival time in s from the scenario start, event)] sorted by arrival"""
    out: List[Tuple[float, Event]] = []

    def emit(t, source, type_, payload, device, delay=0.0):
        out.append((t + delay, make_event(source, type_, payload, location_id=location, device_id=device)))

    duration = scenario.duration_s
    for i, sensor in enumerate(gas_sensors(scenario)):
        device, fault = f"{location}-gas-{i}", _fault(scenario, "gas", i)
        if sensor.get("driver") == "graphene":
            out.extend(_graphene(scenario, sensor, location, device, fault, rng))
            continue
        sample = float(sensor.get("sample_s", STEP))
        noise = float(sensor.get("noise", 0.01))
        frozen = None
        for t in np.arange(-float(scenario.preroll_s), duration + 1e-9, sample):
            c = max(0.0, value(sensor.get("profile"), t) * (1 + rng.normal(0, noise)))
            delay = 0.0
            if _faulty(fault, t):
                kind = fault["kind"]
                if kind == "dropout":
                    continue
                if kind == "freeze":
                    frozen = c if frozen is None else frozen
                    c = frozen
                elif kind == "zero":
                    c = 0.0
                elif kind == "spikes":
                    if rng.random() < float(fault.get("rate", 0.1)):
                        c = FULL_SCALE.get(sensor["unit"], 1000.0) * float(fault.get("height", 0.5))
                elif kind == "drift":
                    c += float(fault.get("per_min", 0.1)) * _crit(sensor) * (t - float(fault["start"])) / 60
                elif kind == "noise":
                    c = max(0.0, c + rng.normal(0, float(fault.get("sigma", 0.3)) * _crit(sensor)))
                elif kind == "delay":
                    delay = float(fault.get("delay_s", 20))
                elif kind == "stuck_max":
                    c = FULL_SCALE.get(sensor["unit"], 1000.0)
            emit(float(t), "gas", "gas_reading", {"gas": sensor["gas"], "concentration": round(c, 6),
                                                   "unit": sensor["unit"]}, device, delay)
    if scenario.location.get("camera", True):
        _camera(scenario, location, rng, emit)
    if scenario.location.get("mic", True):
        _mic(scenario, location, rng, emit)
    devices = {"gas": f"{location}-gas-0", "camera": f"{location}-cam", "mic": f"{location}-mic"}
    for raw in scenario.raw_events:                      # edge cases: payloads exactly as given (also invalid ones)
        emit(float(raw["t"]), {"gas": "gas", "camera": "camera", "mic": "audio"}[raw["sensor"]], raw["type"],
             raw["payload"], devices[raw["sensor"]], float(raw.get("delay", 0.0)))
    out.sort(key=lambda item: item[0])
    return out


def _crit(sensor: Dict[str, Any]) -> float:
    from tests.campaign.oracle import gas_table

    substance = gas_table().get(sensor["gas"])
    return substance.c_crit if substance is not None and substance.unit == sensor["unit"] else \
        FULL_SCALE.get(sensor["unit"], 1000.0) / 3


def _graphene(scenario: Scenario, sensor: Dict[str, Any], location: str, device: str,
              fault: Optional[Dict[str, Any]], rng: np.random.Generator) -> List[Tuple[float, Event]]:
    """The graphene board through the real gas worker: ``rows`` = a profile over data-set row indices (the curve
    measured at that gas / concentration), ``curve_noise`` = relative noise added to every resistance value."""
    from tests.campaign.emulators import GrapheneEmulator, noisy_curve

    emulator = GrapheneEmulator(location, device)
    sample = float(sensor.get("sample_s", STEP))
    frozen = None
    for t in np.arange(-float(scenario.preroll_s), scenario.duration_s + 1e-9, sample):
        curve = noisy_curve(int(value(sensor["rows"], t)), rng, float(sensor.get("curve_noise", 0.01)))
        if _faulty(fault, t):
            kind = fault["kind"]
            if kind == "dropout":
                curve = None
            elif kind == "freeze":
                frozen = curve if frozen is None else frozen
                curve = list(frozen)
            elif kind == "stuck_max":
                curve = [1e9] * len(curve)                  # ADC pinned at the top of its range
            elif kind == "noise":
                curve = list(np.asarray(curve) * (1 + rng.normal(0, float(fault.get("sigma", 0.3)), len(curve))))
            elif kind == "drift":
                curve = list(np.asarray(curve) * (1 + float(fault.get("per_min", 0.1)) * (t - fault["start"]) / 60))
        emulator.poll(float(t), curve)
    delay = float(fault.get("delay_s", 20)) if fault and fault["kind"] == "delay" else 0.0
    return [(t + (delay if _faulty(fault, t) else 0.0), e) for t, e in emulator.events]


def _camera(scenario: Scenario, location: str, rng: np.random.Generator, emit) -> None:
    device, fault = f"{location}-cam", _fault(scenario, "camera")
    cam = scenario.camera or {}
    delay = float(fault.get("delay_s", 20)) if fault and fault["kind"] == "delay" else 0.0
    for k, person in enumerate(cam.get("persons") or []):
        start, end = float(person.get("from", 0)), float(person.get("to", scenario.duration_s + 1))
        track = k + 1
        known = bool(person.get("known", False))
        identity = (f"Person{k}", f"p{k}") if known else (f"unknown_{k + 1}", f"u{k}")
        for t, payload, type_ in ((start, {"class": "person", "track_id": track, "state": "appeared"},
                                   "object_detected"),
                                  (start + 2, {"track_id": track, "identity": identity[0], "person_id": identity[1]},
                                   "person_identified"),
                                  (end, {"class": "person", "track_id": track, "state": "disappeared"},
                                   "object_detected")):
            if t > scenario.duration_s or (type_ == "person_identified" and person.get("face") == "none"):
                continue
            if _faulty(fault, t) and fault["kind"] in ("dropout", "freeze", "black") and \
                    not (fault["kind"] == "black" and payload.get("state") == "disappeared"):
                continue
            emit(t, "camera", type_, payload, device, delay if _faulty(fault, t) else 0.0)
        if fault and fault["kind"] == "black" and start < float(fault["start"]) < end:
            emit(float(fault["start"]), "camera", "object_detected",            # the detector loses everyone
                 {"class": "person", "track_id": track, "state": "disappeared"}, device)
    frozen = None
    for t in np.arange(0.0, scenario.duration_s + 1e-9, STEP):
        m = value(cam.get("motion"), t)
        m = max(0.0, min(1.0, m + rng.normal(0, float(cam.get("noise", 0.01))))) if m > 0 else 0.0
        extra = 0.0
        if _faulty(fault, t):
            kind = fault["kind"]
            if kind == "dropout":
                continue
            if kind == "freeze":
                frozen = m if frozen is None else frozen
                m = frozen
            elif kind == "black":
                m = 0.0
            elif kind == "noise":
                m = max(0.0, min(1.0, m + abs(rng.normal(0, float(fault.get("sigma", 0.2))))))
            elif kind == "delay":
                extra = float(fault.get("delay_s", 20))
        emit(float(t), "camera", "motion_level", {"intensity": round(m, 4)}, device, extra)


def _mic(scenario: Scenario, location: str, rng: np.random.Generator, emit) -> None:
    device, fault = f"{location}-mic", _fault(scenario, "mic")
    audio = scenario.audio or {}
    for t in np.arange(0.0, scenario.duration_s + 1e-9, STEP):
        db = value(audio.get("loudness"), t)
        db = max(0.0, db + rng.normal(0, float(audio.get("noise", 0.5)))) if db > 0 else 0.0
        extra = 0.0
        if _faulty(fault, t):
            kind = fault["kind"]
            if kind == "dropout":
                continue
            if kind == "silence":
                db = 0.0
            elif kind == "clipping":
                db = LOUDNESS_MAX
            elif kind == "noise":
                db = max(0.0, db + abs(rng.normal(0, float(fault.get("sigma_db", 10)))))
            elif kind == "delay":
                extra = float(fault.get("delay_s", 20))
        emit(float(t), "audio", "audio_level", {"intensity_db": round(db, 2), "background_spread_db": 1.0}, device,
             extra)
    for fragment in audio.get("speech") or []:
        t = float(fragment["t"])
        text, loud = fragment["text"], fragment.get("loudness_db")
        extra = 0.0
        if _faulty(fault, t):
            kind = fault["kind"]
            if kind in ("dropout", "silence"):
                continue
            if kind == "clipping":
                text = fragment.get("clipped_text", "")       # speech recognition gets nothing readable
            if kind == "delay":
                extra = float(fault.get("delay_s", 20))
        payload = {"text": text, **({"loudness_db": float(loud)} if loud is not None else {})}
        emit(t, "audio", "speech", payload, device, extra)
