"""
T3 (TOD-75) the device self-diagnostics a fault meets, run on the raw signal the faulty sensor would give:

* camera — ``modules/trust/health.CameraHealth`` on frames at 5 fps (a textured scene; black / covered = a dark
  uniform frame; frozen = the same frame; dropout = no frame → ``no_frame``; noise = a noisier scene);
* microphone — ``MicHealth`` on 30 ms int16 PCM frames (room noise; silence = zeros; clipping = a saturated signal;
  noise = loud noise) + the microphone controller's ``no_signal`` after ``audio.mic.no_signal_sec`` without frames;
* gas, driver mode — ``ReadingHealth`` on the readings in C / C_cr (dropout = read errors);
* graphene board — the gas worker's ``GasHealth`` already runs inside ``GrapheneEmulator`` (its events come with the
  scenario's own stream).

Every change of the failing set becomes a ``device_health`` event at that moment (``HealthPublisher``), which the HFS
handles as in operation: an excluding check (``hfs.health.exclude``) removes the device's data.
"""
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from core.events import Event, make_event
from modules.trust.health import CameraHealth, MicHealth, ReadingHealth
from tests.campaign.common import REPO
from tests.campaign.scenario import Scenario, value
from tests.campaign.streams import STEP, gas_sensors

FPS = 5
FRAME = (120, 160)
PCM = 480                    # 30 ms at 16 kHz


def _cfg() -> Dict[str, Any]:
    from core.fuzzy import load_yaml

    reg = load_yaml(os.path.join(REPO, "config", "trust_registry.yaml"))
    with open(os.path.join(REPO, "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return {"camera": reg.get("camera") or {}, "mic": reg.get("mic") or {}, "gas": reg.get("gas") or {},
            "no_signal_sec": float(((cfg.get("audio") or {}).get("mic") or {}).get("no_signal_sec", 10))}


def _event(location: str, device: str, kind: str, failing: Dict[str, Any]) -> Event:
    return make_event("system", "device_health", {"kind": kind, "failing": failing}, location_id=location,
                      device_id=device)


class _Publisher:
    def __init__(self, location: str, device: str, kind: str):
        self.location, self.device, self.kind = location, device, kind
        self.last: Optional[tuple] = None
        self.events: List[Tuple[float, Event]] = []

    def __call__(self, t: float, failing: Optional[Dict[str, Any]]) -> None:
        if failing is None:
            return
        key = tuple(sorted(failing))
        if key != self.last:
            self.last = key
            self.events.append((t, _event(self.location, self.device, self.kind, failing)))


def camera(s: Scenario, location: str, fault: Optional[Dict[str, Any]], rng: np.random.Generator):
    cfg = _cfg()["camera"]
    health = CameraHealth(cfg)
    pub = _Publisher(location, f"{location}-cam", "camera")
    scene = rng.integers(40, 200, size=FRAME).astype(np.uint8)
    frozen = None
    for i in range(int(s.duration_s * FPS) + 1):
        t = i / FPS
        frame = np.clip(scene.astype(int) + rng.integers(-6, 7, size=FRAME), 0, 255).astype(np.uint8)
        if fault and t >= float(fault["start"]):
            kind = fault["kind"]
            if kind == "dropout":
                pub(t, health.no_frame(t))
                continue
            if kind == "black":
                frame = rng.integers(0, 4, size=FRAME).astype(np.uint8)
            elif kind == "freeze":
                frozen = frame if frozen is None else frozen
                frame = frozen
            elif kind == "noise":
                frame = np.clip(frame.astype(int) + rng.integers(-60, 61, size=FRAME), 0, 255).astype(np.uint8)
        pub(t, health.observe(frame, t, motion=value((s.camera or {}).get("motion"), t) > 0.05))
    return pub.events


def mic(s: Scenario, location: str, fault: Optional[Dict[str, Any]], rng: np.random.Generator):
    c = _cfg()
    health = MicHealth(c["mic"])
    pub = _Publisher(location, f"{location}-mic", "mic")
    step = PCM / 16000
    last_frame = 0.0
    for i in range(int(s.duration_s / step) + 1):
        t = i * step
        frame = rng.normal(0, 300, PCM).astype(np.int16)                    # room noise ≈ −40 dBFS
        if fault and t >= float(fault["start"]):
            kind = fault["kind"]
            if kind == "dropout":
                if t - last_frame >= c["no_signal_sec"]:
                    pub(t, {"no_signal": {"value": c["no_signal_sec"], "detail": "немає сигналу"}})
                continue
            if kind == "silence":
                frame = np.zeros(PCM, dtype=np.int16)
            elif kind == "clipping":
                frame = np.clip(rng.normal(0, 40000, PCM), -32768, 32767).astype(np.int16)
            elif kind == "noise":
                frame = rng.normal(0, 6000, PCM).astype(np.int16)
        last_frame = t
        pub(t, health.observe(frame, t))
    return pub.events


def gas(s: Scenario, location: str, fault: Optional[Dict[str, Any]], index: int, rng: np.random.Generator):
    from tests.campaign.oracle import gas_table

    sensor = gas_sensors(s)[index]
    if sensor.get("driver") == "graphene":
        return []                                     # its GasHealth runs inside the emulator
    substance = gas_table().get(sensor["gas"])
    health = ReadingHealth(_cfg()["gas"])
    pub = _Publisher(location, f"{location}-gas-{index}", "gas")
    sample = float(sensor.get("sample_s", STEP))
    frozen = None
    crit = substance.ratio(1.0, sensor["unit"]) if substance else 0.0
    for t in np.arange(0.0, s.duration_s + 1e-9, sample):
        x = value(sensor.get("profile"), t) * (1 + rng.normal(0, float(sensor.get("noise", 0.01)))) * crit
        if fault and t >= float(fault["start"]):
            kind = fault["kind"]
            if kind == "dropout":
                pub(float(t), health.error())
                continue
            if kind == "freeze":
                frozen = x if frozen is None else frozen
                x = frozen
            elif kind == "zero":
                x = 0.0
            elif kind == "spikes" and rng.random() < float(fault.get("rate", 0.1)):
                x = 1000.0 * float(fault.get("height", 0.5)) * crit
            elif kind == "noise":
                x = max(0.0, x + rng.normal(0, float(fault.get("sigma", 0.3))))
            elif kind == "stuck_max":
                x = 1000.0 * crit
            elif kind == "drift":
                x += float(fault.get("per_min", 0.1)) * (t - float(fault["start"])) / 60
        pub(float(t), health.observe({sensor["gas"]: round(max(0.0, x), 6)}))
    return pub.events


def events_for(s: Scenario, location: str, rng: np.random.Generator) -> List[Tuple[float, Event]]:
    """:return: device_health events of every sensor of the scenario (with its faults)"""
    out: List[Tuple[float, Event]] = []
    faults = {(f["sensor"], int(f.get("index", 0))): f for f in s.faults}
    if s.location.get("camera", True):
        out += camera(s, location, faults.get(("camera", 0)), rng)
    if s.location.get("mic", True):
        out += mic(s, location, faults.get(("mic", 0)), rng)
    for i, _ in enumerate(gas_sensors(s)):
        out += gas(s, location, faults.get(("gas", i)), i, rng)
    return out
