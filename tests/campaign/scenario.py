"""
T1 (TOD-73) scenario of the test campaign: what every sensor of one location sends over time, which sensors exist,
ACTIV, the expected level and a short Ukrainian description. One scenario = one YAML file in
``tests/campaign/scenarios/<set>/<id>.yaml``::

    id: c001
    set: clean
    description_uk: "Порожнє приміщення вдень, чисте повітря, тиша"
    location: {camera: true, gas: true, mic: true}      # which sensors the location has
    activ: true                  # people are expected now (working hours); false = nobody should be there
    preroll_s: 60                # gas readings before t = 0 (the situation has lasted); 0 = the hub starts at t = 0
    duration_s: 120
    event_start_s: null          # when the dangerous event starts (decision delay is counted from here)
    expected_level: L            # L | M | H | HH, written before the run
    gas:                         # one entry per sensor
      - {gas: ammonia, unit: ppm, profile: {kind: const, value: 10}, noise: 0.01, sample_s: 2}
    camera:
      persons: [{known: true, from: 0, to: 120}]       # face: none → never identified (unknown after 10 s)
      motion: {kind: const, value: 0.05}
    audio:
      loudness: {kind: const, value: 0}                # dB above the microphone's background
      speech: [{t: 40, text: "Пожежа!", loudness_db: 30}]
    faults: [{sensor: gas, index: 0, kind: freeze, start: 30}]   # T3 failure injection (optional)

Profiles (``value(t)``): const {value}; step {base, value, at}; ramp {base, value, start, end}; spike {base, value,
at, width}; slow_rise {base, value, start, tau}; pulse {base, value, start, end}; series {t: [...], v: [...],
interp?: linear} (step hold or linear; public data replays). Noise is multiplicative for gas (share of the value),
additive for motion / loudness.
"""
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

LEVELS = ("L", "M", "H", "HH")
LEVEL_OF = {"low": "L", "medium": "M", "high": "H", "critical": "HH"}
SENSORS = ("camera", "gas", "mic")


@dataclass
class Scenario:
    id: str
    set: str
    description_uk: str
    location: Dict[str, bool]
    activ: bool = True
    duration_s: float = 120.0
    event_start_s: Optional[float] = None
    expected_level: Optional[str] = None
    gas: List[Dict[str, Any]] = field(default_factory=list)
    camera: Dict[str, Any] = field(default_factory=dict)
    audio: Dict[str, Any] = field(default_factory=dict)
    faults: List[Dict[str, Any]] = field(default_factory=list)
    raw_events: List[Dict[str, Any]] = field(default_factory=list)   # [{t, sensor, type, payload}] as given
    preroll_s: float = 60.0               # gas history before t = 0 (0: the hub starts with it)
    step_s: float = 2.0                   # decision step (hours-long public-data replays: 60 s)
    source: Optional[str] = None          # where the data come from (generated / data set id)
    tags: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Scenario":
        location = {k: bool((d.get("location") or {}).get(k, True)) for k in SENSORS}
        return cls(id=str(d["id"]), set=str(d.get("set", "")), description_uk=str(d.get("description_uk", "")),
                   location=location, activ=bool(d.get("activ", True)), duration_s=float(d.get("duration_s", 120)),
                   event_start_s=d.get("event_start_s"), expected_level=d.get("expected_level"),
                   gas=list(d.get("gas") or []), camera=dict(d.get("camera") or {}), audio=dict(d.get("audio") or {}),
                   faults=list(d.get("faults") or []),
                   raw_events=list(d.get("raw_events") or []), preroll_s=float(d.get("preroll_s", 60.0)),
                   step_s=float(d.get("step_s", 2.0)),
                   source=d.get("source"), tags=list(d.get("tags") or []))

    def to_dict(self) -> Dict[str, Any]:
        out = {"id": self.id, "set": self.set, "description_uk": self.description_uk, "location": self.location,
               "activ": self.activ, "duration_s": self.duration_s, "event_start_s": self.event_start_s,
               "expected_level": self.expected_level}
        if self.preroll_s != 60.0:
            out["preroll_s"] = self.preroll_s
        if self.step_s != 2.0:
            out["step_s"] = self.step_s
        for key in ("source", "tags", "gas", "camera", "audio", "faults", "raw_events"):
            value = getattr(self, key)
            if value:
                out[key] = value
        return out


def load(path: str) -> Scenario:
    with open(path, encoding="utf-8") as f:
        return Scenario.from_dict(yaml.safe_load(f))


def load_set(folder: str) -> List[Scenario]:
    if not os.path.isdir(folder):
        return []
    return [load(os.path.join(folder, name)) for name in sorted(os.listdir(folder))
            if name.endswith(".yaml") and not name.startswith("_")]          # _*.yaml: other case lists


def save(scenario: Scenario, folder: str) -> str:
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{scenario.id}.yaml")
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(scenario.to_dict(), f, allow_unicode=True, sort_keys=False, width=120,
                       default_flow_style=None)
    return path


# --- profiles ---------------------------------------------------------------------------------------------------------

def value(profile: Optional[Dict[str, Any]], t: float) -> float:
    """:return: the value of a profile at time t (s); None profile → 0"""
    if not profile:
        return 0.0
    kind = profile.get("kind", "const")
    base = float(profile.get("base", 0.0))
    if kind == "const":
        return float(profile.get("value", 0.0))
    if kind == "step":
        return float(profile["value"]) if t >= float(profile["at"]) else base
    if kind == "ramp":
        start, end = float(profile["start"]), float(profile["end"])
        if t <= start:
            return base
        if t >= end:
            return float(profile["value"])
        return base + (float(profile["value"]) - base) * (t - start) / (end - start)
    if kind == "spike":
        at, width = float(profile["at"]), float(profile.get("width", 4))
        return float(profile["value"]) if at <= t < at + width else base
    if kind == "pulse":
        return float(profile["value"]) if float(profile["start"]) <= t < float(profile["end"]) else base
    if kind == "slow_rise":
        start, tau = float(profile["start"]), float(profile.get("tau", 60))
        if t <= start:
            return base
        return base + (float(profile["value"]) - base) * (1 - math.exp(-(t - start) / tau))
    if kind == "series":
        ts, vs = profile["t"], profile["v"]
        if profile.get("interp") == "linear":
            return float(np.interp(t, ts, vs))
        i = int(np.searchsorted(ts, t, side="right")) - 1
        return float(vs[max(0, min(i, len(vs) - 1))])
    raise ValueError(f"unknown profile kind {kind!r}")


def peak(profile: Optional[Dict[str, Any]], duration: float, step: float = 1.0) -> float:
    return max(value(profile, t) for t in np.arange(0.0, duration + step, step))
