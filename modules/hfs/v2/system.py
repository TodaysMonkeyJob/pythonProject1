"""
V2-5 (TOD-61) the whole V2 hierarchy as the HFS module's decision system (``config.yaml`` ``hfs.version: v2``):
air (R_AS / R_IR / R_PM2.5 → R1), video (R2), acoustic (R3) → top level R, one ``hfs_risk`` per location in the V1
payload shape (risk1..3, overall, level low / medium / high / critical, partial, missing gas / camera / audio,
subsystems, fired_rules_by_level), so the location state, the agents and the dashboard read it unchanged, plus
``hfs_version: v2`` and ``v2`` = the decision record (R1, R2, R3 → R, ``chain_text``).

The V1 cross-subsystem escalation (TOD-51, ``top_escalation.py``) and multi-gas escalation (TOD-50) are not used:
the R1 and top-level tables replace them. Device exclusion (offline / failing health checks) and the publication
policy (on change, ``min_delta``, ``keepalive_sec``) are the V1 ones. The corridor stays off until V2-6.
"""
import hashlib
import json
import os
import time
from typing import Any, Callable, Dict, List, Optional

import yaml

from core.events import Event
from core.fuzzy.table import V2_DIR
from modules.hfs.v2.acoustic import AcousticSubsystem
from modules.hfs.v2.air import AirPollution
from modules.hfs.v2.hierarchy import Hierarchy
from modules.hfs.v2.top import LEVEL, TopLevelV2
from modules.hfs.v2.video import VideoSubsystem
from modules.hfs.worker import EXCLUDING_CHECKS, HierarchicalFuzzySystem

SUBSYSTEM_NODE = {"gas": "r1", "camera": "r2", "audio": "r3"}


class _Part:
    """One V2 subsystem behind the interface ``HierarchicalFuzzySystem`` uses (observe / forget / locations)."""

    def __init__(self, name: str, device_kind: str, event_types, stale_sec: float = 30.0):
        self.name, self.device_kind, self.event_types = name, device_kind, tuple(event_types)
        self.calibration_factors: Dict[str, float] = {}      # C1 (TOD-54): not used by the type-1 V2 system yet
        self.last_seen: Dict[str, float] = {}
        self.stale_sec = float(stale_sec)

    def wants(self, event: Event) -> bool:
        return event.type in self.event_types

    def observe(self, event: Event, now: float) -> None:
        self.last_seen[event.location_id] = now

    def locations(self) -> List[str]:
        return list(self.last_seen)


class _Air(_Part):
    def __init__(self, air: AirPollution):
        super().__init__("gas", "gas", ("gas_reading",))
        self.air = air

    def observe(self, event: Event, now: float) -> None:
        super().observe(event, now)
        self.air.observe(event.location_id, event.device_id, event.payload, now)

    def forget_device(self, device_id: str) -> None:
        self.air.forget(device_id)


class _Video(_Part):
    def __init__(self, video: VideoSubsystem):
        super().__init__("camera", "camera", video.inputs.camera.event_types)
        self.video = video

    def observe(self, event: Event, now: float) -> None:
        super().observe(event, now)
        self.video.observe(event, now)

    def forget_device(self, device_id: str) -> None:
        self.video.inputs.forget_device(device_id)


class _Acoustic(_Part):
    def __init__(self, acoustic: AcousticSubsystem):
        super().__init__("audio", "mic", ("audio_level", "sound", "speech"))
        self.acoustic = acoustic

    def observe(self, event: Event, now: float) -> None:
        super().observe(event, now)
        self.acoustic.observe(event, now)

    def forget_device(self, device_id: str) -> None:
        self.acoustic.inputs.forget_device(device_id)


class HierarchicalFuzzySystemV2(HierarchicalFuzzySystem):
    """``observe`` events, ``tick`` → hfs_risk payloads — the V2 hierarchy (same interface as V1)."""

    def __init__(self, config: Dict[str, Any], rules: Callable[[str], Dict[str, Any]] = lambda location_id: {},
                 devices: Callable[[], List[Dict[str, Any]]] = lambda: [], clock: Callable[[], float] = time.time,
                 ignore=("hub", "unknown"), names: Callable[[str], str] = lambda location_id: location_id,
                 directory: str = V2_DIR, **camera_kwargs):
        cfg = config.get("hfs") or {}
        v2 = cfg.get("v2") or {}
        directory = v2.get("dir", directory)
        gas_cfg = cfg.get("gas") or {}
        self.directory = directory
        self.air = AirPollution.from_files(directory, gas_cfg.get("gases", "config/gases.yaml"),
                                           cfg.get("uncertainty", "config/uncertainty.yaml") if cfg.get("it2", True)
                                           else None, critical_set=v2.get("critical_set"))
        self.video = VideoSubsystem.from_files(directory, config, rules=rules, clock=clock, **camera_kwargs)
        self.acoustic = AcousticSubsystem.from_files(directory, config)
        self.hierarchy = Hierarchy(directory)
        self.top = TopLevelV2(self.hierarchy, directory, v2.get("top_table"))
        self.top.update_sec = float((cfg.get("top") or {}).get("update_sec", 2.0))
        self.subsystems = {"gas": _Air(self.air), "camera": _Video(self.video), "audio": _Acoustic(self.acoustic)}
        self.rules, self.names = rules, names
        self.devices, self.clock, self.ignore = devices, clock, ignore
        self.min_delta = float(cfg.get("min_delta", 0.05))
        self.keepalive = float(cfg.get("keepalive_sec", 30))
        self.exclude_checks = tuple((cfg.get("health") or {}).get("exclude") or EXCLUDING_CHECKS)
        self.excluded: Dict[str, Dict[str, Any]] = {}
        self.results: Dict[str, Dict[str, Optional[Dict[str, Any]]]] = {}
        self.due: Dict[tuple, float] = {}
        self.published: Dict[str, Dict[str, Any]] = {}
        self.published_at: Dict[str, float] = {}

    def evaluate(self, location_id: str, now: float) -> Optional[Dict[str, Any]]:
        """:return: the hfs_risk payload of the location (V1 shape + ``v2``) or None without any data"""
        air = self.air.evaluate(location_id, now)
        video = self.video.evaluate(location_id, now, self.available("camera", location_id))
        acoustic = self.acoustic.evaluate(location_id, now, self.available("mic", location_id))
        nodes = {"r1": air["r1"], "r2": video["r2"], "r3": acoustic["r3"]}
        decision = self.top.combine(nodes, air["safety"], self.failed_inputs(location_id, nodes))
        if decision is None:
            return None
        inputs = {"gas": air["inputs"], "camera": video["inputs"], "audio": acoustic["inputs"]}
        subsystems, fired = {}, {}
        for name, node in SUBSYSTEM_NODE.items():
            result = nodes[node]
            if result is None:
                continue
            excluded = self.excluded_in(location_id, name)
            subsystems[name] = {"risk": result["value"], "level": self.top_level(result["term"]),
                                "term": result["term"], "partial": bool(result.get("partial") or excluded),
                                "inputs": {k: v for k, v in inputs[name].items() if k != "gases"},
                                **({"excluded": excluded} if excluded else {})}
            fired[name] = [f["text"] for f in result.get("fired", [])][:5]
        if air["safety"]:
            subsystems.setdefault("gas", {})["safety"] = air["safety"]
        fired["top"] = [f["text"] for f in decision["fired"]["r"]][:5]
        missing = [name for name, node in SUBSYSTEM_NODE.items() if nodes[node] is None]
        payload = {"risk1": nodes["r1"]["value"] if nodes["r1"] else None,
                   "risk2": nodes["r2"]["value"] if nodes["r2"] else None,
                   "risk3": nodes["r3"]["value"] if nodes["r3"] else None,
                   "overall": decision["overall"], "level": decision["level"],
                   "interval": [decision["overall"], decision["overall"]], "corridor_width": 0.0,
                   "partial": decision["partial"] or any(s.get("partial") for s in subsystems.values()),
                   "missing": missing, "subsystems": subsystems, "fired_rules_by_level": fired,
                   "explanation": decision["chain_text"], "hfs_version": "v2",
                   "v2": {k: decision[k] for k in ("r1", "r2", "r3", "r", "top_table", "safety_applied")},
                   "failed": decision["failed"], "sensor_fault": decision["sensor_fault"],
                   "excluded": self.excluded_in(location_id)}
        if decision.get("unknown_corridor"):                      # T3 policy unknown_corridor: R of a failed input
            payload.update(interval=decision["unknown_corridor"],
                           corridor_width=round(decision["unknown_corridor"][1] - decision["unknown_corridor"][0], 4))
        if decision.get("safety"):
            payload.update(safety=decision["safety"], explosive=decision["explosive"])
        if decision["safety_applied"]:
            payload["safety_overruled"] = decision["safety_overruled"]
        return payload

    def failed_inputs(self, location_id: str, nodes: Dict[str, Optional[Dict[str, Any]]]) -> List[str]:
        """TOD-72 (T3): top inputs without data although the location has a sensor of that kind (registered, not
        archived — online, offline or excluded): a failed sensor, not a missing one"""
        kinds = {d.get("kind") for d in self.devices() if d.get("location_id") == location_id
                 and not d.get("archived")}
        return [node for name, node in SUBSYSTEM_NODE.items() if nodes.get(node) is None
                and self.subsystems[name].device_kind in kinds]

    @staticmethod
    def top_level(term: str) -> str:
        return LEVEL[term]

    def rules_versions(self) -> Dict[str, str]:
        """:return: a short sha256 of every V2 rule table (the cells as written, terms of common.yaml) — hfs_risk
        carries it like the V1 rule base versions"""
        with open(os.path.join(self.directory, "common.yaml"), encoding="utf-8") as f:
            common = yaml.safe_load(f) or {}
        out = {}
        for name in ("air_lower", "r1", "video", "acoustic", "top"):
            with open(os.path.join(self.directory, f"{name}.yaml"), encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            content = {"table": data.get("table") or data.get("switch"), "inputs": data.get("inputs"),
                       "terms": {t: common.get(t) for t in {i["terms"] for i in data.get("inputs") or []}
                                 if isinstance(t, str)}}
            text = json.dumps(content, sort_keys=True, ensure_ascii=False)
            out[name] = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        return out
