"""
T1 (TOD-73) harness: replays scenarios through the real autonomous decision path — the HFS V2 system of the hub
(``modules/hfs/v2/system.py``: event intake, device exclusion, air / video / acoustic subsystems, the danger-word
lexicon, both top-level tables) — and logs every decision step.

The events are what the sensor workers publish (``streams.py``); the system cannot tell them from live ones. One
``HierarchicalFuzzySystemV2`` serves a whole set (each scenario is its own location, so no state is shared). At every
decision step (2 s, = ``hfs.top.update_sec``) the subsystems are evaluated once and both top tables combine the same
R1, R2, R3 — exactly what ``HierarchicalFuzzySystemV2.evaluate`` does for the configured table.
"""
import copy
import os
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import yaml

from modules.hfs.v2.system import HierarchicalFuzzySystemV2
from modules.hfs.v2.top import ORDER, TABLES, TopLevelV2
from tests.campaign.common import REPO, V2
from tests.campaign.scenario import Scenario
from tests.campaign.streams import devices_of, events_of

STEP = 2.0
WARMUP = 10.0
ALARM = ("H", "HH")
SUSTAIN = 3          # a level held this many decision steps in a row (6 s) is "sustained" (flicker filtered out)


def campaign_config(overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """:return: the deployed config.yaml sections the HFS reads, V2, the lexicon's committed seed (never the user's
    master copy)"""
    with open(os.path.join(REPO, "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out = {"hfs": {**copy.deepcopy(cfg.get("hfs") or {}), "version": "v2"}, "identity": cfg.get("identity", {}),
           "gas": cfg.get("gas", {}), "lexicon": {**(cfg.get("lexicon") or {}), "db": None}}
    for key, value in (overrides or {}).items():
        out[key] = {**out.get(key, {}), **value} if isinstance(value, dict) else value
    return out


class Harness:
    def __init__(self, directory: str = V2, config: Optional[Dict[str, Any]] = None,
                 combine: Optional[Callable[..., Any]] = None, missing_policy: Optional[Dict[str, str]] = None,
                 variants: Optional[Dict[str, Dict[str, Any]]] = None):
        """
        :param combine: optional ``(harness, location, nodes, safety, table) → decision`` replacing the top-level
                        combination; default = ``TopLevelV2.combine``
        :param variants: {name: {top_table, missing_policy}} top levels to compare (T3); default: both tables
        """
        self.now = 0.0
        self.rules_of: Dict[str, Dict[str, Any]] = {}
        self.devices: List[Dict[str, Any]] = []
        cfg = config or campaign_config()
        self.system = HierarchicalFuzzySystemV2(cfg, rules=lambda loc: self.rules_of.get(loc, {}),
                                                devices=lambda: self.devices, clock=lambda: self.now,
                                                directory=directory)
        variants = variants or {name: {"top_table": name, "missing_policy": missing_policy} for name in TABLES}
        self.tops = {name: TopLevelV2(self.system.hierarchy, directory, v["top_table"], v.get("missing_policy"))
                     for name, v in variants.items()}
        self.combine_fn = combine
        self.offset = 1_000_000.0

    def evaluate(self, location: str) -> Dict[str, Any]:
        s, now = self.system, self.now
        ms: Dict[str, float] = {}
        began = time.perf_counter()
        air = s.air.evaluate(location, now)
        ms["air"] = (time.perf_counter() - began) * 1000
        began = time.perf_counter()
        video = s.video.evaluate(location, now, s.available("camera", location))
        ms["video"] = (time.perf_counter() - began) * 1000
        began = time.perf_counter()
        acoustic = s.acoustic.evaluate(location, now, s.available("mic", location))
        ms["acoustic"] = (time.perf_counter() - began) * 1000
        nodes = {"r1": air["r1"], "r2": video["r2"], "r3": acoustic["r3"]}
        decisions = {}
        for name, top in self.tops.items():
            began = time.perf_counter()
            if self.combine_fn is not None:
                decisions[name] = self.combine_fn(self, location, nodes, air["safety"], name)
            else:
                decisions[name] = top.combine(nodes, air["safety"], s.failed_inputs(location, nodes))
            ms[f"top_{name}"] = (time.perf_counter() - began) * 1000
        return {"air": air, "video": video, "acoustic": acoustic, "nodes": nodes, "decisions": decisions, "ms": ms}

    def run(self, scenario: Scenario, seed: int, step: Optional[float] = None, keep_steps: bool = True,
            extra_events: Optional[List] = None) -> Dict[str, Any]:
        """
        :param extra_events: [(t, event)] added to the scenario's own (T3: device_health from the detectors)
        :return: {id, steps [...], predicted {table: term}, delay {table: s}, ...}
        """
        location = scenario.id
        self.rules_of[location] = {"activ": scenario.activ}
        self.devices = [d for d in self.devices if d["location_id"] != location] + devices_of(scenario, location)
        rng = np.random.default_rng(seed)
        events = events_of(scenario, location, rng) + list(extra_events or [])
        events.sort(key=lambda item: item[0])
        start = self.offset
        self.offset += scenario.duration_s + 10_000.0
        i, steps = 0, []
        for t in np.arange(0.0, scenario.duration_s + 1e-9, step or scenario.step_s):
            while i < len(events) and events[i][0] <= t:
                self.now = start + events[i][0]
                self.system.observe(events[i][1])
                i += 1
            self.now = start + float(t)
            out = self.evaluate(location)
            steps.append(self._step(float(t), out, keep_steps))
        return self.summary(scenario, steps, keep_steps, list(self.tops))

    @staticmethod
    def _step(t: float, out: Dict[str, Any], full: bool) -> Dict[str, Any]:
        nodes, decisions = out["nodes"], out["decisions"]
        row: Dict[str, Any] = {"t": t}
        for k in ("r1", "r2", "r3"):
            n = nodes[k]
            row[k] = None if n is None else round(n["value"], 4)
            row[f"{k}_term"] = None if n is None else n["term"]
        for name, d in decisions.items():
            row[f"r_{name}"] = None if d is None else round(d["overall"], 4)
            row[f"term_{name}"] = None if d is None else d["term"]
            if d is not None and d.get("unknown_corridor"):
                row[f"corridor_{name}"] = d["unknown_corridor"]
            if d is not None:
                row[f"fault_{name}"] = bool(d.get("sensor_fault"))
        sup = decisions.get("non_overestimating") or next(iter(decisions.values()), None) or {}
        row["safety_applied"] = bool(sup.get("safety_applied"))
        row["sensor_fault"] = bool(sup.get("sensor_fault"))
        row["failed"] = sup.get("failed") or []
        row["missing"] = sup.get("missing") or []
        if sup.get("unknown_corridor"):
            row["unknown_corridor"] = sup["unknown_corridor"]
        row["explosive"] = bool(sup.get("explosive"))
        row["ms"] = {k: round(v, 4) for k, v in out["ms"].items()}
        if full:
            air, video, acoustic = out["air"]["inputs"], out["video"]["inputs"], out["acoustic"]["inputs"]
            row["inputs"] = {**{k: v for k, v in air.items() if k != "gases"},
                             "p_unknown": video.get("p_unknown"), "m_motion": video.get("m_motion"),
                             "activ": video.get("activ"), "t_threat": acoustic.get("t_threat"),
                             "l_loudness": acoustic.get("l_loudness")}
            row["fired"] = {k: [f["text"] for f in (nodes[k] or {}).get("fired", [])[:3]] for k in nodes}
            row["fired"]["r"] = [f["text"] for f in (sup.get("fired") or {}).get("r", [])[:3]]
        return row

    @staticmethod
    def summary(scenario: Scenario, steps: List[Dict[str, Any]], keep_steps: bool = True,
                names: Optional[List[str]] = None) -> Dict[str, Any]:
        start = WARMUP if scenario.event_start_s is None else float(scenario.event_start_s)
        out = {"id": scenario.id, "set": scenario.set, "expected": scenario.expected_level,
               "description_uk": scenario.description_uk, "source": scenario.source, "tags": scenario.tags,
               "event_start_s": scenario.event_start_s, "predicted": {}, "sustained": {}, "peak_r": {},
               "delay_s": {}, "final": {}, "changes": {}}
        for name in names or TABLES:
            window = [s for s in steps if s["t"] >= start and s.get(f"term_{name}")]
            terms = [s[f"term_{name}"] for s in window]
            out["predicted"][name] = max(terms, key=ORDER.index) if terms else None
            out["peak_r"][name] = max((s[f"r_{name}"] for s in window), default=None)
            out["final"][name] = steps[-1].get(f"term_{name}") if steps else None
            out["sustained"][name] = sustained(terms)
            out["changes"][name] = sum(a != b for a, b in zip(terms, terms[1:], strict=False))
            alarm = next((s["t"] for s in window if s[f"term_{name}"] in ALARM), None)
            out["delay_s"][name] = None if alarm is None or scenario.event_start_s is None else \
                round(alarm - float(scenario.event_start_s), 1)
        out["ms_mean"] = {k: round(float(np.mean([s["ms"][k] for s in steps])), 4) for k in steps[0]["ms"]} \
            if steps else {}
        if keep_steps:
            out["steps"] = steps
        return out


def sustained(terms: List[str], n: int = SUSTAIN) -> Optional[str]:
    """:return: the highest level held for ≥ n steps in a row (the shortest run when there is none that long)"""
    if not terms:
        return None
    best, run = None, 0
    for i, term in enumerate(terms):
        run = run + 1 if i and terms[i - 1] == term else 1
        if run >= min(n, len(terms)) and (best is None or ORDER.index(term) > ORDER.index(best)):
            best = term
    return best or min(terms, key=ORDER.index)


def run_set(scenarios: List[Scenario], seed: int, harness: Optional[Harness] = None, keep_steps: bool = True,
            progress: bool = False) -> List[Dict[str, Any]]:
    harness = harness or Harness()
    out = []
    for i, s in enumerate(scenarios):
        out.append(harness.run(s, seed + i, keep_steps=keep_steps))
        if progress and (i + 1) % 50 == 0:
            print(f"  {i + 1} / {len(scenarios)}", flush=True)
    return out
