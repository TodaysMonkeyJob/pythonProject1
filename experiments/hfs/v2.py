"""
V2-6 (TOD-62) the Article 1 scenarios through the V2 hierarchy (``modules/hfs/v2/system.py``) — the same events as
the V1 evaluation (``experiments/hfs/run.events_of``, same seeds), so V1 and V2 differ only in the decision system.

Labels: V1 is scored on ``scenarios.yaml``; V2 on the same labels with ``relabel_v2.yaml`` applied (scenarios whose
label rested on the removed noise type / speaker identity) — and, for reference, on the original labels too.
Metrics: accuracy, macro-F1, false alarms (level above the label), missed threats (below), missed critical.
"""
import copy
import datetime as dt
import os
import shutil
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import yaml

from experiments.hfs import metrics as M
from experiments.hfs.run import LOCATION, WEDNESDAY, events_of
from modules.hfs.v2.system import HierarchicalFuzzySystemV2

ORDER = {level: i for i, level in enumerate(M.LEVELS)}
V2_VARIANTS = {   # name → changes of config/fuzzy/v2 (hierarchy.yaml / top.yaml keys)
    "v2": {},
    "v2_additive": {"top.yaml": {"top_table": "additive"}},
    "v2_peaks": {"hierarchy.yaml": {"pass_up": "peaks"}},
    "v2_centroid": {"hierarchy.yaml": {"pass_up": "centroid"}},
}


def variant_dir(out_dir: str, name: str, changes: Dict[str, Dict[str, Any]], source: str) -> str:
    """:return: a copy of config/fuzzy/v2 with the variant's keys changed"""
    folder = os.path.join(out_dir, "variants", name)
    if os.path.isdir(folder):
        shutil.rmtree(folder)
    shutil.copytree(source, folder)
    for file, keys in changes.items():
        path = os.path.join(folder, file)
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        data.update(keys)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False, width=120)
    return folder


def run_v2(scenario: Dict[str, Any], config: Dict[str, Any], seed: int, directory: str) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    events, devices = events_of(scenario, rng)
    hh, mm = (int(x) for x in str((scenario.get("camera") or {}).get("time", "11:00")).split(":"))
    moment = dt.datetime.combine(WEDNESDAY, dt.time(hh, mm))
    start = 1_000_000.0
    now = [start]
    system = HierarchicalFuzzySystemV2(config, devices=lambda: devices, clock=lambda: now[0], directory=directory,
                                       local_now=lambda: moment + dt.timedelta(seconds=now[0] - start))
    for t, event in events:
        now[0] = start + t
        system.observe(event)
    now[0] = start + 60.0
    payload = system.evaluate(LOCATION, now[0])
    return {"level": payload["level"], "risk": payload["overall"], "partial": payload["partial"],
            "explosive": bool(payload.get("explosive")), "chain": payload["explanation"],
            "subsystems": {k: (v["term"], v["risk"]) for k, v in payload["subsystems"].items()}}


def labels(scenarios: List[Dict[str, Any]], relabel: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
    return {s["id"]: (relabel.get(s["id"]) or {}).get("to", s["label"]) for s in scenarios}


def score(results: Dict[str, Dict[str, Any]], truth: Dict[str, str]) -> Dict[str, Any]:
    ids = list(truth)
    t = [truth[i] for i in ids]
    p = [results[i]["level"] for i in ids]
    above = [i for i in ids if ORDER[results[i]["level"]] > ORDER[truth[i]]]
    below = [i for i in ids if ORDER[results[i]["level"]] < ORDER[truth[i]]]
    return {"accuracy": round(float(np.mean(np.array(t) == np.array(p))), 4), "macro_f1": M.macro_f1(t, p),
            "false_alarms": len(above), "missed": len(below),
            "missed_critical": sum(truth[i] == "critical" and results[i]["level"] != "critical" for i in ids),
            "false_alarm_ids": above, "missed_ids": below, "n": len(ids)}


def run_all(scenarios: List[Dict[str, Any]], base: Dict[str, Any], seed: int, out_dir: str,
            source: str = os.path.join("config", "fuzzy", "v2"),
            names: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """:param names: the variants to run (default: every one of ``V2_VARIANTS``)"""
    config = {"hfs": {**copy.deepcopy(base.get("hfs") or {}), "version": "v2", "it2": False},
              "identity": base.get("identity", {}), "gas": base.get("gas", {})}
    out = {}
    for name, changes in V2_VARIANTS.items():
        if names is not None and name not in names:
            continue
        directory = variant_dir(out_dir, name, changes, source)
        out[name] = {s["id"]: run_v2(s, config, seed + i, directory) for i, s in enumerate(scenarios)}
    return out
