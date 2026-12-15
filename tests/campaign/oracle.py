"""
T1 (TOD-73) expected level of a generated scenario, from the requirements — no fuzzy inference.

Every measured input is read as the term it belongs to most (the term sets of ``config/fuzzy/v2/common.yaml``), the
subsystem level is the cell of its rule table (the spec's tables are the requirements), the overall level is the
cell of the non-overestimating top table, and a gas at or above its C_crit is HH (the safety rule). The inputs are taken
from the noise-free profiles of the scenario on its own time grid: x_g = Σ c / c_crit, d_g = x_g(t) − x_g(t − Δt), the
share of unknown persons in view, the motion share, the loudness and the threat of the riskiest fragment of the last
``window_sec``. Expected level = the highest level over the decision steps from the event start on (from 10 s on
without an event: the first samples have no history).

This is how T1a / T1 label the semi-synthetic, public-data and Monte Carlo cases; the clean scenarios are labelled
by hand. The oracle shares the term sets and tables with the system on purpose: what it cannot know is the effect of
defuzzification, passing values up, noise, time windows and missing data — which is what the tests measure.
"""
import functools
import os
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

from core.fuzzy.table import TableFIS
from modules.hfs.gas_normalize import GasTable
from modules.hfs.v2.top import ORDER, additive_cell, non_overestimating_cell
from tests.campaign.common import GASES, V2
from tests.campaign.scenario import Scenario, value
from tests.campaign.streams import gas_sensors

STEP = 2.0
WARMUP = 10.0
POINT = {"L": 0.0, "M": 1 / 3, "H": 2 / 3, "HH": 1.0}       # the peak of each risk term


@functools.lru_cache(maxsize=1)
def gas_table() -> GasTable:
    return GasTable.load(GASES)


@functools.lru_cache(maxsize=1)
def systems() -> Dict[str, TableFIS]:
    common = os.path.join(V2, "common.yaml")
    out = {n: TableFIS.load(os.path.join(V2, f"{n}.yaml"), common) for n in ("air_lower", "r1", "video", "acoustic")}
    return out


@functools.lru_cache(maxsize=1)
def hierarchy() -> Dict[str, Any]:
    with open(os.path.join(V2, "hierarchy.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def _term(fis: TableFIS, name: str, x: float) -> str:
    return fis.inputs[name].terms.dominant(x)


def cell(fis: TableFIS, values: Dict[str, Any], switch: Any = None) -> str:
    table = fis.table_for(switch)
    terms = {a: _term(fis, a, values[a]) for a in table.axes}
    return table.cell(terms, fis.inputs)


def lower(x: float, d: float) -> str:
    return cell(systems()["air_lower"], {"concentration": x, "dynamics": d})


def r1(levels: Dict[str, Optional[str]]) -> Optional[str]:
    """:param levels: {as, ir, pm25: term or None (not covered)}"""
    if all(v is None for v in levels.values()):
        return None
    lv = {k: (v or "L") for k, v in levels.items()}
    a = max(POINT[lv["as"]], POINT[lv["ir"]])
    return cell(systems()["r1"], {"r_as_or_ir": a, "r_pm25": POINT[lv["pm25"]]})


def r2(share: float, motion: float, activ: bool) -> str:
    return cell(systems()["video"], {"share": share, "intensity": motion}, activ)


def r3(threat: float, loudness: float) -> str:
    return cell(systems()["acoustic"], {"threat": threat, "loudness": loudness})


def top(levels: Dict[str, Optional[str]], table: str = "non_overestimating") -> str:
    lv = [levels.get(k) or "L" for k in ("r1", "r2", "r3")]
    return (non_overestimating_cell if table == "non_overestimating" else additive_cell)(*lv)


def max_level(levels: List[str]) -> str:
    return max(levels, key=ORDER.index) if levels else "L"


@functools.lru_cache(maxsize=1)
def _words():
    from modules.audio.keywords import DangerWords

    with open(os.path.join(os.path.dirname(GASES), "..", "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return DangerWords.load({**cfg["lexicon"], "db": None})


def threat_of(text: str, loudness_db: Optional[float]) -> float:
    with open(os.path.join(V2, "acoustic.yaml"), encoding="utf-8") as f:
        mode = (yaml.safe_load(f) or {}).get("threat_mode", "weighted")
    return float(_words().threat(text, mode, loudness_db)["threat"])


def timeline(s: Scenario, table: str = "non_overestimating") -> List[Dict[str, Any]]:
    """:return: per decision step {t, r1, r2, r3, r} as terms (None = subsystem not installed)"""
    gt = gas_table()
    window = float(hierarchy()["air"]["window_sec"])
    sensors = [g for g in gas_sensors(s) if g.get("gas")]      # a graphene board is labelled by its data set
    systems_of = {}
    for sensor in sensors:
        sub = gt.get(sensor["gas"])
        systems_of[id(sensor)] = None if sub is None else \
            {"asphyxiant": "as", "irritant": "ir", "solvents": "ir", "particles": "pm25"}.get(sub.group)
    covered = {v for v in systems_of.values() if v}

    def x_at(t: float) -> Dict[str, float]:
        x = {k: 0.0 for k in ("as", "ir", "pm25")}
        for sensor in sensors:
            system = systems_of[id(sensor)]
            if system:
                c = value(sensor.get("profile"), max(0.0, t))
                x[system] += gt.get(sensor["gas"]).ratio(c, sensor["unit"])
        return {k: min(1.2, v) for k, v in x.items()}

    def critical_at(t: float) -> bool:
        return any(gt.get(se["gas"]) is not None and
                   gt.get(se["gas"]).ratio(value(se.get("profile"), t), se["unit"]) >= 1.0 for se in sensors)

    fragments = []
    for f in (s.audio or {}).get("speech") or []:
        fragments.append((float(f["t"]), threat_of(f["text"], f.get("loudness_db"))))
    acoustic_window = 30.0
    out = []
    for t in np.arange(0.0, s.duration_s + 1e-9, s.step_s):
        levels: Dict[str, Optional[str]] = {"r1": None, "r2": None, "r3": None}
        if sensors:
            x, x0 = x_at(t), x_at(max(0.0, t - window))
            lv = {k: (lower(x[k], max(-1.0, min(1.0, x[k] - x0[k]))) if k in covered else None) for k in x}
            levels["r1"] = "HH" if critical_at(t) else r1(lv)
        if s.location.get("camera", True):
            persons = [p for p in (s.camera or {}).get("persons") or []
                       if float(p.get("from", 0)) <= t < float(p.get("to", s.duration_s + 1))]
            decided = [p for p in persons if p.get("known") or p.get("face") != "none" or
                       t - float(p.get("from", 0)) >= 10]
            unknown = sum(not p.get("known") for p in decided)
            share = unknown / len(decided) if decided else 0.0
            levels["r2"] = r2(share, value((s.camera or {}).get("motion"), t), s.activ)
        if s.location.get("mic", True):
            recent = [th for ts, th in fragments if ts <= t < ts + acoustic_window]
            levels["r3"] = r3(max(recent, default=0.0), value((s.audio or {}).get("loudness"), t))
        out.append({"t": float(t), **levels, "r": top(levels, table)})
    return out


def expected(s: Scenario, table: str = "non_overestimating") -> str:
    start = WARMUP if s.event_start_s is None else float(s.event_start_s)
    return max_level([step["r"] for step in timeline(s, table) if step["t"] >= start])
