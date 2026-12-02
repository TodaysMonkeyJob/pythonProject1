"""
V2-2 (TOD-58) air-pollution subsystem of the V2 hierarchy: gas / particle readings → the inputs of the three
lower-level systems (R_AS, R_IR, R_PM2.5 = ``config/fuzzy/v2/air_lower.yaml``) → R1 (``r1.yaml``).

* **Groups.** Every gas of ``config/gases.yaml`` has an effect group; the group's ``v2`` key says which system it
  feeds: ``as`` (asphyxiant gases), ``ir`` (irritant gases; organic solvents counted here too), ``pm25`` (particles).
* **Mixture index** of a system: x_g = Σ_j C_j / C_j^cr over its gases, from native-unit readings (TOD-48
  conversion, the selected ``critical_set``), clipped to [0, 1.2]. Two sensors of the same gas: the larger reading.
  One gas per type (the article: CO₂, NH₃, PM2.5) is the special case of one term in the sum.
* **Dynamics** of the mixture index itself: d_g = x_g(t) − x_g(t − Δt), clipped to [−1, 1] — it always refers to
  the same quantity as the concentration input, so a fast-changing minor gas cannot hide behind a dominant one.
  Before Δt of history exists the change is taken over the history there is (0 with a single sample).
* **Missing data.** A system is known when a fresh reading (≤ ``stale_sec``) covers one of its gases. A sensor
  covers the systems of the gases it has ever reported, so its "clean air" reading means 0 for them. A system
  nobody covers is unknown: its node gives no value and R1 is ``partial``.
* **Safety** (TOD-53, kept): a substance whose lower bound is ≥ its C_crit makes R1 HH whatever the tables say, and
  a flammable gas ≥ LEL adds the explosion flag. With centroid defuzzification the tables alone give R1 ≈ H for a
  single gas at the critical level (the centroid of HH is 0.889, read one level up as H / HH), so the invariant is
  part of the design here, not a rule-base defect: it is recorded in ``safety_applied``, not as a violation.

The multi-gas escalation of V1 (TOD-50, ``modules/hfs/gas_escalation.py``) is not used: the mixture index and the
R1 table replace it.
"""
from collections import deque
from typing import Any, Deque, Dict, Optional, Set, Tuple

from core.fuzzy.table import V2_DIR
from modules.hfs.gas_normalize import NORM_MAX, GasTable, UnitError, reading_items
from modules.hfs.gas_safety import CLEAN, SafetyTracker
from modules.hfs.v2.hierarchy import Hierarchy

SYSTEMS = ("as", "ir", "pm25")
NODES = {"as": "r_as", "ir": "r_ir", "pm25": "r_pm25"}


class AirInputs:
    """Latest readings per location and sensor → mixture index and dynamics per system."""

    def __init__(self, table: GasTable, window_sec: float = 60.0, stale_sec: float = 30.0):
        self.table, self.window_sec, self.stale_sec = table, float(window_sec), float(stale_sec)
        self.system_of_group = {g: spec.get("v2") for g, spec in table.groups.items() if spec.get("v2")}
        bad = set(self.system_of_group.values()) - set(SYSTEMS)
        if bad:
            raise ValueError(f"gases.yaml groups: v2 must be one of {SYSTEMS}, got {sorted(bad)}")
        self.sensors: Dict[str, Dict[str, Tuple[float, Dict[str, float]]]] = {}   # location → device → (ts, ratios)
        self.coverage: Dict[str, Set[str]] = {}                                  # device → systems
        self.history: Dict[str, Dict[str, Deque[Tuple[float, float]]]] = {}       # location → system → (ts, x)

    def system(self, gas: Optional[str]) -> Optional[str]:
        substance = self.table.get(gas)
        return None if substance is None else self.system_of_group.get(substance.group)

    def observe(self, location_id: str, device_id: str, payload: Dict[str, Any], now: float) -> None:
        """:param payload: a ``gas_reading`` (the sensor's whole current state)"""
        ratios: Dict[str, float] = {}
        cover = self.coverage.setdefault(device_id, set())
        for item in reading_items(payload):
            if str(item["gas"] or "").lower() in CLEAN:
                continue
            substance, system = self.table.get(item["gas"]), self.system(item["gas"])
            if substance is None or system is None:
                continue
            try:
                ratio = substance.ratio(item["value"], item["unit"])
            except UnitError:
                continue
            ratios[substance.name] = max(ratios.get(substance.name, 0.0), ratio)
            cover.add(system)
        self.sensors.setdefault(location_id, {})[device_id] = (now, ratios)
        for system, x in self.mixture(location_id, now)[0].items():
            if x is not None:
                self._record(location_id, system, now, x)

    def forget(self, device_id: str) -> None:
        for per_location in self.sensors.values():
            per_location.pop(device_id, None)

    def mixture(self, location_id: str, now: float) -> Tuple[Dict[str, Optional[float]], Dict[str, Dict[str, float]]]:
        """:return: ({system: x_g or None when unknown}, {system: {gas: c / c_crit}})"""
        fresh = [(dev, ratios) for dev, (ts, ratios) in (self.sensors.get(location_id) or {}).items()
                 if now - ts <= self.stale_sec]
        covered = set().union(*(self.coverage.get(dev, set()) for dev, _ in fresh)) if fresh else set()
        gases: Dict[str, Dict[str, float]] = {s: {} for s in SYSTEMS}
        for _, ratios in fresh:
            for gas, ratio in ratios.items():
                system = self.system(gas)
                gases[system][gas] = max(gases[system].get(gas, 0.0), ratio)
        x = {s: (min(NORM_MAX, sum(gases[s].values())) if s in covered else None) for s in SYSTEMS}
        return x, {s: {g: round(r, 4) for g, r in v.items()} for s, v in gases.items() if v}

    def _record(self, location_id: str, system: str, now: float, x: float) -> None:
        samples = self.history.setdefault(location_id, {}).setdefault(system, deque())
        samples.append((now, x))
        while len(samples) > 1 and samples[1][0] <= now - self.window_sec:   # keep one sample at / before t − Δt
            samples.popleft()

    def dynamics(self, location_id: str, system: str, now: float, x: float) -> float:
        """:return: x(now) − x(now − Δt): the last sample at / before now − Δt, else the oldest one"""
        samples = (self.history.get(location_id) or {}).get(system)
        if not samples:
            return 0.0
        reference = samples[0][1]
        for ts, value in samples:
            if ts > now - self.window_sec:
                break
            reference = value
        return max(-1.0, min(1.0, x - reference))

    def inputs(self, location_id: str, now: float) -> Dict[str, Any]:
        """:return: {x_as, d_as, x_ir, …} (None for an unknown system) + ``gases`` per system"""
        x, gases = self.mixture(location_id, now)
        out: Dict[str, Any] = {}
        for s in SYSTEMS:
            out[f"x_{s}"] = None if x[s] is None else round(x[s], 4)
            out[f"d_{s}"] = None if x[s] is None else round(self.dynamics(location_id, s, now, x[s]), 4)
        out["gases"] = gases
        return out


class AirPollution:
    """R_AS, R_IR, R_PM2.5 and R1 of one location from its gas / particle readings, with the safety invariant."""

    def __init__(self, hierarchy: Hierarchy, table: GasTable, safety: Optional[SafetyTracker] = None):
        air = hierarchy.air
        self.hierarchy = hierarchy
        self.inputs = AirInputs(table, air.get("window_sec", 60.0), air.get("stale_sec", 30.0))
        self.safety = safety if safety is not None else SafetyTracker(table, None, air.get("stale_sec", 30.0))
        self.hh_floor = hierarchy.systems["r1"].output_range()[1]     # R1 with HH fully fired alone

    @classmethod
    def from_files(cls, directory: str = V2_DIR, gases: str = "config/gases.yaml",
                   uncertainty: Optional[str] = "config/uncertainty.yaml",
                   critical_set: Optional[str] = None) -> "AirPollution":
        from modules.hfs.uncertainty import Uncertainty
        hierarchy = Hierarchy(directory)
        table = GasTable.load(gases, critical_set)
        safety = SafetyTracker(table, Uncertainty.load(uncertainty, table) if uncertainty else None,
                               hierarchy.air.get("stale_sec", 30.0))
        return cls(hierarchy, table, safety)

    def observe(self, location_id: str, device_id: str, payload: Dict[str, Any], now: float) -> None:
        self.inputs.observe(location_id, device_id, payload, now)
        self.safety.observe(location_id, device_id, payload, now)

    def forget(self, device_id: str) -> None:
        self.inputs.forget(device_id)
        self.safety.forget(device_id)

    def evaluate(self, location_id: str, now: float) -> Dict[str, Any]:
        """
        :return: {inputs, nodes: {r_as, r_ir, r_pm25, r1: result or None}, r1, safety, explosive, safety_applied};
                 a node result as ``TableFIS.infer`` (+ partial / unknown / value_up of the hierarchy)
        """
        inputs = self.inputs.inputs(location_id, now)
        nodes = self.hierarchy.evaluate({k: v for k, v in inputs.items() if k != "gases"})
        air = {n: nodes.get(n) for n in (*NODES.values(), "r1")}
        safety = self.safety.state(location_id, now)
        r1, applied = air["r1"], False
        if safety and safety.get("critical") and (r1 is None or r1["term"] != "HH"):
            applied = True
            before = None if r1 is None else {"value": r1["value"], "term": r1["term"]}
            r1 = dict(r1 or {"fired": [], "degrees": {}, "missing": [], "unknown": [], "partial": True})
            r1.update(value=round(max(r1.get("value", 0.0), self.hh_floor), 4), term="HH",
                      safety_overruled={"by": "air_tables", "before": before})
            r1["value_up"] = self.hierarchy._up("r1", r1["value"])
            air["r1"] = r1
        return {"inputs": inputs, "nodes": air, "r1": r1, "safety": safety,
                "explosive": bool(safety and safety.get("explosive")), "safety_applied": applied}
