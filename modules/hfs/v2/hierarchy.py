"""
V2 hierarchy of the autonomous Article 1 system (TOD-56 / TOD-57): rule-table fuzzy systems
(``core/fuzzy/table.py``) wired by ``config/fuzzy/v2/hierarchy.yaml`` — the crisp output of a lower system is an
input of the upper one (R_AS, R_IR, R_PM2.5 → R1; R1, R2, R3 → R_total).

Missing data (a device offline, a subsystem without readings): the variable is unknown. A system with one of its two
table inputs unknown evaluates the known one with the other at 0 ("no evidence of risk", the TOD-41 behaviour) and is
marked ``partial``; a system with nothing known gives no value, and its upper systems treat it as unknown in turn.
Every node reports its value, dominant term, fired rules and whether it is partial.

Passing a value up (``pass_up``): centroid defuzzification never reaches the ends of [0, 1] — a system fully at HH
gives 0.889 with the common terms, which the upper system reads as H 0.33 / HH 0.67, so a single HH subsystem
ends as H one level up. ``centroid`` (default, as in the spec) passes the crisp value as it is; ``rescaled`` stretches
the attainable range [centroid of L, centroid of HH] of the lower system to [0, 1] first (``value_up`` in the result),
so HH stays HH through the levels. Which one to use is the supervisor's decision.
"""
import os
from typing import Any, Dict, List, Optional

import yaml

from core.fuzzy.table import V2_DIR, TableFIS


class Hierarchy:
    def __init__(self, directory: str = V2_DIR, spec: Optional[Dict[str, Any]] = None):
        self.dir = directory
        if spec is None:
            with open(os.path.join(directory, "hierarchy.yaml"), encoding="utf-8") as f:
                spec = yaml.safe_load(f) or {}
        self.corridor = str(spec.get("corridor", "off"))
        if self.corridor not in ("off", "it2"):
            raise ValueError(f"hierarchy corridor must be off | it2, got {self.corridor!r}")
        self.pass_up = str(spec.get("pass_up", "centroid"))
        if self.pass_up not in ("centroid", "rescaled"):
            raise ValueError(f"hierarchy pass_up must be centroid | rescaled, got {self.pass_up!r}")
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.systems: Dict[str, TableFIS] = {}
        for name, node in (spec.get("nodes") or {}).items():
            path = os.path.join(directory, node["system"])
            if not os.path.isfile(path):
                continue                                   # built in a later step
            self.nodes[name] = node
            self.systems[name] = TableFIS.load(path, os.path.join(directory, "common.yaml")).instance(name)
        self.order = self._order()
        self.air = dict(spec.get("air") or {})            # V2-2 inputs: window_sec, sample_sec, stale_sec

    def _order(self) -> List[str]:
        """Nodes after the nodes they read (raises on a cycle)."""
        done: List[str] = []
        visiting = set()

        def visit(name: str) -> None:
            if name in done:
                return
            if name in visiting:
                raise ValueError(f"hierarchy cycle at {name}")
            visiting.add(name)
            for source in self.nodes[name]["inputs"].values():
                kind, _, ref = str(source).partition(":")
                if kind == "node" and ref in self.nodes:
                    visit(ref)
            visiting.discard(name)
            done.append(name)

        for name in self.nodes:
            visit(name)
        return done

    def evaluate(self, measured: Dict[str, Any], switches: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        :param measured: {input name: crisp value or None} — the ``input:`` variables
        :param switches: crisp switch variables (video: activ); a switched node without its switch gives no value
        :return: {node: result or None}; a result carries value, term, fired, partial, missing
        """
        switches = switches or {}
        results: Dict[str, Optional[Dict[str, Any]]] = {}
        if self.corridor == "it2":
            raise NotImplementedError("the type-2 corridor on the V2 hierarchy comes with V2-6 (TOD-62)")
        for name in self.order:
            node, values = self.nodes[name], dict(switches)
            upstream_partial = False
            for var, source in node["inputs"].items():
                kind, _, ref = str(source).partition(":")
                if kind == "node":
                    result = results.get(ref)
                    values[var] = None if result is None else result["value_up"]
                    upstream_partial = upstream_partial or result is None or bool(result.get("partial"))
                else:
                    values[var] = measured.get(ref)
            system = self.systems[name]
            if system.switch_var is not None and values.get(system.switch_var) is None:
                results[name] = None                       # the crisp switch is unknown: no table to choose
                continue
            result = system.infer(values)
            if result is not None:
                unknown = [v for v, x in values.items() if x is None and v in node["inputs"]]
                result["partial"] = bool(result["partial"] or upstream_partial or unknown)
                result["unknown"] = unknown
                result["value_up"] = self._up(name, result["value"])
            results[name] = result
        return results

    def _up(self, name: str, value: float) -> float:
        if self.pass_up == "centroid":
            return value
        low, high = self.systems[name].output_range()
        return round(min(1.0, max(0.0, (value - low) / (high - low))), 4)
