"""
V2 hierarchy of the autonomous Article 1 system (TOD-56 / TOD-57): rule-table fuzzy systems
(``core/fuzzy/table.py``) wired by ``config/fuzzy/v2/hierarchy.yaml`` — the crisp output of a lower system is an
input of the upper one (R_AS, R_IR, R_PM2.5 → R1; R1, R2, R3 → R_total).

Corridor (V2-6 / TOD-62, ``corridor: it2``, an extension — the article's main result is type-1): every node gets
[y_l, y_r] from the δ of its measured inputs and the corridors of its lower nodes (``core.fuzzy.table.infer_interval``).

Missing data (a device offline, a subsystem without readings): the variable is unknown. A system with one of its two
table inputs unknown evaluates the known one with the other at 0 ("no evidence of risk", the TOD-41 behaviour) and is
marked ``partial``; a system with nothing known gives no value, and its upper systems treat it as unknown in turn.
Every node reports its value, dominant term, fired rules and whether it is partial.

Passing a value up (``pass_up``): centroid defuzzification never reaches the ends of [0, 1] — a system fully at HH
gives 0.889 with the common terms, which the upper system reads as H 0.33 / HH 0.67, so a single HH subsystem
ends as H one level up. ``centroid`` (default, as in the spec) passes the crisp value as it is; ``rescaled`` stretches
the attainable range [centroid of L, centroid of HH] of the lower system to [0, 1] first (``value_up`` in the result),
so HH stays HH through the levels, but M / H shift (0.333 → 0.286); ``peaks`` (TOD-61, shipped config) maps the
centroid of every output term fired alone to the point the term stands for — L 0.111 → 0, M 0.333 → 0.333,
H 0.667 → 0.667, HH 0.889 → 1, linear in between — so a system fully at a level is read as exactly that level one
level up (the V2-5 checks "HH anywhere → HH", "M, M, M → HH" need it); ``activations`` (V2-6 / TOD-62, shipped)
passes Σ aₜ·pointₜ / Σ aₜ over the output terms' activations aₜ (max firing strength per term): on the Ruspini risk
terms the upper system re-reads exactly those activations (L 0.8 + M 0.2 → 0.067 → L 0.8, M 0.2), where the centroid
(0.22) would read as M and every level would push a weak signal one step up. The supervisor confirms the choice.
"""
import os
from typing import Any, Dict, List, Optional

import yaml

import numpy as np

from core.fuzzy.table import V2_DIR, TableFIS, infer_interval

PASS_UP = ("centroid", "rescaled", "peaks", "activations")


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
        if self.pass_up not in PASS_UP:
            raise ValueError(f"hierarchy pass_up must be one of {' | '.join(PASS_UP)}, got {self.pass_up!r}")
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

    def evaluate(self, measured: Dict[str, Any], switches: Optional[Dict[str, Any]] = None,
                 deltas: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """
        :param measured: {input name: crisp value or None} — the ``input:`` variables
        :param switches: crisp switch variables (video: activ); a switched node without its switch gives no value
        :param deltas: ``corridor: it2`` — {input name: δ} of the measured inputs (missing = 0, an unmeasured error
                       is never invented); a node input fed by a lower node takes half its corridor width (on the
                       passed-up scale) as δ, around its passed-up value
        :return: {node: result or None}; a result carries value, term, fired, partial, missing (+ interval, width,
                 widened_by with the corridor)
        """
        switches, deltas = switches or {}, deltas or {}
        results: Dict[str, Optional[Dict[str, Any]]] = {}
        for name in self.order:
            node, values = self.nodes[name], dict(switches)
            node_deltas: Dict[str, float] = {}
            upstream_partial = False
            for var, source in node["inputs"].items():
                kind, _, ref = str(source).partition(":")
                if kind == "node":
                    result = results.get(ref)
                    values[var] = None if result is None else result["value_up"]
                    upstream_partial = upstream_partial or result is None or bool(result.get("partial"))
                    if result is not None and result.get("interval"):
                        low, high = (self._up(ref, v) for v in result["interval"])
                        node_deltas[var] = (high - low) / 2
                else:
                    values[var] = measured.get(ref)
                    node_deltas[var] = float(deltas.get(ref) or 0.0)
            system = self.systems[name]
            if system.switch_var is not None and values.get(system.switch_var) is None:
                results[name] = None                       # the crisp switch is unknown: no table to choose
                continue
            result = system.infer(values)
            if result is not None:
                unknown = [v for v, x in values.items() if x is None and v in node["inputs"]]
                result["partial"] = bool(result["partial"] or upstream_partial or unknown)
                result["unknown"] = unknown
                result["value_up"] = self._up(name, result["value"], result)
                if self.corridor == "it2":
                    result.update(infer_interval(system, values, node_deltas, result) or {})
            results[name] = result
        return results

    def _up(self, name: str, value: float, result: Optional[Dict[str, Any]] = None) -> float:
        return self.pass_value(self.systems[name], value, result)

    def pass_value(self, system: TableFIS, value: float, result: Optional[Dict[str, Any]] = None) -> float:
        """
        :param result: the system's ``infer`` result (``activations``: needed by ``pass_up: activations``)
        :return: the value of ``system``'s output an upper system reads (``pass_up``)
        """
        if self.pass_up == "centroid":
            return value
        if self.pass_up == "activations" and result is not None and result.get("activations"):
            points, acts = system.term_points(), result["activations"]
            total = sum(acts.values())
            if total > 0:
                return round(sum(a * points[t] for t, a in acts.items()) / total, 4)
        if self.pass_up == "rescaled":
            low, high = system.output_range()
            return round(min(1.0, max(0.0, (value - low) / (high - low))), 4)
        centroids, points = system.term_centroids(), system.term_points()       # peaks
        order = sorted(centroids, key=centroids.get)
        return round(float(np.interp(value, [centroids[t] for t in order], [points[t] for t in order])), 4)
