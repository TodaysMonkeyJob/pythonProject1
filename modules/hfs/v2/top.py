"""
Top level of the V2 hierarchy: R1 (air), R2 (video), R3 (sound) → the overall threat R — one Mamdani system with three
inputs and 64 rules (``config/fuzzy/v2/top.yaml``): IF R1 IS A AND R2 IS B AND R3 IS C THEN R IS D, firing strength =
min of the three memberships, implication min, aggregation max, centroid.

``top_table``: ``non_overestimating`` (default, «підхід без завищення небезпеки» — the highest level; two inputs at
H or above → HH; all three M → H; any HH → HH) | ``additive`` («адитивний підхід»: the sum of the levels capped at
HH, kept for comparison: ``python -m tools.top_compare``).

Every subsystem goes in through the hierarchy's ``pass_up`` (``activations``: a subsystem fully at a level is read as
that level). Missing subsystem (no data): its input is 0 ("no evidence of risk") and R is ``partial``; none → None.
``missing_policy`` (TOD-72, T3) separates a sensor the location does not have (``not_installed``: absent_L |
two_input_table — the same values) from one that failed (``failed``: absent_L | unknown_corridor — the input is unknown
in [L, HH], R is the corridor [R_min, R_max] over it, the decision uses R_min and ``sensor_fault`` is raised).
Kept on top (TOD-53): a gas at / above its C_crit (lower bound) makes R HH, ≥ LEL adds the explosion flag.

The decision record: R1, R2, R3 → R with values, terms, the fired rules and a Ukrainian explanation (``chain_text``),
carried by ``hfs_risk`` (logged in events.jsonl).
"""
import os
from typing import Any, Dict, List, Optional, Sequence

import yaml

from core.fuzzy.table import V2_DIR, TableFIS, infer_interval
from modules.hfs.v2.hierarchy import Hierarchy

TABLES = ("non_overestimating", "additive")
LEGACY_TABLES = {"supervisor": "non_overestimating"}           # old config value, read silently
POLICIES = {"not_installed": ("absent_L", "two_input_table"), "failed": ("absent_L", "unknown_corridor")}
UNKNOWN_GRID = (0.0, 1 / 6, 1 / 3, 0.5, 2 / 3, 5 / 6, 1.0)     # an unknown input's values: term peaks + midpoints
INPUTS = ("r1", "r2", "r3")
NAMES_UK = {"r1": "повітря R1", "r2": "відео R2", "r3": "звук R3"}
TERM_UK = {"L": "низький", "M": "помірний", "H": "високий", "HH": "критичний"}
LEVEL = {"L": "low", "M": "medium", "H": "high", "HH": "critical"}      # the V1 level names downstream reads
ORDER = ("L", "M", "H", "HH")


def number_uk(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


def non_overestimating_cell(a: str, b: str, c: str) -> str:
    """Non-overestimating: the highest level; ≥ 2 inputs at H or above → HH; all three M → H; HH → HH"""
    levels = [ORDER.index(t) for t in (a, b, c)]
    if 3 in levels or sum(v >= 2 for v in levels) >= 2:
        return "HH"
    if levels == [1, 1, 1]:
        return "H"
    return ORDER[max(levels)]


def additive_cell(a: str, b: str, c: str) -> str:
    """The additive rule on the levels: L 0, M 1, H 2, HH 3 added and capped at HH"""
    return ORDER[min(3, sum(ORDER.index(t) for t in (a, b, c)))]


CELL_RULES = {"non_overestimating": non_overestimating_cell, "additive": additive_cell}


class TopLevelV2:
    def __init__(self, hierarchy: Hierarchy, directory: str = V2_DIR, top_table: Optional[str] = None,
                 missing_policy: Optional[Dict[str, str]] = None):
        path = os.path.join(directory, "top.yaml")
        with open(path, encoding="utf-8") as f:
            spec = yaml.safe_load(f) or {}
        name = str(top_table or spec.get("top_table", "non_overestimating"))
        self.table_name = LEGACY_TABLES.get(name, name)
        if self.table_name not in TABLES:
            raise ValueError(f"top_table must be one of {TABLES}, got {self.table_name!r}")
        self.missing_policy = {"not_installed": "absent_L", "failed": "absent_L",
                               **(spec.get("missing_policy") or {}), **(missing_policy or {})}
        for kind, allowed in POLICIES.items():
            if self.missing_policy[kind] not in allowed:
                raise ValueError(f"missing_policy.{kind} must be one of {allowed}, got {self.missing_policy[kind]!r}")
        self.hierarchy, self.path = hierarchy, path
        self.fis = TableFIS.load(path, os.path.join(directory, "common.yaml"))
        self.terms: List[str] = list(self.fis.output.terms)
        self.hh_floor = self.fis.output_range()[1]          # R when HH fires alone (the safety floor of R)

    def cell(self, r1: str, r2: str, r3: str) -> str:
        """:return: the output term of one rule of the active table"""
        return self.fis.table_for(self.table_name).cell({"r1": r1, "r2": r2, "r3": r3}, self.fis.inputs)

    def rules_count(self) -> int:
        return len(self.fis.rules(self.table_name))

    def infer(self, values: Dict[str, Optional[float]]) -> Optional[Dict[str, Any]]:
        """:param values: {r1, r2, r3: value on [0, 1] or None} :return: ``TableFIS.infer`` of the 64-rule system"""
        return self.fis.infer({**values, "top_table": self.table_name})

    def _half(self, node: Optional[Dict[str, Any]], name: str) -> float:
        """:return: half the corridor of a subsystem on the passed-up scale (0 without a corridor)"""
        if not node or not node.get("interval"):
            return 0.0
        system = self.hierarchy.systems.get(name)
        if system is None:
            return 0.0
        low, high = (self.hierarchy.pass_value(system, v) for v in node["interval"])
        return (high - low) / 2

    # --- the decision -----------------------------------------------------------------------------------------------

    def combine(self, nodes: Dict[str, Optional[Dict[str, Any]]], safety: Optional[Dict[str, Any]] = None,
                failed: Sequence[str] = ()) -> Optional[Dict[str, Any]]:
        """
        :param nodes: {r1, r2, r3: hierarchy node result (value, term, value_up, partial …) or None}
        :param safety: the TOD-53 safety block of the location's gas (critical / explosive), or None
        :param failed: inputs whose sensor exists but gives no data (``missing_policy.failed``); other missing inputs
                       are "not installed"
        :return: {r1, r2, r3, r, term, level, partial, missing, failed, fired, chain_text, safety_applied …} or None
        """
        up = {k: (None if nodes.get(k) is None else nodes[k]["value_up"]) for k in INPUTS}
        if all(v is None for v in up.values()):
            return None
        missing = [k for k in INPUTS if up[k] is None]
        failed = [k for k in missing if k in failed]
        if self.missing_policy["not_installed"] == "two_input_table":
            up.update({k: 0.0 for k in missing if k not in failed})     # the slice at L, written out
        corridor = None
        if failed and self.missing_policy["failed"] == "unknown_corridor":
            corridor = self._unknown(up, failed)
            up.update({k: 0.0 for k in failed})                        # R_min: R does not fall as an input grows
        r = self.infer(up)
        if self.hierarchy.corridor == "it2":
            r.update(infer_interval(self.fis, {**up, "top_table": self.table_name},
                                    {k: self._half(nodes.get(k), k) for k in INPUTS}, r) or {})
        value, term = r["value"], r["term"]
        if corridor is not None:
            value = corridor[0]
            term = self.fis.output.dominant(value)
        out = {k: (None if nodes.get(k) is None else {"value": nodes[k]["value"], "term": nodes[k]["term"],
                                                      "value_up": nodes[k]["value_up"]}) for k in INPUTS}
        out.update(r={"value": value, "term": term, **({"interval": r["interval"]} if "interval" in r else {})},
                   overall=value, term=term, interval=r.get("interval"),
                   partial=bool(missing) or any(bool((nodes.get(k) or {}).get("partial")) for k in INPUTS),
                   missing=missing, failed=failed, sensor_fault=bool(failed), fired={"r": r["fired"]},
                   top_table=self.table_name, missing_policy=dict(self.missing_policy),
                   **({"unknown_corridor": corridor} if corridor is not None else {}),
                   safety=safety, explosive=bool(safety and safety.get("explosive")), safety_applied=False)
        if safety and safety.get("critical") and term != "HH":       # TOD-53: whatever the table says
            out["safety_overruled"] = {"by": "top table", "before": {"value": value, "term": term}}
            out.update(overall=round(max(value, self.hh_floor), 4), term="HH", safety_applied=True)
            out["r"] = {"value": out["overall"], "term": "HH"}
        out["level"] = LEVEL[out["term"]]
        out["chain_text"] = self.explain(out)
        return out

    def _unknown(self, up: Dict[str, Optional[float]], failed: List[str]) -> List[float]:
        """:return: [R_min, R_max] over every value the failed inputs may take (the other inputs as they are)"""
        import itertools

        values = []
        for combo in itertools.product(UNKNOWN_GRID, repeat=len(failed)):
            r = self.infer({**up, **dict(zip(failed, combo, strict=True))})
            values.append(r["value"])
        return [round(min(values), 4), round(max(values), 4)]

    def explain(self, out: Dict[str, Any]) -> str:
        parts = []
        for k in INPUTS:
            node = out[k]
            parts.append(f"{NAMES_UK[k]} — " + ("немає даних" if node is None else
                                                  f"{TERM_UK[node['term']]} ({number_uk(node['value'])})"))
        text = "; ".join(parts) + f" → загальна загроза R = {TERM_UK[out['term']]} ({number_uk(out['overall'])})"
        if out["safety_applied"]:
            text += f"; рівень піднято до критичного: {out['safety']['text']}"
        elif out.get("safety"):
            text += f"; {out['safety']['text']}"
        absent = [k for k in out["missing"] if k not in out.get("failed", [])]
        if absent:
            text += "; без даних: " + ", ".join(NAMES_UK[k] for k in absent)
        if out.get("failed"):
            text += "; збій сенсора: " + ", ".join(NAMES_UK[k] for k in out["failed"])
            if out.get("unknown_corridor"):
                lo, hi = out["unknown_corridor"]
                text += f" — R може бути від {number_uk(lo)} до {number_uk(hi)}, рішення за нижньою межею"
        return text
