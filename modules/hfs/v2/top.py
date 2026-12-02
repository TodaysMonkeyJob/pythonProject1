"""
V2-5 (TOD-61) top level of the V2 hierarchy: R1 (air), R2 (video), R3 (sound) → the overall threat R with the R1-style
table of ``config/fuzzy/v2/top.yaml`` (``top_table``: additive | conservative).

* ``chain`` (default, the proposal): R12 = T(R1, R2), R = T(R12, R3); every value goes up through the hierarchy's
  ``pass_up`` (``peaks``: a subsystem fully at a level is read as that level), so for subsystems at a level the
  additive table gives min(3, ΣL) whatever the order. Between the levels the defuzzify-and-reread of R12 makes the
  result depend a little on the order (up to ≈ 0.2 on random inputs, ``tests/test_v2_top.py``).
* ``joint``: one Mamdani system over the three risks whose 64 rules are derived from the same 16-rule table —
  cell(a, b, c) = T(T(a, b), c) on the levels, AND = min — exactly symmetric everywhere (R12 is then reported for
  the log only).

Missing subsystem (no data): its input is 0 ("no evidence of risk", as in V1) and R is ``partial``; none → None.
Kept on top (TOD-53): a gas at / above its C_crit (lower bound) makes R HH, ≥ LEL adds the explosion flag.

The decision record: R1, R2, R3 → R12 → R with values, terms, the fired rules of the top level and a Ukrainian
explanation (``chain_text``), carried by ``hfs_risk`` (logged in events.jsonl).
"""
import itertools
import os
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

from core.fuzzy.table import V2_DIR, TableFIS, infer_interval
from modules.hfs.v2.hierarchy import Hierarchy

TABLES = ("additive", "conservative")
COMPOSITIONS = ("chain", "joint")
NAMES_UK = {"r1": "повітря R1", "r2": "відео R2", "r3": "звук R3"}
TERM_UK = {"L": "низький", "M": "помірний", "H": "високий", "HH": "критичний"}
LEVEL = {"L": "low", "M": "medium", "H": "high", "HH": "critical"}      # the V1 level names downstream reads


def number_uk(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


class TopLevelV2:
    def __init__(self, hierarchy: Hierarchy, directory: str = V2_DIR, top_table: Optional[str] = None,
                 composition: Optional[str] = None):
        path = os.path.join(directory, "top.yaml")
        with open(path, encoding="utf-8") as f:
            spec = yaml.safe_load(f) or {}
        self.table_name = str(top_table or spec.get("top_table", "additive"))
        self.composition = str(composition or spec.get("top_composition", "chain"))
        if self.table_name not in TABLES:
            raise ValueError(f"top_table must be one of {TABLES}, got {self.table_name!r}")
        if self.composition not in COMPOSITIONS:
            raise ValueError(f"top_composition must be one of {COMPOSITIONS}, got {self.composition!r}")
        self.hierarchy, self.path = hierarchy, path
        self.fis = TableFIS.load(path, os.path.join(directory, "common.yaml"))
        self.terms: List[str] = list(self.fis.output.terms)
        table = self.fis.table_for(self.table_name)
        index = {t: i for i, t in enumerate(self.terms)}
        self._cell = {(a, b): table.cells[index[b]][index[a]] for a in self.terms for b in self.terms}
        self.hh_floor = self.fis.output_range()[1]          # R when HH fires alone (the safety floor of R)

    # --- the table ------------------------------------------------------------------------------------------------

    def pair(self, a: Optional[float], b: Optional[float]) -> Optional[Dict[str, Any]]:
        """:return: T(a, b) (``TableFIS.infer``; one input missing → 0 and partial); None when both are missing"""
        return self.fis.infer({"a": a, "b": b, "top_table": self.table_name})

    def joint(self, values: Dict[str, Optional[float]]) -> Optional[Dict[str, Any]]:
        """:return: the 64-rule system over r1, r2, r3 derived from the table (missing → 0); None when all missing"""
        known = {k: v for k, v in values.items() if v is not None}
        if not known:
            return None
        degrees = {k: self.fis.output.degrees(float(values.get(k) or 0.0)) for k in ("r1", "r2", "r3")}
        aggregated, fired = np.zeros_like(self.fis.grid), []
        for t1, t2, t3 in itertools.product(self.terms, repeat=3):
            strength = min(degrees["r1"][t1], degrees["r2"][t2], degrees["r3"][t3])
            if strength <= 0:
                continue
            term = self._cell[(self._cell[(t1, t2)], t3)]
            aggregated = np.maximum(aggregated, np.minimum(strength, self.fis._mf[term]))
            fired.append({"id": f"{t1}/{t2}/{t3}", "term": term, "strength": round(float(strength), 4),
                          "text": f"IF R1 IS {t1} AND R2 IS {t2} AND R3 IS {t3} THEN R IS {term}"})
        value = float((aggregated * self.fis.grid).sum() / aggregated.sum()) if aggregated.sum() > 0 else 0.0
        fired.sort(key=lambda f: -f["strength"])
        return {"value": round(value, 4), "term": self.fis.output.dominant(value), "fired": fired,
                "partial": len(known) < 3, "missing": [k for k in ("r1", "r2", "r3") if k not in known]}

    def _half(self, node: Optional[Dict[str, Any]], name: str) -> float:
        """:return: half the corridor of a subsystem on the passed-up scale (0 without a corridor)"""
        if not node or not node.get("interval"):
            return 0.0
        system = self.hierarchy.systems.get(name)
        if system is None:
            return 0.0
        low, high = (self.hierarchy.pass_value(system, v) for v in node["interval"])
        return (high - low) / 2

    def rules_count(self) -> int:
        return 16 if self.composition == "chain" else 64

    # --- the decision -----------------------------------------------------------------------------------------------

    def combine(self, nodes: Dict[str, Optional[Dict[str, Any]]], safety: Optional[Dict[str, Any]] = None
                ) -> Optional[Dict[str, Any]]:
        """
        :param nodes: {r1, r2, r3: hierarchy node result (value, term, value_up, partial …) or None}
        :param safety: the TOD-53 safety block of the location's gas (critical / explosive), or None
        :return: {r1, r2, r3, r12, r, term, level, partial, missing, fired, chain_text, safety_applied …} or None
        """
        up = {k: (None if nodes.get(k) is None else nodes[k]["value_up"]) for k in ("r1", "r2", "r3")}
        if all(v is None for v in up.values()):
            return None
        r12 = self.pair(up["r1"], up["r2"])
        r12_up = None if r12 is None else self.hierarchy.pass_value(self.fis, r12["value"], r12)
        if self.composition == "chain":
            r = self.pair(r12_up, up["r3"])
            fired = {"r12": r12["fired"] if r12 else [], "r": r["fired"]}
        else:
            r = self.joint(up)
            fired = {"r": r["fired"]}
        if self.hierarchy.corridor == "it2" and self.composition == "chain":           # V2-6 (TOD-62) extension
            half = {k: self._half(nodes.get(k), k) for k in ("r1", "r2", "r3")}
            c12 = None if r12 is None else infer_interval(
                self.fis, {"a": up["r1"], "b": up["r2"], "top_table": self.table_name},
                {"a": half["r1"], "b": half["r2"]}, r12)
            if c12:
                r12.update(c12)
            half12 = 0.0 if not c12 else (self.hierarchy.pass_value(self.fis, c12["interval"][1])
                                          - self.hierarchy.pass_value(self.fis, c12["interval"][0])) / 2
            r.update(infer_interval(self.fis, {"a": r12_up, "b": up["r3"], "top_table": self.table_name},
                                    {"a": half12, "b": half["r3"]}, r) or {})
        value, term = r["value"], r["term"]
        missing = [k for k in ("r1", "r2", "r3") if nodes.get(k) is None]
        out = {k: (None if nodes.get(k) is None else {"value": nodes[k]["value"], "term": nodes[k]["term"],
                                                      "value_up": nodes[k]["value_up"]}) for k in ("r1", "r2", "r3")}
        out.update(r12=None if r12 is None else {"value": r12["value"], "term": r12["term"], "value_up": r12_up,
                                                 **({"interval": r12["interval"]} if "interval" in r12 else {})},
                   r={"value": value, "term": term, **({"interval": r["interval"]} if "interval" in r else {})},
                   overall=value, term=term, interval=r.get("interval"),
                   partial=bool(missing) or any(bool((nodes.get(k) or {}).get("partial")) for k in ("r1", "r2", "r3")),
                   missing=missing, fired=fired, top_table=self.table_name, composition=self.composition,
                   safety=safety, explosive=bool(safety and safety.get("explosive")), safety_applied=False)
        if safety and safety.get("critical") and term != "HH":       # TOD-53: whatever the tables say
            out["safety_overruled"] = {"by": "top table", "before": {"value": value, "term": term}}
            out.update(overall=round(max(value, self.hh_floor), 4), term="HH", safety_applied=True)
            out["r"] = {"value": out["overall"], "term": "HH"}
        out["level"] = LEVEL[out["term"]]
        out["chain_text"] = self.explain(out)
        return out

    def explain(self, out: Dict[str, Any]) -> str:
        parts = []
        for k in ("r1", "r2", "r3"):
            node = out[k]
            parts.append(f"{NAMES_UK[k]} — " + ("немає даних" if node is None else
                                                  f"{TERM_UK[node['term']]} ({number_uk(node['value'])})"))
        text = "; ".join(parts)
        if out["composition"] == "chain" and out["r12"] is not None:
            text += f" → R12 = {TERM_UK[out['r12']['term']]} ({number_uk(out['r12']['value'])})"
        text += f" → загальна загроза R = {TERM_UK[out['term']]} ({number_uk(out['overall'])})"
        if out["safety_applied"]:
            text += f"; рівень піднято до критичного: {out['safety']['text']}"
        elif out.get("safety"):
            text += f"; {out['safety']['text']}"
        if out["missing"]:
            text += "; без даних: " + ", ".join(NAMES_UK[k] for k in out["missing"])
        return text
