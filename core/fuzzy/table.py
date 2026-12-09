"""
Rule-table fuzzy systems (V2-1 / TOD-57): a fuzzy inference system declared exactly as the supervisor writes it in
the article — rows are the terms of one input, columns the terms of the other, every cell is the output term.

A system (``config/fuzzy/v2/<name>.yaml``)::

    name: r1
    inputs:
      - {name: r_as_or_ir, or_of: [r_as, r_ir], terms: risk}   # OR input: the larger of the two values
      - {name: r_pm25, terms: risk}                             # terms: a set of common.yaml, or {term: [shape…]}
    output: {name: r1, terms: risk}
    table: {rows: r_pm25, cols: r_as_or_ir, cells: [[L, M, H, HH], …]}
    # three inputs: one 2-D table per term of the third input (``layers``), every cell one rule (top level: 64)
    table: {rows: r2, cols: r1, layers: r3, cells: {L: [[…], …], M: […], H: […], HH: […]}}
    # or two tables chosen by a crisp condition (not fuzzified):
    switch: {var: activ, tables: {"true": {rows: …, cols: …, cells: …}, "false": {…}}}
    # or alternative tables of one system chosen by configuration (``alternatives: true``: the variable is a setting,
    # not a rule condition; the rule base is the active table — the top level's supervisor | additive)

Inference — Mamdani as in the spec: AND = min, implication = min (each output term clipped at its rule's strength),
aggregation = max, centroid R = ∫ μ(y)·y dy / ∫ μ(y) dy on a fine grid. ``infer`` returns the crisp value, the
dominant output term (largest membership at the value), every fired rule with its strength and the input degrees;
``rules`` lists the table as IF–THEN rules for the article.

Common term sets (``config/fuzzy/v2/common.yaml``): every risk output shares L, M, H, HH on [0, 1].

OR input ("IF (R_AS OR R_IR) is …"): the crisp maximum of the member variables, then its term degrees. The per-term
reading μ_X = max(μ_X(R_AS), μ_X(R_IR)) was rejected: a clean second gas type (R_IR = 0 → μ_L = 1) then fires the
L column at full strength and drags R1 down — R_AS fully critical with clean irritants gave R1 = 0.5 (M) instead of
0.89 (HH). The supervisor's worked example is ≈ 0.43 either way (0.4344 crisp max, 0.4322 per term).
"""
import copy
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import yaml

from core.fuzzy.membership import evaluate, parse_term

V2_DIR = os.path.join("config", "fuzzy", "v2")
GRID_POINTS = 1001


class TableError(ValueError):
    pass


@dataclass
class TermSet:
    universe: List[float]
    terms: Dict[str, List[tuple]]                 # term → parsed parts

    @classmethod
    def from_spec(cls, spec: Dict[str, Any]) -> "TermSet":
        if "universe" not in spec or "terms" not in spec:
            raise TableError(f"a term set needs universe and terms: {spec}")
        return cls([float(v) for v in spec["universe"][:2]],
                   {str(t): parse_term(p) for t, p in spec["terms"].items()})

    def degrees(self, x: float) -> Dict[str, float]:
        x = min(self.universe[1], max(self.universe[0], float(x)))
        return {t: float(evaluate(p, x)) for t, p in self.terms.items()}

    def dominant(self, x: float) -> str:
        d = self.degrees(x)
        return max(d, key=d.get)


@dataclass
class Input:
    name: str
    terms: TermSet
    or_of: List[str] = field(default_factory=list)   # empty: the input is its own variable
    default: Optional[float] = None
    label: str = ""

    def degrees(self, values: Dict[str, Any]) -> Optional[Dict[str, float]]:
        """:return: term degrees of this input (OR input: of the largest known member value); None when unknown"""
        names = self.or_of or [self.name]
        known = [float(values[n]) for n in names if values.get(n) is not None]
        if not known and self.default is not None:
            known = [float(self.default)]
        if not known:
            return None
        return self.terms.degrees(max(known))


@dataclass
class Table:
    rows: str
    cols: str
    cells: List[List[str]]                        # the 2-D table (a 3-D table: its first layer)
    layers: Optional[str] = None                  # the third input of a 3-D table
    slices: Dict[str, List[List[str]]] = field(default_factory=dict)    # layer term → 2-D table

    @property
    def axes(self) -> List[str]:
        return [self.rows, self.cols] + ([self.layers] if self.layers else [])

    def layer(self, term: str) -> "Table":
        """:return: the 2-D table of one term of the third input (a 2-D table: itself)"""
        return Table(self.rows, self.cols, self.slices[term]) if self.layers else self

    def cell(self, terms: Dict[str, str], inputs: Dict[str, "Input"]) -> str:
        """:param terms: {axis: term} :return: the output term of that cell"""
        cells = self.slices[terms[self.layers]] if self.layers else self.cells
        return cells[list(inputs[self.rows].terms.terms).index(terms[self.rows])][
            list(inputs[self.cols].terms.terms).index(terms[self.cols])]


class TableFIS:
    """One fuzzy system defined by a rule table (or two tables switched by a crisp variable)."""

    def __init__(self, spec: Dict[str, Any], common: Optional[Dict[str, Any]] = None, source: str = ""):
        common = common or {}
        self.name, self.source = str(spec["name"]), source
        self.description = spec.get("description", "")

        def term_set(ref) -> TermSet:
            if isinstance(ref, str):
                if ref not in common:
                    raise TableError(f"{self.name}: unknown common term set {ref!r}")
                return TermSet.from_spec(common[ref])
            return TermSet.from_spec(ref)

        self.inputs: Dict[str, Input] = {}
        for i in spec["inputs"]:
            self.inputs[i["name"]] = Input(i["name"], term_set(i["terms"]), list(i.get("or_of") or []),
                                           i.get("default"), i.get("label", ""))
        out = spec["output"]
        self.output_name = out["name"]
        self.output = term_set(out["terms"])
        self.grid = np.linspace(self.output.universe[0], self.output.universe[1], GRID_POINTS)
        self._mf = {t: np.asarray(evaluate(p, self.grid), dtype=float) for t, p in self.output.terms.items()}
        if "switch" in spec:
            self.switch_var: Optional[str] = spec["switch"]["var"]
            self.tables = {str(k).lower(): self._table(v) for k, v in spec["switch"]["tables"].items()}
            self.alternatives = bool(spec["switch"].get("alternatives"))
            self.default = str(spec.get(self.switch_var, next(iter(self.tables)))).lower()
        else:
            self.alternatives, self.default = False, None
            self.switch_var = None
            self.tables = {"": self._table(spec["table"])}

    @classmethod
    def load(cls, path: str, common_path: Optional[str] = None) -> "TableFIS":
        with open(path, encoding="utf-8") as f:
            spec = yaml.safe_load(f)
        common_path = common_path or os.path.join(os.path.dirname(path), "common.yaml")
        common = {}
        if os.path.isfile(common_path):
            with open(common_path, encoding="utf-8") as f:
                common = yaml.safe_load(f) or {}
        return cls(spec, common, path)

    def instance(self, name: str) -> "TableFIS":
        """:return: the same system under another name (its output named ``name``): one table, several nodes — the
        three air-pollution systems R_AS, R_IR, R_PM2.5 share ``air_lower.yaml``"""
        if name == self.name:
            return self
        other = copy.copy(self)
        other.name = other.output_name = name
        return other

    def _table(self, spec: Dict[str, Any]) -> Table:
        layers = spec.get("layers")
        if layers:
            if layers not in self.inputs:
                raise TableError(f"{self.name}: table axis {layers!r} is not an input")
            raw = {str(k): v for k, v in (spec["cells"] or {}).items()}
            if set(raw) != set(self.inputs[layers].terms.terms):
                raise TableError(f"{self.name}: a 3-D table needs one layer per term of {layers}: "
                                 f"{list(self.inputs[layers].terms.terms)}, got {sorted(raw)}")
            slices = {t: [[str(c) for c in row] for row in raw[t]] for t in self.inputs[layers].terms.terms}
            table = Table(spec["rows"], spec["cols"], next(iter(slices.values())), layers, slices)
        else:
            table = Table(spec["rows"], spec["cols"], [[str(c) for c in row] for row in spec["cells"]])
        for axis in (table.rows, table.cols):
            if axis not in self.inputs:
                raise TableError(f"{self.name}: table axis {axis!r} is not an input")
        rows, cols = self.inputs[table.rows].terms.terms, self.inputs[table.cols].terms.terms
        for cells in (table.slices.values() if layers else [table.cells]):
            if len(cells) != len(rows) or any(len(r) != len(cols) for r in cells):
                raise TableError(f"{self.name}: table must be {len(rows)} × {len(cols)} "
                                 f"({table.rows} × {table.cols}), got {[len(r) for r in cells]}")
            bad = {c for r in cells for c in r} - set(self.output.terms)
            if bad:
                raise TableError(f"{self.name}: unknown output terms {sorted(bad)}")
        return table

    def _conditions(self, table: Table) -> List[str]:
        """:return: the axes in the order the rules name them (a 3-D table: the order of the inputs)"""
        return [n for n in self.inputs if n in table.axes] if table.layers else table.axes

    # --- structure ------------------------------------------------------------------------------------------------

    def output_range(self) -> tuple:
        """:return: the smallest and largest value centroid defuzzification can give: the centroids of the first and
        the last output term fired alone at full strength (for the thirds of common.yaml: 0.111 … 0.889)"""
        terms = list(self._mf)

        def centroid(mf):
            return float((mf * self.grid).sum() / mf.sum())
        return centroid(self._mf[terms[0]]), centroid(self._mf[terms[-1]])

    def term_centroids(self) -> Dict[str, float]:
        """:return: the value centroid defuzzification gives when one output term fires alone at full strength"""
        return {t: float((mf * self.grid).sum() / mf.sum()) for t, mf in self._mf.items()}

    def term_points(self) -> Dict[str, float]:
        """:return: the point each output term stands for: the universe ends for the first / last term, the middle
        of the core (μ = 1) for the others — L 0, M 0.333, H 0.667, HH 1 for the common risk terms"""
        terms, out = list(self._mf), {}
        for i, t in enumerate(terms):
            if i == 0:
                out[t] = float(self.output.universe[0])
            elif i == len(terms) - 1:
                out[t] = float(self.output.universe[1])
            else:
                core = self.grid[self._mf[t] >= self._mf[t].max() - 1e-9]
                out[t] = float((core.min() + core.max()) / 2)
        return out

    def table_for(self, switch: Any = None) -> Table:
        if self.switch_var is None:
            return self.tables[""]
        key = str(switch).lower()
        if key not in self.tables:
            raise TableError(f"{self.name}: {self.switch_var} = {switch!r}: no table (have {sorted(self.tables)})")
        return self.tables[key]

    def input_label(self, name: str) -> str:
        i = self.inputs[name]
        return f"({' OR '.join(i.or_of)})" if i.or_of else name

    def rules(self, switch: Any = None) -> List[Dict[str, Any]]:
        """
        :param switch: a switch value → every cell of that table (what ``infer`` evaluates); None → the rule base as
                       the spec counts it: a cell equal in every table once, as a common rule without the switch
                       condition (``common: True``), the others once per table (video: 8 + 8 + 8 = 24)
        :return: IF–THEN rules (row-major)
        """
        if self.alternatives and switch is None:          # the active table of the configuration
            switch = self.default
        if self.switch_var is None or switch is not None:
            key = None if self.switch_var is None else str(switch).lower()
            return [self._rule(key, t, common=self._common(t) if key is not None else None)
                    for t in self._cells(self.table_for(switch))]
        first = next(iter(self.tables.values()))
        out = [self._rule(None, t, common=True) for t in self._cells(first) if self._common(t)]
        for key, table in self.tables.items():
            out += [self._rule(key, t, common=False) for t in self._cells(table) if not self._common(t)]
        return out

    def _cells(self, table: Table) -> List[Dict[str, str]]:
        """:return: every cell as {axis: term}, row-major (a 3-D table: layer by layer)"""
        import itertools

        axes = ([table.layers] if table.layers else []) + [table.rows, table.cols]
        return [dict(zip(axes, combo, strict=True))
                for combo in itertools.product(*(list(self.inputs[a].terms.terms) for a in axes))]

    def _common(self, terms: Dict[str, str]) -> bool:
        return len({t.cell(terms, self.inputs) for t in self.tables.values()}) == 1

    def _text(self, table: Table, terms: Dict[str, str], cond: str = "") -> str:
        parts = [f"{self.input_label(a)} IS {terms[a]}" for a in self._conditions(table)]
        return f"IF {cond}{' AND '.join(parts)} THEN {self.output_name} IS {table.cell(terms, self.inputs)}"

    def _rule(self, key: Optional[str], terms: Dict[str, str], common: Optional[bool]) -> Dict[str, Any]:
        table = self.tables[""] if self.switch_var is None else self.tables[key or next(iter(self.tables))]
        term = table.cell(terms, self.inputs)
        cond = "" if key is None or self.switch_var is None or self.alternatives else f"{self.switch_var} IS {key} AND "
        ident = "/".join(terms[a] for a in self._conditions(table))
        rule = {"id": f"{self.name}:{'' if not cond else f'{self.switch_var}={key}:'}{ident}",
                "text": self._text(table, terms, cond), "term": term}
        if self.switch_var is not None and not self.alternatives:
            rule["switch"] = key
            rule["common"] = bool(common)
        return rule

    # --- inference ------------------------------------------------------------------------------------------------

    def infer(self, values: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        :param values: {variable: crisp value} (OR inputs read their member variables; the switch variable as a
                       crisp bool / string)
        :return: {value, term, fired [{id, text, term, strength}], degrees, partial, missing} or None when no
                 input of the table is known
        """
        table = self.table_for(values.get(self.switch_var, self.default) if self.switch_var else None)
        degrees, missing = {}, []
        for name in table.axes:
            d = self.inputs[name].degrees(values)
            if d is None:
                missing.append(name)
                d = self.inputs[name].degrees({**values, **{v: 0.0 for v in (self.inputs[name].or_of or [name])}})
            degrees[name] = d
        if len(missing) == len(table.axes):
            return None
        conditions = self._conditions(table)
        aggregated = np.zeros_like(self.grid)
        fired = []
        for terms in self._cells(table):
            strength = min(degrees[a][terms[a]] for a in table.axes)                     # AND = min
            if strength <= 0:
                continue
            term = table.cell(terms, self.inputs)
            aggregated = np.maximum(aggregated, np.minimum(strength, self._mf[term]))      # min / max
            fired.append({"id": "/".join(terms[a] for a in conditions), "term": term,
                          "strength": round(float(strength), 4), "text": self._text(table, terms)})
        if aggregated.sum() <= 0:
            value = float(self.output.universe[0])
        else:
            value = float((aggregated * self.grid).sum() / aggregated.sum())             # centroid
        fired.sort(key=lambda f: -f["strength"])
        activations = {t: 0.0 for t in self.output.terms}
        for f in fired:
            activations[f["term"]] = max(activations[f["term"]], f["strength"])
        return {"value": round(value, 4), "term": self.output.dominant(value), "fired": fired,
                "activations": {t: round(a, 4) for t, a in activations.items()},
                "degrees": {k: {t: round(v, 4) for t, v in d.items() if v > 0} for k, d in degrees.items()},
                "partial": bool(missing), "missing": missing,
                **({"switch": {self.switch_var: values.get(self.switch_var)}} if self.switch_var else {})}


def infer_interval(fis: "TableFIS", values: Dict[str, Any], deltas: Dict[str, float],
                   result: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """
    V2-6 (TOD-62) interval type-2 corridor of one rule-table system (the TOD-45 construction on a table): every input
    term becomes an IT2 set whose sloped edges move by ±δ of that input (``core.fuzzy.it2.term_interval``: UMF
    outwards, LMF inwards, shoulders on the universe edges fixed), a rule fires in [min of the LMFs, min of the UMFs],
    and Karnik–Mendel centre-of-sets type reduction over the centroids of the cells' output terms gives [c_l, c_r];
    the corridor is that spread around the type-1 centre-of-sets point c, placed on the Mamdani value y:
    [y − (c − c_l), y + (c_r − c)]. δ = 0 everywhere → the corridor is exactly the type-1 value.

    :param deltas: {variable: δ in its units}; an OR input takes the δ of its largest member
    :param result: the type-1 ``fis.infer(values)`` (computed when None)
    :return: {interval [y_l, y_r], width, widened_by [{variable, delta}]} or None when the system gives no value
    """
    from core.fuzzy.it2 import cos_interval, term_interval

    result = result if result is not None else fis.infer(values)
    if result is None:
        return None
    table = fis.table_for(values.get(fis.switch_var) if fis.switch_var else None)
    centroids = fis.term_centroids()
    per_input: Dict[str, Dict[str, tuple]] = {}
    used: Dict[str, float] = {}
    for name in table.axes:
        i = fis.inputs[name]
        members = i.or_of or [name]
        known = [(float(values[m]), m) for m in members if values.get(m) is not None]
        x, member = max(known) if known else (0.0, members[0])
        delta = abs(float(deltas.get(member, deltas.get(name, 0.0)) or 0.0))
        used[i.label or name] = delta
        low, high = i.terms.universe
        x = min(high, max(low, x))
        per_input[name] = {t: term_interval(p, x, delta, low, high) for t, p in i.terms.terms.items()}
    ys, lower, upper, point = [], [], [], []
    degrees = {name: fis.inputs[name].degrees(values) or fis.inputs[name].degrees({name: 0.0}) or {}
               for name in table.axes}
    for terms in fis._cells(table):
        lo = min(per_input[a][terms[a]][0] for a in table.axes)
        hi = min(per_input[a][terms[a]][1] for a in table.axes)
        if hi <= 0:
            continue
        ys.append(centroids[table.cell(terms, fis.inputs)])
        lower.append(lo)
        upper.append(hi)
        point.append(min(degrees[a].get(terms[a], 0.0) for a in table.axes))
    cos = cos_interval(ys, lower, upper) if ys else None
    centre = cos_interval(ys, point, point) if ys and sum(point) > 0 else None
    value = result["value"]
    if cos is None or centre is None:
        y_l = y_r = value
    else:            # the KM spread around the type-1 centre-of-sets point, placed on the Mamdani value
        y_l, y_r = value - max(0.0, centre[0] - cos[0]), value + max(0.0, cos[1] - centre[1])
    widened = sorted(({"variable": k, "delta": round(v, 4)} for k, v in used.items() if v > 0),
                     key=lambda w: -w["delta"])
    return {"interval": [round(y_l, 4), round(y_r, 4)], "width": round(y_r - y_l, 4), "widened_by": widened}


def load_all(directory: str = V2_DIR) -> Dict[str, TableFIS]:
    """:return: every system of a directory (common.yaml and hierarchy.yaml are not systems)"""
    out = {}
    for name in sorted(os.listdir(directory)):
        if name.endswith(".yaml") and name not in ("common.yaml", "hierarchy.yaml"):
            fis = TableFIS.load(os.path.join(directory, name))
            out[fis.name] = fis
    return out


def markdown_table(fis: TableFIS, switch: Any = None) -> str:
    """:return: the rule table as markdown, as it appears in the article (common cells in bold for switch tables)"""
    table = fis.table_for(switch)
    if table.layers:       # one table per term of the third input
        return "\n\n".join(f"{fis.input_label(table.layers)} IS {t}:\n\n"
                            + _markdown_2d(fis, table.layer(t), bold_common=False)
                            for t in fis.inputs[table.layers].terms.terms)
    return _markdown_2d(fis, table, bold_common=fis.switch_var is not None)


def _markdown_2d(fis: TableFIS, table: Table, bold_common: bool) -> str:
    row_terms = list(fis.inputs[table.rows].terms.terms)
    col_terms = list(fis.inputs[table.cols].terms.terms)
    lines = [f"| {fis.input_label(table.rows)} \\ {fis.input_label(table.cols)} | " + " | ".join(col_terms) + " |",
             "| -- |" + " -- |" * len(col_terms)]
    for r, rt in enumerate(row_terms):
        cells = []
        for c in range(len(col_terms)):
            term = table.cells[r][c]
            common = bold_common and len({t.cells[r][c] for t in fis.tables.values()}) == 1
            cells.append(f"**{term}**" if common else term)
        lines.append(f"| {rt} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def describe_terms(terms: TermSet) -> str:
    def text(parts: Sequence[tuple]) -> str:
        return " ∪ ".join(f"{shape}({', '.join(f'{p:g}' for p in params)})" for shape, params in parts)
    return "; ".join(f"{t}: {text(p)}" for t, p in terms.terms.items())
