"""V2-1 (TOD-57): rule-table fuzzy systems, OR inputs, crisp switch tables, centroid and the V2 hierarchy."""
import os

import pytest

from core.fuzzy.table import TableError, TableFIS, load_all, markdown_table
from modules.hfs.v2.hierarchy import Hierarchy

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(REPO, "config", "fuzzy", "v2")
COMMON = {"risk": {"universe": [0, 1], "terms": {"L": ["trap", 0, 0, 0, 0.333], "M": ["tri", 0, 0.333, 0.667],
                                                 "H": ["tri", 0.333, 0.667, 1], "HH": ["trap", 0.667, 1, 1, 1]}},
          "two": {"universe": [0, 1], "terms": {"lo": ["trap", 0, 0, 0, 1], "hi": ["trap", 0, 1, 1, 1]}}}


def r1():
    return TableFIS.load(os.path.join(V2, "r1.yaml"))


def test_table_expands_into_if_then_rules():
    rules = r1().rules()
    assert len(rules) == 16 and len({r["id"] for r in rules}) == 16
    assert rules[0]["text"] == "IF r_pm25 IS L AND (r_as OR r_ir) IS L THEN r1 IS L"
    assert rules[5]["text"] == "IF r_pm25 IS M AND (r_as OR r_ir) IS M THEN r1 IS H"
    assert [r["term"] for r in rules[12:]] == ["HH"] * 4
    assert "| r_pm25 \\ (r_as OR r_ir) | L | M | H | HH |" in markdown_table(r1())


def test_supervisor_r1_example():
    """Spec page (1 Dec 2026): R_AS 0.1, R_IR 0.05, R_PM2.5 0.25 → R1 ≈ 0.4 by hand. Exact value with the common
    terms of config/fuzzy/v2/common.yaml (evenly spaced triangles read from the spec figure): 0.4344."""
    result = r1().infer({"r_as": 0.1, "r_ir": 0.05, "r_pm25": 0.25})
    assert result["value"] == pytest.approx(0.4344, abs=1e-3) and abs(result["value"] - 0.4) < 0.05
    assert result["term"] == "M" and not result["partial"]
    fired = {f["id"]: (f["term"], f["strength"]) for f in result["fired"]}
    # (R_AS OR R_IR) = max(0.1, 0.05) = 0.1 → L 0.70, M 0.30; R_PM2.5 0.25 → L 0.25, M 0.75
    assert fired == {"M/L": ("M", pytest.approx(0.6997, abs=1e-3)), "M/M": ("H", pytest.approx(0.3003, abs=1e-3)),
                     "L/L": ("L", pytest.approx(0.2492, abs=1e-3)), "L/M": ("M", pytest.approx(0.2492, abs=1e-3))}


def test_or_input_takes_the_larger_degree_of_its_variables():
    fis = r1()
    a = fis.infer({"r_as": 0.8, "r_ir": 0.0, "r_pm25": 0.0})
    b = fis.infer({"r_as": 0.0, "r_ir": 0.8, "r_pm25": 0.0})
    assert a["value"] == b["value"] and a["degrees"]["r_as_or_ir"] == b["degrees"]["r_as_or_ir"]
    one = fis.infer({"r_as": 0.8, "r_pm25": 0.0})                     # the other gas type unknown: same result
    assert one["value"] == a["value"]
    critical = fis.infer({"r_as": 1.0, "r_ir": 0.0, "r_pm25": 0.0})   # a clean second gas type must not dilute it
    assert critical["term"] == "HH"


def test_centroid_of_known_shapes():
    every_m = {"name": "m", "inputs": [{"name": "x", "terms": "two"}, {"name": "y", "terms": "two"}],
               "output": {"name": "out", "terms": "risk"},
               "table": {"rows": "x", "cols": "y", "cells": [["M", "M"], ["M", "M"]]}}
    result = TableFIS(every_m, COMMON).infer({"x": 0.5, "y": 0.5})
    assert result["value"] == pytest.approx(0.333, abs=2e-3)       # a symmetric triangle: centroid at its peak
    worst = r1().infer({"r_as": 1.0, "r_ir": 1.0, "r_pm25": 1.0})
    assert worst["term"] == "HH" and worst["value"] == pytest.approx(0.889, abs=2e-3)   # centroid of the HH ramp
    calm = r1().infer({"r_as": 0.0, "r_ir": 0.0, "r_pm25": 0.0})
    assert calm["term"] == "L" and calm["value"] == pytest.approx(0.111, abs=2e-3)


def switched():
    table = {"rows": "x", "cols": "y"}
    return TableFIS({"name": "sw", "inputs": [{"name": "x", "terms": "two"}, {"name": "y", "terms": "two"}],
                     "output": {"name": "out", "terms": "risk"},
                     "switch": {"var": "activ", "tables": {
                         "true": {**table, "cells": [["L", "L"], ["M", "H"]]},
                         "false": {**table, "cells": [["L", "M"], ["H", "HH"]]}}}}, COMMON)


def test_crisp_switch_selects_the_table_and_marks_common_rules():
    fis = switched()
    on = fis.infer({"x": 1.0, "y": 1.0, "activ": True})
    off = fis.infer({"x": 1.0, "y": 1.0, "activ": False})
    assert on["term"] == "H" and off["term"] == "HH" and on["switch"] == {"activ": True}
    rules = fis.rules()                       # the one equal cell once (no switch condition) + 3 + 3
    assert len(rules) == 7 and [r["switch"] for r in rules] == [None] + ["true"] * 3 + ["false"] * 3
    assert rules[0]["common"] and rules[0]["text"] == "IF x IS lo AND y IS lo THEN out IS L"
    assert rules[1]["text"] == "IF activ IS true AND x IS lo AND y IS hi THEN out IS L"
    assert [r["common"] for r in fis.rules(True)] == [True, False, False, False]    # one table: every cell
    assert "**L**" in markdown_table(fis, True)
    with pytest.raises(TableError):
        fis.infer({"x": 1.0, "y": 1.0, "activ": "maybe"})


def test_malformed_tables_are_rejected():
    spec = {"name": "bad", "inputs": [{"name": "x", "terms": "two"}, {"name": "y", "terms": "two"}],
            "output": {"name": "out", "terms": "risk"}, "table": {"rows": "x", "cols": "y", "cells": [["L", "M"]]}}
    with pytest.raises(TableError, match="2 × 2"):
        TableFIS(spec, COMMON)
    spec["table"]["cells"] = [["L", "M"], ["H", "XX"]]
    with pytest.raises(TableError, match="XX"):
        TableFIS(spec, COMMON)
    spec["table"] = {"rows": "x", "cols": "z", "cells": [["L", "M"], ["H", "HH"]]}
    with pytest.raises(TableError, match="axis"):
        TableFIS(spec, COMMON)


def test_hierarchy_feeds_lower_outputs_upward_and_marks_partial(tmp_path):
    for name in ("common.yaml", "r1.yaml"):
        (tmp_path / name).write_text(open(os.path.join(V2, name), encoding="utf-8").read(), encoding="utf-8")
    lower = ("name: {n}\ninputs:\n  - {{name: c, terms: risk}}\n  - {{name: d, terms: risk}}\n"
             "output: {{name: {n}, terms: risk}}\ntable: {{rows: d, cols: c, cells: "
             "[[L, M, H, HH], [L, M, H, HH], [M, H, HH, HH], [M, H, HH, HH]]}}\n")
    for n in ("r_as", "r_ir", "r_pm25"):
        (tmp_path / f"{n}.yaml").write_text(lower.format(n=n), encoding="utf-8")
    hierarchy = {"corridor": "off", "nodes": {
        "r1": {"system": "r1.yaml", "inputs": {"r_as": "node:r_as", "r_ir": "node:r_ir", "r_pm25": "node:r_pm25"}},
        **{n: {"system": f"{n}.yaml", "inputs": {"c": f"input:{n}_c", "d": f"input:{n}_d"}}
           for n in ("r_as", "r_ir", "r_pm25")}}}
    h = Hierarchy(str(tmp_path), hierarchy)
    assert h.order.index("r1") == 3                                    # after the nodes it reads
    full = h.evaluate({"r_as_c": 1.0, "r_as_d": 0.0, "r_ir_c": 0.0, "r_ir_d": 0.0, "r_pm25_c": 0.0, "r_pm25_d": 0.0})
    # centroid (the spec): R_AS fully HH is 0.889 → read one level up as H 0.33 / HH 0.67 → R1 0.741 = H
    assert full["r_as"]["term"] == "HH" and full["r_as"]["value"] == pytest.approx(0.889, abs=2e-3)
    assert full["r1"]["term"] == "H" and full["r1"]["value"] == pytest.approx(0.741, abs=2e-3)
    assert not full["r1"]["partial"]
    rescaled = Hierarchy(str(tmp_path), {**hierarchy, "pass_up": "rescaled"})
    stretched = rescaled.evaluate({"r_as_c": 1.0, "r_as_d": 0.0, "r_ir_c": 0.0, "r_ir_d": 0.0, "r_pm25_c": 0.0,
                                   "r_pm25_d": 0.0})
    assert stretched["r_as"]["value_up"] == 1.0 and stretched["r1"]["term"] == "HH"     # HH stays HH
    offline = h.evaluate({"r_as_c": 1.0, "r_as_d": 0.0})              # irritant and particle sensors offline
    assert offline["r_ir"] is None and offline["r_pm25"] is None
    assert offline["r1"]["term"] == "H" and offline["r1"]["partial"]
    assert h.evaluate({})["r1"] is None                                 # nothing known anywhere
    with pytest.raises(ValueError, match="cycle"):
        Hierarchy(str(tmp_path), {"nodes": {"r1": {"system": "r1.yaml", "inputs": {"r_as": "node:r1"}}}})
    it2 = Hierarchy(str(tmp_path), {**hierarchy, "corridor": "it2"}).evaluate(
        {"r_as_c": 0.5, "r_as_d": 0.0, "r_ir_c": 0.0, "r_ir_d": 0.0, "r_pm25_c": 0.0, "r_pm25_d": 0.0},
        deltas={"r_as_c": 0.1})
    assert it2["r_as"]["width"] > 0 and it2["r1"]["width"] > 0                  # the corridor goes up
    lo, hi = it2["r1"]["interval"]
    assert lo <= it2["r1"]["value"] <= hi


def test_shipped_v2_config_loads_and_prints():
    from tools.print_rules import main, render

    systems = load_all(V2)
    assert "r1" in systems and "16 rules:" in render(systems["r1"])
    assert main(["r1", "--if-then"]) == 0
    h = Hierarchy(V2)
    assert h.order.index("r1") > h.order.index("r_ir") and h.systems["r_ir"].output_name == "r_ir"   # shared table
    assert h.systems["r_as"].rules()[0]["text"].endswith("THEN r_as IS L")
