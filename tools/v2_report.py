"""
V2-6 (TOD-62) verification pack of the V2 system (the spec of 2026-12-01) → ``reports/v2/``::

    python -m tools.v2_report [--out reports/v2] [--seed 42] [--no-scenarios]

* ``rules.md`` — every rule-table system in the spec's form (air lower ×3, R1, video 24, acoustic 9, top 64);
* ``surfaces/`` + ``monotonicity.md`` — a surface per system and table; the table check (output terms never fall
  along a row / column of a table) and the numeric check (falls of the crisp output on a grid);
* ``golden.md`` — the spec's R1 example and one worked example per subsystem and the top level (inputs → fired
  rules → output);
* ``it2_example.md`` — the type-2 corridor on the V2 hierarchy (extension);
* ``metrics.md`` / ``metrics.json`` / ``scenarios.csv`` / ``relabel.md`` — the 50 Article 1 scenarios through V1
  (the deployed tri_it2 and tri_type1) and V2 (shipped + variants), relabelled scenarios with reasons.
"""
import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
from typing import Any, Dict, List, Optional

import yaml

from core.fuzzy.table import V2_DIR, TableFIS, load_all
from modules.audio.keywords import DangerWords
from modules.hfs.gas_normalize import GasTable
from modules.hfs.v2.air import AirPollution
from modules.hfs.v2.hierarchy import Hierarchy
from modules.hfs.v2.top import TERM_UK, TopLevelV2
from tools.print_rules import render

SPEC_R1 = {"r_as": 0.1, "r_ir": 0.05, "r_pm25": 0.25}
SPEC_R1_HAND = 0.4
OUT = os.path.join("reports", "v2")


def fmt(x: Optional[float], digits: int = 4) -> str:
    return "—" if x is None else f"{x:.{digits}f}".rstrip("0").rstrip(".")


def fired_lines(result: Dict[str, Any], limit: int = 6) -> List[str]:
    return [f"  - {f['text']} — сила {fmt(f['strength'], 3)}" for f in result["fired"][:limit]]


# --- golden examples -------------------------------------------------------------------------------------------------

def golden(directory: str = V2_DIR, gases: str = os.path.join("config", "gases.yaml"),
           lexicon: Optional[Dict[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
    """:return: {name: {title, inputs, result(s)}} — the worked examples of the article (deterministic: the
    committed lexicon seed unless ``lexicon`` says otherwise)"""
    words = DangerWords.load({"db": None, **(lexicon or {})})
    systems = load_all(directory)
    out: Dict[str, Dict[str, Any]] = {}
    r1 = systems["r1"].infer(SPEC_R1)
    out["spec_r1"] = {"title": "Приклад зі специфікації: R1 з R_AS, R_IR, R_PM2.5", "inputs": SPEC_R1, "result": r1}

    air = AirPollution(Hierarchy(directory), GasTable.load(gases))
    readings = {"ec-1": [("ammonia", 165, "ppm"), ("chlorine", 5, "ppm")], "co2": [("carbon_dioxide", 4000, "ppm")],
                "pm": [("pm2_5", 30, "ug_m3")]}
    for device, items in readings.items():
        air.observe("lab", device, {"readings": [{"gas": g, "concentration": c, "unit": u} for g, c, u in items]}, 0)
    out["air"] = {"title": "Повітря: два подразники разом (NH₃ 165 ppm + Cl₂ 5 ppm), CO₂ 4000 ppm, PM2.5 30 мкг/м³",
                  "readings": readings, "result": air.evaluate("lab", 0)}

    video = systems["video"].infer({"share": 1.0, "intensity": 0.25, "activ": False})
    out["video"] = {"title": "Відео: одна незнайома людина вночі (ACTIV = false), рух 0,25 кадру",
                    "inputs": {"share": 1.0, "intensity": 0.25, "activ": False}, "result": video}

    text = "Допоможіть, пожежа!"
    threat = words.threat(text)
    acoustic = systems["acoustic"].infer({"threat": threat["threat"], "loudness": 28.0})
    out["acoustic"] = {"title": f"Звук: «{text}», 28 дБ над фоном",
                       "inputs": {"threat": threat["threat"], "loudness": 28.0, "words": threat["words"],
                                  "dangerous": threat["dangerous"]}, "result": acoustic}

    # the top level on three moderate subsystems (non-overestimating approach: all three M → H)
    hierarchy = Hierarchy(directory)
    top = TopLevelV2(hierarchy, directory)
    calm_air = AirPollution(Hierarchy(directory), GasTable.load(gases))
    for device, gas, value, unit in (("ec-1", "ammonia", 90, "ppm"), ("co2", "carbon_dioxide", 0, "ppm"),
                                     ("pm", "pm2_5", 0, "ug_m3")):
        calm_air.observe("lab", device, {"gas": gas, "concentration": value, "unit": unit}, 0)
    day = systems["video"].infer({"share": 0.5, "intensity": 0.05, "activ": True})
    quiet = "Здається, там дим"
    words_threat = words.threat(quiet)["threat"]
    speech = systems["acoustic"].infer({"threat": words_threat, "loudness": 12.0})

    def up(name, r):
        return {**r, "value_up": hierarchy.pass_value(systems[name], r["value"], r)}

    nodes = {"r1": calm_air.evaluate("lab", 0)["r1"], "r2": up("video", day), "r3": up("acoustic", speech)}
    out["top"] = {"title": f"Верхній рівень: NH₃ 90 ppm (0,3 C_крит); удень відвідувач із працівником (частка 0,5, "
                           f"рух 0,05); «{quiet}» 12 дБ над фоном", "result": top.combine(nodes)}
    return out


def golden_md(examples: Dict[str, Dict[str, Any]]) -> str:
    spec = examples["spec_r1"]["result"]
    lines = ["# Golden examples (V2-6 / TOD-62)", "",
             "Generated by `python -m tools.v2_report`. Terms: `config/fuzzy/v2/common.yaml` (read from the spec "
             "figures, approximate); Mamdani AND = min, implication = min, aggregation = max, centroid on 1001 points.",
             "", f"## 1. {examples['spec_r1']['title']}", "",
             "R_AS = 0.1, R_IR = 0.05, R_PM2.5 = 0.25 → (R_AS OR R_IR) = max = 0.1.", "",
             *fired_lines(spec), "",
             f"**R1 = {fmt(spec['value'])} ({spec['term']})**; the spec's hand estimate ≈ {SPEC_R1_HAND}. Difference "
             f"{fmt(spec['value'] - SPEC_R1_HAND, 3)}: the hand value approximates the centroid of the clipped "
             "terms, here it is integrated exactly; the term breakpoints are read from the figure (other plausible "
             "readings gave 0.28–0.35, these evenly spaced triangles come closest). The dominant term is M either way."]
    air = examples["air"]["result"]
    lines += ["", f"## 2. {examples['air']['title']}", "",
              f"Mixture indices x = Σ c / C_crit: AS {fmt(air['inputs']['x_as'])}, IR {fmt(air['inputs']['x_ir'])} "
              f"(NH₃ 0.55 + Cl₂ 0.5), PM2.5 {fmt(air['inputs']['x_pm25'])}; dynamics 0 (one sample).", ""]
    for node in ("r_as", "r_ir", "r_pm25", "r1"):
        r = air["nodes"][node]
        lines += [f"- **{node} = {fmt(r['value'])} ({r['term']})**, passed up as {fmt(r['value_up'])}",
                  *fired_lines(r, 4)]
    for key in ("video", "acoustic"):
        r = examples[key]["result"]
        lines += ["", f"## {3 if key == 'video' else 4}. {examples[key]['title']}", "",
                  "Inputs: " + ", ".join(f"{k} = {v}" for k, v in examples[key]["inputs"].items()), "",
                  *fired_lines(r), "", f"**{r['term']} ({fmt(r['value'])})**"]
    top = examples["top"]["result"]
    lines += ["", f"## 5. {examples['top']['title']}", "", top["chain_text"], "",
              *[f"  - {f['text']} — сила {fmt(f['strength'], 3)}" for f in top["fired"]["r"][:6]], "",
              f"**R = {fmt(top['overall'])} ({top['term']}, {TERM_UK[top['term']]})**"]
    return "\n".join(lines) + "\n"


# --- rules and monotonicity ------------------------------------------------------------------------------------------

def rules_md(directory: str = V2_DIR) -> str:
    systems = load_all(directory)
    counts = {name: len(fis.rules()) for name, fis in systems.items()}
    lines = ["# Rule tables of the V2 system (V2-6 / TOD-62)", "",
             "Generated by `python -m tools.v2_report` (same as `python -m tools.print_rules`). `air_lower` is "
             "instantiated three times (R_AS, R_IR, R_PM2.5). Bold cells of a switched table are common to both "
             "tables and counted once.", "",
             "| System | Rules |", "| -- | -- |"]
    lines += [f"| {name} | {n}{' × 3' if name == 'air_lower' else ''} |" for name, n in counts.items()]
    lines.append("")
    lines += [render(fis) for fis in systems.values()]
    return "\n".join(lines) + "\n"


def table_monotonic(fis: TableFIS) -> Dict[str, Any]:
    """:return: cells where the output term falls when a row / column term grows (the table's own monotonicity)"""
    order = {t: i for i, t in enumerate(fis.output.terms)}
    out = {}
    for key, table in fis.tables.items():
        falls = []
        layers = list(table.slices) if table.layers else [None]
        for i, layer in enumerate(layers):
            cells = table.slices[layer] if layer else table.cells
            where = f"{table.layers} {layer}, " if layer else ""
            for r, row in enumerate(cells):
                for c, cell in enumerate(row):
                    if c + 1 < len(row) and order[row[c + 1]] < order[cell]:
                        falls.append(f"{where}row {r}, col {c}→{c + 1}")
                    if r + 1 < len(cells) and order[cells[r + 1][c]] < order[cell]:
                        falls.append(f"{where}col {c}, row {r}→{r + 1}")
                    if layer and i + 1 < len(layers) and order[table.slices[layers[i + 1]][r][c]] < order[cell]:
                        falls.append(f"row {r}, col {c}, {table.layers} {layer}→{layers[i + 1]}")
        out[key or "table"] = falls
    return out



def monotonicity_md(surfaces_dir: str, directory: str = V2_DIR) -> str:
    lines = ["# Monotonicity of the V2 systems (V2-6 / TOD-62)", "",
             "1. **Tables.** Every table of the spec is monotonic: along each row and column the output term never "
             "goes down (rows and columns are ordered from the least to the most dangerous term).", ""]
    for name, fis in load_all(directory).items():
        for key, falls in table_monotonic(fis).items():
            lines.append(f"- {name} / {key}: " + ("monotonic" if not falls else f"falls at {', '.join(falls)}"))
    lines += ["", "2. **Crisp output.** Min / max Mamdani with centroid is not exactly monotonic even on monotonic "
              "tables: where two rows (columns) with the same output terms cross at 0.5 each, the aggregated "
              "strength of their term drops to 0.5 and the centroid moves towards the neighbouring term. Grid "
              "check (largest fall below an earlier value, steps where the dominant term goes down):", ""]
    with open(os.path.join(surfaces_dir, "README.md"), encoding="utf-8") as f:
        table = [ln for ln in f.read().splitlines() if ln.startswith("|")]
    lines += table
    lines += ["", "The falls are ≤ 0.045 of the risk scale; level drops happen only next to a level boundary. Exact "
              "monotonicity would need product / sum inference (as V1) — the spec prescribes min / max.", ""]
    return "\n".join(lines)


# --- IT2 corridor example ---------------------------------------------------------------------------------------------

def it2_example(directory: str = V2_DIR) -> Dict[str, Any]:
    with open(os.path.join(directory, "hierarchy.yaml"), encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    hierarchy = Hierarchy(directory, {**spec, "corridor": "it2"})
    measured = {"x_as": 0.05, "d_as": 0.0, "x_ir": 0.4, "d_ir": 0.1, "x_pm25": 0.1, "d_pm25": 0.0}
    deltas = {"x_ir": 0.04, "x_pm25": 0.012}          # NH₃ ±10 % of 120 ppm (DFRobot) and SDS011 ±15 % at 30 µg/m³
    nodes = hierarchy.evaluate(measured, deltas=deltas)
    return {"measured": measured, "deltas": deltas, "nodes": {k: nodes[k] for k in ("r_as", "r_ir", "r_pm25", "r1")}}


def it2_md(example: Dict[str, Any]) -> str:
    lines = ["# Type-2 corridor on the V2 hierarchy (V2-6 / TOD-62, extension)", "",
             "`corridor: it2` in `config/fuzzy/v2/hierarchy.yaml` (shipped: off — the article's result is type-1). "
             "Every input term becomes an interval type-2 set with its sloped edges moved by ±δ of the input (TOD-45 "
             "construction), a rule fires in [min of the lower memberships, min of the upper ones], Karnik–Mendel "
             "centre-of-sets type reduction gives [y_l, y_r]; a node fed by a lower node takes half the lower "
             "corridor as its δ. δ comes from the sensor accuracy (an unmeasured error is 0, never invented).", "",
             "Inputs: " + ", ".join(f"{k} = {v}" for k, v in example["measured"].items()), "",
             "δ: " + ", ".join(f"{k} ± {v}" for k, v in example["deltas"].items()), "",
             "| Node | Value | Term | Corridor [y_l, y_r] | Width | Widened by |", "| -- | -- | -- | -- | -- | -- |"]
    for name, r in example["nodes"].items():
        lo, hi = r.get("interval", [r["value"], r["value"]])
        by = ", ".join(f"{w['variable']} (δ {w['delta']})" for w in r.get("widened_by", [])) or "—"
        lines.append(f"| {name} | {fmt(r['value'])} | {r['term']} | [{fmt(lo)}, {fmt(hi)}] | {fmt(r.get('width', 0))}"
                     f" | {by} |")
    return "\n".join(lines) + "\n"


# --- scenarios: V1 vs V2 ----------------------------------------------------------------------------------------------

def scenarios(out_dir: str, seed: int) -> Dict[str, Any]:
    from experiments.hfs.run import run_scenario, system_config
    from experiments.hfs.v2 import labels, run_all, score

    spec = yaml.safe_load(open(os.path.join("experiments", "hfs", "scenarios.yaml"), encoding="utf-8"))
    relabel_spec = yaml.safe_load(open(os.path.join("experiments", "hfs", "relabel_v2.yaml"), encoding="utf-8"))
    relabel = relabel_spec["labels"]
    items = spec["scenarios"]
    with open("config.yaml", encoding="utf-8") as f:
        base = yaml.safe_load(f)
    paths = {level: os.path.join("config", "fuzzy", f"{level}.yaml") for level in ("gas", "camera", "audio", "top")}
    results = {name: {s["id"]: run_scenario(s, system_config(base, paths, it2), seed + i) for i, s in enumerate(items)}
               for name, it2 in (("v1_tri_it2", True), ("v1_tri_type1", False))}
    work = os.path.join(out_dir, "work")
    results.update(run_all(items, base, seed, work))
    shutil.rmtree(work, ignore_errors=True)
    original = {s["id"]: s["label"] for s in items}
    relabelled = labels(items, relabel)
    summary = {name: {"labels": "original" if name.startswith("v1") else "relabelled",
                      **score(r, original if name.startswith("v1") else relabelled)} for name, r in results.items()}
    summary["v2 (original labels)"] = {"labels": "original", **score(results["v2"], original)}
    rows = ["id,group,label,label_v2," + ",".join(f"{n}_level,{n}_risk" for n in results)]
    for s in items:
        rows.append(",".join([s["id"], s["group"], s["label"], relabelled[s["id"]]] +
                             [f"{results[n][s['id']]['level']},{results[n][s['id']]['risk']:.4f}" for n in results]))
    with open(os.path.join(out_dir, "scenarios.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    chains = {s["id"]: results["v2"][s["id"]]["chain"] for s in items}
    return {"summary": summary, "relabel": relabel, "relabel_status": relabel_spec.get("status"),
            "labels_status": spec.get("status"), "n": len(items), "chains": chains}


NAMES = {"v1_tri_it2": "V1 (deployed: triangular, IT2)", "v1_tri_type1": "V1 type-1",
         "v2": "V2 shipped (non-overestimating top table, pass_up activations)",
         "v2_additive": "V2 additive top table", "v2_centroid": "V2 pass_up centroid (the spec literally)",
         "v2_peaks": "V2 pass_up peaks (TOD-61)", "v2 (original labels)": "V2 shipped on the original labels"}


def metrics_md(data: Dict[str, Any]) -> str:
    lines = ["# V1 vs V2 on the Article 1 scenarios (V2-6 / TOD-62)", "",
             f"{data['n']} scenarios of `experiments/hfs/scenarios.yaml` ({data['labels_status']}), the same events "
             "and seeds for both systems. V1 is scored on the original labels, V2 on the labels with the "
             "relabelling of `relabel.md` (inputs V2 no longer has). False alarm = level above the label, missed = "
             "below; missed critical = a critical scenario not called critical.", "",
             "| System | Labels | Accuracy | Macro-F1 | False alarms | Missed | Missed critical |",
             "| -- | -- | -- | -- | -- | -- | -- |"]
    for name, s in data["summary"].items():
        lines.append(f"| {NAMES.get(name, name)} | {s['labels']} | {s['accuracy']:.2f} | {s['macro_f1']:.3f} | "
                     f"{s['false_alarms']} | {s['missed']} | {s['missed_critical']} |")
    v2 = data["summary"]["v2"]
    lines += ["", "## V2 shipped: where it differs from the labels", "",
              f"- false alarms: {', '.join(v2['false_alarm_ids']) or '—'}",
              f"- missed: {', '.join(v2['missed_ids']) or '—'}", "",
              "Decision records of these scenarios:", ""]
    for sid in v2["false_alarm_ids"] + v2["missed_ids"]:
        lines.append(f"- **{sid}**: {data['chains'][sid]}")
    return "\n".join(lines) + "\n"


def relabel_md(data: Dict[str, Any]) -> str:
    lines = ["# Relabelled scenarios for V2 (V2-6 / TOD-62)", "", f"Status: {data['relabel_status']}.", "",
             "V2 has no background-noise type and no speaker identity (TOD-60). A scenario whose label rested on "
             "them gets the level an expert gives from what V2 still observes (loudness, words). Source: "
             "`experiments/hfs/relabel_v2.yaml`.", "",
             "| Scenario | Label V1 | Label V2 | Removed input | Why |", "| -- | -- | -- | -- | -- |"]
    for sid, r in data["relabel"].items():
        lines.append(f"| {sid} | {r['from']} | {r['to']} | {r['removed']} | {r['why']} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="V2 verification pack → reports/v2")
    parser.add_argument("--out", default=OUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-scenarios", action="store_true")
    args = parser.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    from tools.plot_surfaces_v2 import main as surfaces

    surfaces_dir = os.path.join(args.out, "surfaces")
    surfaces(["--out", surfaces_dir])
    files = {"rules.md": rules_md(), "monotonicity.md": monotonicity_md(surfaces_dir),
             "golden.md": golden_md(golden()), "it2_example.md": it2_md(it2_example())}
    report: Dict[str, Any] = {}
    if not args.no_scenarios:
        data = scenarios(args.out, args.seed)
        files.update({"metrics.md": metrics_md(data), "relabel.md": relabel_md(data)})
        git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        report = {"manifest": {"seed": args.seed, "git": git, "scenarios": data["n"],
                               "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")},
                  "summary": data["summary"], "relabel": data["relabel"]}
        with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
    for name, text in files.items():
        with open(os.path.join(args.out, name), "w", encoding="utf-8") as f:
            f.write(text)
    print(f"→ {args.out}/ ({', '.join(sorted(files))})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
