"""
T3 (TOD-75) sensor configurations and failures → ``reports/tests/T3/``::

    python -m tests.campaign.t3 [--seed 42] [--quick]

* **Not installed** — the T1 clean scenarios and every third semi-synthetic one in 7 configurations (full, no gas,
  no microphone, no camera, each sensor alone). Scored against the full expected level (what the location can miss
  without the sensor) and against the level the remaining sensors can show (``oracle`` on the reduced scenario).
  Policies absent_L and two_input_table (``config/fuzzy/v2/top.yaml`` ``missing_policy.not_installed``).
* **Failed** — every fault type of every sensor kind injected 10 s before the event (or at a random moment) into
  scenarios that have that sensor; the self-diagnostics run on the faulty raw signal (``detectors.py``). Policies
  absent_L and unknown_corridor (``missing_policy.failed``). Per fault type: detection time (first ``device_health``
  with a failing check, or the HFS marking the input failed), silent runs, missed threats (fire / gas / intruder),
  false HH.

Both top tables everywhere.
"""
import argparse
import copy
import logging
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np

from modules.hfs.v2.top import ORDER, TABLES, TopLevelV2, non_overestimating_cell
from tests.campaign import detectors, metrics, oracle
from tests.campaign.common import SCENARIOS, V2, out_dir, run_record, write_csv, write_json
from tests.campaign.runner import Harness
from tests.campaign.scenario import Scenario, load_set, value
from tests.campaign.streams import CAMERA_KINDS, GAS_KINDS, MIC_KINDS, events_of, gas_sensors

CONFIGS = {"full": ("camera", "gas", "mic"), "no_gas": ("camera", "mic"), "no_mic": ("camera", "gas"),
           "no_camera": ("gas", "mic"), "camera_only": ("camera",), "gas_only": ("gas",), "mic_only": ("mic",)}
CONFIG_UK = {"full": "повна (камера + газ + мікрофон)", "no_gas": "без газу", "no_mic": "без мікрофона",
             "no_camera": "без камери", "camera_only": "лише камера", "gas_only": "лише газ",
             "mic_only": "лише мікрофон"}
FAULTS = {"gas": GAS_KINDS, "camera": CAMERA_KINDS, "mic": MIC_KINDS, "graphene": ("dropout", "freeze", "stuck_max",
                                                                                      "noise")}
FAULT_UK = {"dropout": "немає даних", "freeze": "завмерлий показ", "zero": "постійний нуль", "spikes": "стрибки",
            "drift": "повільний дрейф", "noise": "сильний шум", "delay": "затримка 20 с",
            "stuck_max": "застряг на максимумі", "black": "чорний кадр / закритий об'єктив", "silence": "тиша",
            "clipping": "кліпінг"}
NODE = {"gas": "r1", "graphene": "r1", "camera": "r2", "mic": "r3"}
THREAT_TAGS = ("fire", "gas_leak", "intruder", "gas", "pm", "camera", "graphene")
SENSOR_UK = {"gas": "газ", "camera": "камера", "mic": "мікрофон", "graphene": "графеновий сенсор"}
FAULT_LEAD_S = 10.0       # a fault starts this long before the event (or at a random moment without one)


def variants(kind: str) -> Dict[str, Dict[str, Any]]:
    policies = ("absent_L", "two_input_table") if kind == "not_installed" else ("absent_L", "unknown_corridor")
    return {f"{t}/{p}": {"top_table": t, "missing_policy": {kind: p}} for t in TABLES for p in policies}


def reduced(s: Scenario, keep) -> Scenario:
    r = copy.deepcopy(s)
    r.location = {k: k in keep for k in ("camera", "gas", "mic")}
    if "gas" not in keep:
        r.gas = []
    graphene = any(g.get("driver") == "graphene" for g in s.gas)
    if not (graphene and "gas" in keep):          # a graphene board's level comes from its data-set label
        r.expected_level = oracle.expected(r)
    return r


def pool(quick: bool) -> List[Scenario]:
    clean = load_set(os.path.join(SCENARIOS, "clean"))
    semi = load_set(os.path.join(SCENARIOS, "semi"))[::3]
    items = clean + semi
    return items[::4] if quick else items


# --- not installed ----------------------------------------------------------------------------------------------------

def configurations(seed: int, quick: bool, record: Dict[str, Any], out: str) -> Dict[str, Any]:
    base = pool(quick)
    harness = Harness(variants=variants("not_installed"))
    rows, per = [], {}
    for name, keep in CONFIGS.items():
        results = []
        for i, s in enumerate(base):
            if not any(s.location.get(k) for k in keep):
                continue
            r = reduced(s, keep)
            if not any(r.location.values()):
                continue
            if r.location.get("gas") and not gas_sensors(r):
                continue
            detectable = r.expected_level if s.set != "clean" else _detectable(s, r)
            res = harness.run(r, seed + i, keep_steps=False)
            results.append({**res, "expected": s.expected_level, "expected_detectable": detectable,
                            "tags": s.tags})
        for key, label in (("expected", "full"), ("expected_detectable", "detectable")):
            scored = [{**r, "expected": r[key]} for r in results]
            for variant, v in metrics.all_scores(scored).items():
                rows.append({"configuration": name, "against": label, "variant": variant,
                             **{k: v[k] for k in ("n", "accuracy", "macro_f1", "missed_threats", "n_threats",
                                                  "false_alarms", "n_calm", "missed_hh", "delay_median_s")}})
        per[name] = results
        print(f"T3 configuration {name}: {len(results)} runs", flush=True)
    write_csv(os.path.join(out, "configurations.csv"), rows, record)
    same = all(r["predicted"][f"{t}/absent_L"] == r["predicted"][f"{t}/two_input_table"]
               for res in per.values() for r in res for t in TABLES)
    return {"rows": rows, "two_input_equals_absent": same}


def _detectable(full: Scenario, r: Scenario) -> str:
    """The clean set has hand labels for the full location; for a reduced one the requirement-level oracle, but
    never above the hand label"""
    o = oracle.expected(r)
    return min(o, full.expected_level, key=ORDER.index) if full.expected_level else o


def two_input_tables(out: str) -> str:
    """The non-overestimating approach with one input fixed at L, written out per configuration"""
    hierarchy = __import__("modules.hfs.v2.hierarchy", fromlist=["Hierarchy"]).Hierarchy(V2)
    t = TopLevelV2(hierarchy, V2, "non_overestimating")
    lines = ["# Двовходові таблиці (політика two_input_table)", "",
             "Зріз підходу без завищення небезпеки при відсутньому вході = L. Значення збігаються з політикою "
             "absent_L; таблиці виписано, щоб їх можна було показати на сторінці правил.", ""]
    names = {"r1": "R1 (повітря)", "r2": "R2 (відео)", "r3": "R3 (звук)"}
    for missing, (a, b) in (("r1", ("r2", "r3")), ("r2", ("r1", "r3")), ("r3", ("r1", "r2"))):
        lines += [f"## Без {names[missing]}: рядки {names[b]}, стовпці {names[a]}", "",
                  "| | " + " | ".join(ORDER) + " |", "| -- |" + " -- |" * len(ORDER)]
        for rb in ORDER:
            cells = []
            for ra in ORDER:
                terms = {missing: "L", a: ra, b: rb}
                cells.append(t.cell(terms["r1"], terms["r2"], terms["r3"]))
                assert cells[-1] == non_overestimating_cell(terms["r1"], terms["r2"], terms["r3"])
            lines.append(f"| **{rb}** | " + " | ".join(cells) + " |")
        lines.append("")
    lines.append("Без одного входу правило «усі три M → H» не може спрацювати: M + M дає M.")
    path = os.path.join(out, "two_input_tables.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


# --- failures -------------------------------------------------------------------------------------------------------

def _fault_target(s: Scenario, sensor: str) -> Optional[int]:
    """:return: the gas sensor index to break (the one with the highest share of C_cr), None if there is none"""
    sensors = gas_sensors(s)
    if sensor == "graphene":
        idx = [i for i, g in enumerate(sensors) if g.get("driver") == "graphene"]
        return idx[0] if idx else None
    best, best_i = -1.0, None
    for i, g in enumerate(sensors):
        if g.get("driver") == "graphene":
            continue
        sub = oracle.gas_table().get(g["gas"])
        peak = max(value(g.get("profile"), t) for t in np.arange(0, s.duration_s + 1, 5))
        share = sub.ratio(peak, g["unit"]) if sub else 0.0
        if share > best:
            best, best_i = share, i
    return best_i


def failures(seed: int, quick: bool, record: Dict[str, Any], out: str) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    base = pool(quick)
    graphene = [s for s in load_set(os.path.join(SCENARIOS, "semi")) if s.id.startswith("s_gr_")]
    harness = Harness(variants=variants("failed"))
    runs, per_kind = [], defaultdict(list)
    false_checks: Dict[str, List[bool]] = defaultdict(list)       # fault-free runs with a failing check
    for sensor, kinds in FAULTS.items():
        kind_of = "gas" if sensor == "graphene" else sensor
        candidates = graphene if sensor == "graphene" else [s for s in base if s.location.get(kind_of)
                                                            and (kind_of != "gas" or _fault_target(s, "gas")
                                                                 is not None)]
        n = min(len(candidates), 12 if quick else 40)
        for kind in kinds:
            chosen = [candidates[i] for i in sorted(rng.choice(len(candidates), size=n, replace=False))]
            for j, s in enumerate(chosen):
                f = copy.deepcopy(s)
                onset = max(5.0, float(s.event_start_s) - FAULT_LEAD_S) if s.event_start_s is not None else \
                    float(rng.uniform(20, 50))
                index = _fault_target(f, sensor) if kind_of == "gas" else 0
                f.faults = [{"sensor": kind_of, "index": index or 0, "kind": kind, "start": round(onset, 1)}]
                f.id = f"{s.id}__{sensor}_{kind}"
                health = detectors.events_for(f, f.id, np.random.default_rng(seed + 7919 * j))
                own = [(t, e) for t, e in events_of(f, f.id, np.random.default_rng(seed + j))
                       if e.type == "device_health"]
                res = harness.run(f, seed + j, keep_steps=True, extra_events=health)
                device = f"{f.id}-" + {"gas": f"gas-{index or 0}", "camera": "cam", "mic": "mic"}[kind_of]
                # the same sensor without the fault: checks it fails anyway are not a detection of the fault
                clean = copy.deepcopy(f)
                clean.faults = []
                normal = {c for t, e in detectors.events_for(clean, f.id, np.random.default_rng(seed + 7919 * j)) +
                          [(t, e) for t, e in events_of(clean, f.id, np.random.default_rng(seed + j))
                           if e.type == "device_health"]
                          if e.device_id == device for c in (e.payload.get("failing") or {})}
                false_checks[kind_of].append(bool(normal))
                checks = sorted({(t, c) for t, e in health + own if e.device_id == device and t >= onset
                                 for c in (e.payload.get("failing") or {}) if c not in normal})
                first_check = min((t for t, _ in checks), default=None)
                node = NODE[sensor]
                marked = next((st["t"] for st in res["steps"] if st["t"] >= onset and node in (st.get("failed") or [])),
                              None)
                detect = min([x for x in (first_check, marked) if x is not None], default=None)
                excluding = sorted({c for _, c in checks if c in EXCLUDING})
                row = {"sensor": sensor, "fault": kind, "id": s.id, "set": s.set, "expected": s.expected_level,
                       "onset_s": round(onset, 1), "event_start_s": s.event_start_s,
                       "detected_after_s": None if detect is None else round(detect - onset, 1),
                       "checks": ",".join(sorted({c for _, c in checks})), "excluded": bool(excluding),
                       "marked_failed_after_s": None if marked is None else round(marked - onset, 1),
                       "silent": detect is None, "threat": any(t in THREAT_TAGS for t in s.tags)
                       or s.expected_level in ("H", "HH")}
                for v in harness.tops:
                    row[f"{v}_level"] = res["predicted"][v]
                    corridors = [st.get(f"corridor_{v}") for st in res["steps"] if st.get(f"corridor_{v}")]
                    row[f"{v}_corridor_max"] = max((c[1] for c in corridors), default=None)
                    # a missed threat the corridor still showed as possible (its upper end at H or above)
                    row[f"{v}_missed_but_flagged"] = bool(
                        s.expected_level in ("H", "HH") and res["predicted"][v] not in ("H", "HH")
                        and (row[f"{v}_corridor_max"] or 0.0) >= 0.5)
                runs.append(row)
                per_kind[(sensor, kind)].append({**res, "expected": s.expected_level, "tags": s.tags})
        print(f"T3 failures {sensor}: {len(kinds)} fault types", flush=True)
    write_csv(os.path.join(out, "failure_runs.csv"), runs, record)
    rows = []
    for (sensor, kind), results in per_kind.items():
        mine = [r for r in runs if r["sensor"] == sensor and r["fault"] == kind]
        detected = [r["detected_after_s"] for r in mine if r["detected_after_s"] is not None]
        base_row = {"sensor": sensor, "fault": kind, "fault_uk": FAULT_UK.get(kind, kind), "runs": len(mine),
                    "silent": sum(r["silent"] for r in mine),
                    "detect_median_s": round(float(np.median(detected)), 1) if detected else None,
                    "detect_max_s": round(float(np.max(detected)), 1) if detected else None,
                    "excluded_share": round(sum(r["excluded"] for r in mine) / len(mine), 3) if mine else None,
                    "checks": ",".join(sorted({c for r in mine for c in r["checks"].split(",") if c}))}
        for variant, v in metrics.all_scores(results).items():
            false_hh = sum(r["expected"] in ("L", "M") and r["predicted"][variant] == "HH" for r in results)
            rows.append({**base_row, "variant": variant, "accuracy": v["accuracy"],
                         "missed_threats": v["missed_threats"], "n_threats": v["n_threats"],
                         "missed_but_flagged": sum(r[f"{variant}_missed_but_flagged"] for r in mine),
                         "false_alarms": v["false_alarms"], "false_hh": false_hh, "n_calm": v["n_calm"],
                         "delay_median_s": v["delay_median_s"]})
    write_csv(os.path.join(out, "failures.csv"), rows, record)
    self_test = [{"sensor": k, "runs": len(v), "with_check_without_fault": sum(v),
                  "share": round(sum(v) / len(v), 3) if v else None} for k, v in false_checks.items()]
    write_csv(os.path.join(out, "self_diagnostics_false.csv"), self_test, record)
    return {"runs": runs, "rows": rows, "self_test": self_test}


EXCLUDING = ("no_frames", "frozen_frame", "lens_covered", "stuck_silence", "wrong_sample_rate", "sensor_error",
             "flat_readings", "out_of_range", "no_signal", "open_failed")


def plots(out: str, conf: Dict[str, Any], fail: Dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in conf["rows"] if r["against"] == "full" and r["variant"] == "non_overestimating/absent_L"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    names = [r["configuration"] for r in rows]
    ax.bar(np.arange(len(rows)) - 0.2, [r["accuracy"] for r in rows], 0.4, label="точність", color="#3182bd")
    ax.bar(np.arange(len(rows)) + 0.2, [r["missed_threats"] / max(1, r["n_threats"]) for r in rows], 0.4,
           label="частка пропущених загроз", color="#e6550d")
    ax.set_xticks(range(len(rows)), [CONFIG_UK[n] for n in names], rotation=25, ha="right", fontsize=8)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.set_title("Конфігурації сенсорів (підхід без завищення небезпеки, відсутній вхід вважається низьким),\n"
                 "відносно повного очікуваного рівня", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "configurations.png"), dpi=140)
    plt.close(fig)
    summary = {}
    for r in fail["rows"]:
        if r["variant"] == "non_overestimating/absent_L":
            summary[f"{SENSOR_UK.get(r['sensor'], r['sensor'])}: {r['fault_uk']}"] = r
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = list(summary)
    det = [summary[k]["detect_median_s"] if summary[k]["detect_median_s"] is not None else np.nan for k in labels]
    silent = [summary[k]["silent"] / max(1, summary[k]["runs"]) for k in labels]
    y = np.arange(len(labels))
    ax.barh(y, np.nan_to_num(det, nan=0.0), color=["#bbbbbb" if s >= 0.99 else "#3182bd" for s in silent])
    for i, (d, s) in enumerate(zip(det, silent, strict=True)):
        ax.text((0 if np.isnan(d) else d) + 0.5, i, "не виявлено" if np.isnan(d) else
                (f"{d:g} с" + (f", тихих {s:.0%}" if s > 0 else "")), va="center", fontsize=7)
    ax.set_yticks(y, labels, fontsize=7)
    ax.set_xlabel("медіана часу виявлення, с")
    ax.set_title("Час виявлення збою за типом", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "detection_time.png"), dpi=140)
    plt.close(fig)


def run(seed: int, quick: bool = False) -> Dict[str, Any]:
    logging.disable(logging.CRITICAL)
    out = out_dir("T3")
    record = run_record("T3", seed)
    two_input_tables(out)
    conf = configurations(seed, quick, record, out)
    fail = failures(seed, quick, record, out)
    plots(out, conf, fail)
    result = {"record": record, "two_input_equals_absent": conf["two_input_equals_absent"],
              "configurations": conf["rows"], "failures": fail["rows"], "self_test": fail["self_test"]}
    write_json(os.path.join(out, "summary.json"), result)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary_md(result))
    logging.disable(logging.NOTSET)
    return result


def summary_md(r: Dict[str, Any]) -> str:
    rec = r["record"]
    lines = ["# T3 — конфігурації сенсорів і збої", "", f"seed {rec['seed']}, git {rec['git_commit']}, конфіг "
             f"{rec['config_hash']}.", "", "## Датчик не встановлено", "",
             f"Політика two_input_table дає ті самі рівні, що absent_L: "
             f"{'так, в усіх прогонах' if r['two_input_equals_absent'] else 'НІ — є розбіжності'}.", "",
             "| Конфігурація | Відносно | Варіант | n | Точність | Пропущені загрози | Хибні тривоги |",
             "| -- | -- | -- | -- | -- | -- | -- |"]
    for x in r["configurations"]:
        if x["variant"].endswith("absent_L"):
            lines.append(f"| {CONFIG_UK[x['configuration']]} | {x['against']} | {x['variant']} | {x['n']} | "
                         f"{x['accuracy']} | {x['missed_threats']} з {x['n_threats']} | {x['false_alarms']} з "
                         f"{x['n_calm']} |")
    lines += ["", "## Збої", "", "| Сенсор | Збій | Прогонів | Тихих | Виявлено (медіана), с | Перевірки | Варіант | "
              "Пропущені загрози | з них видно в коридорі | Хибні HH |",
              "| -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |"]
    for x in r["failures"]:
        if x["variant"].startswith("non_overestimating/"):
            lines.append(f"| {x['sensor']} | {x['fault_uk']} | {x['runs']} | {x['silent']} | {x['detect_median_s']} "
                         f"| {x['checks'] or '—'} | {x['variant']} | {x['missed_threats']} з {x['n_threats']} | "
                         f"{x['missed_but_flagged']} | {x['false_hh']} |")
    lines += ["", "Перевірки самодіагностики на справних сенсорах (ті самі сценарії без збою):", ""]
    for x in r["self_test"]:
        lines.append(f"* {x['sensor']}: {x['with_check_without_fault']} з {x['runs']} прогонів мали хоч одну "
                     "перевірку, що не пройшла")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    run(args.seed, args.quick)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
