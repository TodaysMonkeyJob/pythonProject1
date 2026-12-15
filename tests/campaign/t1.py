"""
T1 (TOD-73) run: the four data sets through the harness → ``reports/tests/T1/``::

    python -m tests.campaign.t1 [--seed 42] [--quick]

* clean / semi-synthetic / public — per scenario: expected level, the highest and the sustained level of each top
  table, decision delay (``results_<set>.csv``); scores and confusion matrices per set and table (``scores.csv``,
  ``confusion.csv``, ``confusion_<set>.png``); breakdowns by group (``groups.csv``); the decision log of every step
  (``steps_<set>.jsonl.gz``: inputs, R1–R3, R of both tables, fired rules, safety flags, timings).
* edge cases — pass / fail of every case (``edge.csv``).
* Monte Carlo — level shares and R distribution (``montecarlo.json``, ``montecarlo_r.png``), monotonicity
  violations and jumps (``montecarlo_violations.csv``).
"""
import argparse
import gzip
import json
import logging
import math
import os
import time
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np
import yaml

from modules.hfs.v2.top import ORDER, TABLES
from tests.campaign import metrics
from tests.campaign import montecarlo as mc
from tests.campaign.common import SCENARIOS, out_dir, run_record, write_csv, write_json
from tests.campaign.runner import Harness, run_set
from tests.campaign.scenario import load_set

SETS = ("clean", "semi", "public")
NAMES_UK = {"clean": "чисті", "semi": "напівсинтетичні", "public": "публічні дані", "edge": "граничні"}


def ensure_sets(seed: int) -> None:
    from tests.campaign.sets import clean, edge, semi

    if not os.path.isdir(os.path.join(SCENARIOS, "clean")):
        clean.main()
    if not os.path.isdir(os.path.join(SCENARIOS, "semi")):
        semi.main(["--seed", str(seed)])
    if not os.path.isdir(os.path.join(SCENARIOS, "edge")):
        edge.main()


def group_of(r: Dict[str, Any]) -> str:
    if r["set"] == "public":
        return r.get("source") or "public"
    if r["set"] == "semi":
        return {"s_gr": "graphene", "s_ga": "gas", "s_bg": "background", "s_ca": "camera", "s_sn": "sound",
                "s_mi": "combined"}.get(r["id"][:4], "semi")
    tags = r.get("tags") or []
    return tags[0] if tags else "clean"


def group_rows(name: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by = defaultdict(list)
    for r in results:
        by[group_of(r)].append(r)
        for tag in r.get("tags") or []:
            if tag.startswith("curve_noise_"):
                by[f"graphene {tag}"].append(r)
    rows = []
    for group, items in sorted(by.items()):
        for t in TABLES:
            s = metrics.scores(items, t)
            ss = metrics.scores(items, t, "sustained")
            rows.append({"set": name, "group": group, "table": t, "n": s["n"], "accuracy": s["accuracy"],
                         "accuracy_sustained": ss["accuracy"], "missed_threats": s["missed_threats"],
                         "n_threats": s["n_threats"], "false_alarms": s["false_alarms"], "n_calm": s["n_calm"],
                         "above": s["above"], "below": s["below"], "delay_median_s": s["delay_median_s"]})
    return rows


def result_rows(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for r in results:
        row = {"id": r["id"], "set": r["set"], "group": group_of(r), "expected": r["expected"],
               "event_start_s": r["event_start_s"], "description_uk": r["description_uk"]}
        for t in TABLES:
            row[f"{t}_max"] = r["predicted"][t]
            row[f"{t}_sustained"] = r["sustained"][t]
            row[f"{t}_final"] = r["final"][t]
            row[f"{t}_peak_r"] = r["peak_r"][t]
            row[f"{t}_delay_s"] = r["delay_s"][t]
            row[f"{t}_changes"] = r["changes"][t]
        out.append(row)
    return out


def write_steps(path: str, results: List[Dict[str, Any]], record: Dict[str, Any]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(json.dumps({"record": record}, ensure_ascii=False) + "\n")
        for r in results:
            for step in r.get("steps", []):
                f.write(json.dumps({"id": r["id"], **step}, ensure_ascii=False, default=str) + "\n")


def run_edge(record: Dict[str, Any], seed: int) -> List[Dict[str, Any]]:
    folder = os.path.join(SCENARIOS, "edge")
    with open(os.path.join(folder, "_node_cases.yaml"), encoding="utf-8") as f:
        nodes = yaml.safe_load(f)["cases"]
    core = mc.Core()
    rows = []
    for case in nodes:
        x = {k: (float("nan") if v == "nan" else v) for k, v in case["inputs"].items()}
        rows.append(_check(case["id"], case["kind"], case["description_uk"], case["allowed"], case["decision"],
                           lambda x=x: _node_decision(core, x)))
    harness = Harness()
    for i, s in enumerate(load_set(folder)):
        allowed = next((t.split(":", 1)[1].split(",") for t in s.tags if t.startswith("allowed:")), [])
        kind = next((t for t in s.tags if t not in ("edge",) and not t.startswith("allowed:")), "pipeline")
        rows.append(_check(s.id, kind, s.description_uk, allowed, True,
                           lambda s=s, i=i: _pipe_decision(harness, s, seed + i)))
    return rows


def _node_decision(core: mc.Core, x: Dict[str, Any]) -> Dict[str, Any]:
    d = core.decide(x)["decisions"]["non_overestimating"]
    return {"r": None if d is None else d["overall"], "term": None if d is None else d["term"]}


def _pipe_decision(harness: Harness, s, seed: int) -> Dict[str, Any]:
    r = harness.run(s, seed, keep_steps=True)
    values = [st["r_non_overestimating"] for st in r["steps"] if st["r_non_overestimating"] is not None]
    bad = [v for v in values if not (isinstance(v, float) and 0.0 <= v <= 1.0 and not math.isnan(v))]
    return {"r": None if bad else (max(values) if values else None), "term": r["predicted"]["non_overestimating"],
            "bad_values": bad[:3]}


def _check(id_, kind, uk, allowed, decision, fn) -> Dict[str, Any]:
    row = {"id": id_, "kind": kind, "description_uk": uk, "allowed": ",".join(allowed)}
    try:
        out = fn()
    except Exception as e:  # an edge case that crashes the code is a finding, not a harness failure
        return {**row, "result": "error", "error": f"{type(e).__name__}: {e}"[:200], "passed": False}
    r, term = out["r"], out["term"]
    if not decision:
        ok = term is None
    else:
        valid = r is not None and not (isinstance(r, float) and math.isnan(r)) and 0.0 <= r <= 1.0 and term in ORDER
        ok = valid and (not allowed or term in allowed)
    return {**row, "result": term, "r": r, "passed": bool(ok), "error": "; ".join(map(str, out.get("bad_values", [])))}


def run(seed: int, quick: bool = False) -> Dict[str, Any]:
    logging.disable(logging.CRITICAL)          # the safety log lines of every critical step would flood the output
    began = time.time()
    record = run_record("T1", seed)
    out = out_dir("T1")
    ensure_sets(seed)
    summary: Dict[str, Any] = {"record": record, "sets": {}}
    all_scores, all_conf, all_groups = [], [], []
    harness = Harness()
    for name in SETS:
        scenarios = load_set(os.path.join(SCENARIOS, name))
        if quick:
            scenarios = scenarios[::5]
        results = run_set(scenarios, seed, harness=harness, keep_steps=True)
        write_csv(os.path.join(out, f"results_{name}.csv"), result_rows(results), record)
        write_steps(os.path.join(out, f"steps_{name}.jsonl.gz"), results, record)
        s_max, s_sus = metrics.all_scores(results), metrics.all_scores(results, "sustained")
        all_scores += [{**r, "level": "max"} for r in metrics.score_rows(name, s_max)]
        all_scores += [{**r, "level": "sustained"} for r in metrics.score_rows(name, s_sus)]
        all_conf += metrics.confusion_rows(name, s_max)
        all_groups += group_rows(name, results)
        metrics.plot_confusion(os.path.join(out, f"confusion_{name}.png"), s_max,
                               f"Набір «{NAMES_UK[name]}»: {len(results)} сценаріїв, найвищий рівень за сценарій")
        metrics.plot_confusion(os.path.join(out, f"confusion_{name}_sustained.png"), s_sus,
                               f"Набір «{NAMES_UK[name]}»: стійкий рівень (≥ 3 кроки поспіль)")
        summary["sets"][name] = {"n": len(results), "max": s_max, "sustained": s_sus,
                                 "expected": {lv: sum(r["expected"] == lv for r in results) for lv in ORDER},
                                 "decision_ms": _decision_ms(results)}
        print(f"T1 {name}: {len(results)} scenarios", flush=True)
    write_csv(os.path.join(out, "scores.csv"), all_scores, record)
    write_csv(os.path.join(out, "confusion.csv"), all_conf, record)
    write_csv(os.path.join(out, "groups.csv"), all_groups, record)
    edge = run_edge(record, seed)
    write_csv(os.path.join(out, "edge.csv"), edge, record)
    summary["edge"] = {"n": len(edge), "passed": sum(e["passed"] for e in edge),
                       "failed": [e["id"] for e in edge if not e["passed"]],
                       "errors": [e["id"] for e in edge if e["result"] == "error"]}
    print(f"T1 edge: {summary['edge']['passed']} / {len(edge)} passed", flush=True)
    n_u, n_r, n_m = (10_000, 5_000, 1_000) if quick else (100_000, 50_000, 10_000)
    result = mc.run(np.random.default_rng(seed), n_u, n_r, n_m)
    mcs = mc.summary(result)
    summary["montecarlo"] = mcs
    write_json(os.path.join(out, "montecarlo.json"), {"record": record, **mcs})
    write_csv(os.path.join(out, "montecarlo_violations.csv"),
              sorted(result["violations"], key=lambda v: v["delta_r"])[:500], record)
    write_csv(os.path.join(out, "montecarlo_jumps.csv"), result["jumps"][:500], record)
    write_csv(os.path.join(out, "montecarlo_sample.csv"), result["rows"][:2000], record)
    mc.plot(os.path.join(out, "montecarlo_r.png"), result)
    print(f"T1 Monte Carlo: {mcs['samples']} samples, {mcs['checked']} monotonicity checks", flush=True)
    summary["seconds"] = round(time.time() - began, 1)
    write_json(os.path.join(out, "summary.json"), summary)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary_md(summary))
    logging.disable(logging.NOTSET)
    return summary


def _decision_ms(results: List[Dict[str, Any]]) -> Dict[str, float]:
    keys = results[0]["ms_mean"].keys() if results else []
    return {k: round(float(np.mean([r["ms_mean"][k] for r in results])), 4) for k in keys}


def summary_md(s: Dict[str, Any]) -> str:
    rec = s["record"]
    lines = ["# T1 — харнес і набори даних", "", f"seed {rec['seed']}, git {rec['git_commit']}, конфіг "
             f"{rec['config_hash']}, {rec['date']}, {s['seconds']} с.", "",
             "| Набір | Сценаріїв | Таблиця | Точність (найвищий) | Точність (стійкий) | Пропущені загрози | "
             "Хибні тривоги | Затримка, медіана, с |", "| -- | -- | -- | -- | -- | -- | -- | -- |"]
    for name, v in s["sets"].items():
        for t in TABLES:
            a, b = v["max"][t], v["sustained"][t]
            lines.append(f"| {NAMES_UK[name]} | {v['n']} | {t} | {a['accuracy']} | {b['accuracy']} | "
                         f"{a['missed_threats']} з {a['n_threats']} | {a['false_alarms']} з {a['n_calm']} | "
                         f"{a['delay_median_s']} |")
    e = s["edge"]
    lines += ["", f"Граничні випадки: {e['passed']} з {e['n']} пройшли; не пройшли: {', '.join(e['failed']) or '—'}.",
              ""]
    m = s["montecarlo"]
    lines += [f"Монте-Карло: {m['samples']} зразків, {m['checked']} перевірок монотонності.", ""]
    for t in TABLES:
        mm = m[f"monotonic_{t}"]
        lines.append(f"* {t}: порушень монотонності {mm['violations']} (найбільше падіння R {mm['worst']}), "
                     f"стрибків > {mc.JUMP}: {mm['jumps']}; частка H/HH: рівномірний розподіл "
                     f"{m[f'uniform_{t}']['alarm_share']}, реалістичний {m[f'realistic_{t}']['alarm_share']}.")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quick", action="store_true", help="every 5th scenario, 15 000 Monte Carlo samples")
    args = ap.parse_args(argv)
    run(args.seed, args.quick)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
