"""
The two approaches of the top level compared: the non-overestimating approach (default) and the additive one
(``config/fuzzy/v2/top.yaml``, ``top_table``) — one Mamdani system R(R1, R2, R3) with 64 rules each.

    python -m tools.top_compare [--out reports/v2/top_compare] [--points 51] [--figure-points 401] [--no-scenarios]

* ``surface_<table>_r1_r2.png`` — R(R1, R2) at R3 = 0, 0.25, 0.5, 0.75, 1 (continuous inputs on [0, 1], drawn from a
  ``--figure-points`` grid with ``tools/plotting.py``: smooth, one colour scale);
* ``difference_r1_r2.png`` — R(additive) − R(non-overestimating) at the same R3;
* ``symmetry`` (in README.md) — R(R1, R2 | R3) against R(R2, R1 | R3), R(R1, R3 | R2) and R(R2, R3 | R1): both tables
  are symmetric, so one set of surfaces is enough;
* ``cube_<table>.png`` / ``slices_<table>.png`` — the 64 cells of each table (same colours as the document);
* ``monotonicity`` — on a 3-D grid: steps where R falls although an input grows, the largest fall, level drops;
* ``scenarios.csv`` — the Article 1 scenarios through the V2 hierarchy with each table: shares of H / HH and the
  scenarios where the tables disagree.
"""
import argparse
import itertools
import json
import os
import shutil
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from core.fuzzy.table import V2_DIR  # noqa: E402
from modules.hfs.v2.hierarchy import Hierarchy  # noqa: E402
from modules.hfs.v2.top import INPUTS, TABLES, TopLevelV2  # noqa: E402
from tools import plotting  # noqa: E402

OUT = os.path.join("reports", "v2", "top_compare")
FIXED = (0.0, 0.25, 0.5, 0.75, 1.0)
LABEL = {"r1": "R1 — повітря, ризик 0–1", "r2": "R2 — відео, ризик 0–1", "r3": "R3 — звук, ризик 0–1"}
NAME_UK = {"non_overestimating": "підхід без завищення небезпеки", "additive": "адитивний підхід"}
ORDER = {"L": 0, "M": 1, "H": 2, "HH": 3}
LEVEL_ORDER = {"low": 0, "medium": 1, "high": 2, "critical": 3}


def tops(directory: str = V2_DIR) -> Dict[str, TopLevelV2]:
    hierarchy = Hierarchy(directory)
    return {name: TopLevelV2(hierarchy, directory, name) for name in TABLES}


def grid(top: TopLevelV2, x: str, y: str, fixed: float, points: int) -> np.ndarray:
    """:return: R on a points × points grid of inputs ``x`` (columns) and ``y`` (rows), the third input = ``fixed``"""
    third = next(k for k in INPUTS if k not in (x, y))
    axis = np.linspace(0, 1, points)
    return plotting.evaluate(lambda a, b: top.infer({x: a, y: b, third: fixed})["value"], axis, axis)


def surfaces(top: TopLevelV2, points: int) -> Dict[float, np.ndarray]:
    return {v: grid(top, "r1", "r2", v, points) for v in FIXED}


def symmetry(top: TopLevelV2, z: Dict[float, np.ndarray], points: int) -> float:
    """:return: the largest difference between R(R1, R2 | R3 = v) and the same surface with the inputs permuted"""
    worst = 0.0
    for v, base in z.items():
        worst = max(worst, float(np.abs(base - base.T).max()))                  # R1 ↔ R2
        for x, y in (("r1", "r3"), ("r2", "r3")):
            worst = max(worst, float(np.abs(base - grid(top, x, y, v, points)).max()))
    return round(worst, 6)


def plot_surfaces(z: Dict[float, np.ndarray], path: str, title: str, zlabel: str = "R",
                  cmap: str = "viridis", limits=(0, 1)) -> str:
    axis = np.linspace(0, 1, next(iter(z.values())).shape[0])
    fig = plt.figure(figsize=(21, 4.6))
    for n, (v, values) in enumerate(z.items(), start=1):
        ax = fig.add_subplot(1, len(z), n, projection="3d")
        plotting.surface3d(ax, axis, axis, values, cmap, limits)
        ax.set_xlabel(LABEL["r1"], fontsize=7)
        ax.set_ylabel(LABEL["r2"], fontsize=7)
        ax.set_zlabel(zlabel, fontsize=7)
        ax.tick_params(labelsize=7)
        ax.set_title(f"R3 = {v:g}", fontsize=10)
        ax.view_init(elev=28, azim=-130)
    fig.suptitle(title, fontsize=12)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_difference(diff: Dict[float, np.ndarray], path: str, values: Optional[List[float]] = None) -> str:
    """Smooth heat maps of R(additive) − R(non-overestimating) — red: the additive approach gives a higher threat"""
    chosen = values or list(diff)
    fig, axes = plt.subplots(1, len(chosen), figsize=(3.6 * len(chosen) + 1, 3.4), squeeze=False,
                             sharey=True)
    limit = max(0.05, max(float(np.abs(diff[v]).max()) for v in chosen))
    mesh = None
    for ax, v in zip(axes[0], chosen, strict=True):
        mesh = plotting.heatmap(ax, diff[v], (0, 1, 0, 1), plotting.DIFFERENCE_CMAP, (-limit, limit), contours=None)
        ax.set_title(f"R3 = {v:g}", fontsize=10)
        ax.set_xlabel(LABEL["r1"], fontsize=8)
    axes[0][0].set_ylabel(LABEL["r2"], fontsize=8)
    plotting.colourbar(fig, mesh, axes[0].tolist(), "R(адитивний) − R(без завищення)", shrink=0.85)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def difference_figure(out: str, directory: str = V2_DIR, points: int = plotting.POINTS) -> str:
    """``top_difference.png`` of the document: the difference map at R3 = 0, 0.5, 1"""
    t = tops(directory)
    diff = {v: grid(t["additive"], "r1", "r2", v, points) - grid(t["non_overestimating"], "r1", "r2", v, points)
            for v in (0.0, 0.5, 1.0)}
    return plot_difference(diff, os.path.join(out, "top_difference.png"))


def monotonicity(top: TopLevelV2, points: int) -> Dict[str, Any]:
    """:return: per input: steps where R falls although that input grows (on a points³ grid), the largest fall
    below an earlier value, and the steps where the dominant term goes down"""
    axis = np.linspace(0, 1, points)
    cube = np.empty((points, points, points))
    terms = np.empty((points, points, points), dtype=int)
    for i, a in enumerate(axis):
        for j, b in enumerate(axis):
            for k, c in enumerate(axis):
                r = top.infer({"r1": a, "r2": b, "r3": c})
                cube[i, j, k], terms[i, j, k] = r["value"], ORDER[r["term"]]
    out = {}
    for n, name in enumerate(INPUTS):
        steps = np.diff(cube, axis=n)
        out[name] = {"falls": int((steps < -1e-6).sum()), "steps": int(steps.size),
                     "max_fall": round(float((np.maximum.accumulate(cube, axis=n) - cube).max()), 4),
                     "level_drops": int((np.diff(terms, axis=n) < 0).sum())}
    return out


def table_monotonic(top: TopLevelV2) -> bool:
    """:return: True when no cell of the table is lower than a cell with every input at most as high"""
    for a, b in itertools.product(itertools.product(ORDER, repeat=3), repeat=2):
        if all(ORDER[x] <= ORDER[y] for x, y in zip(a, b, strict=True)) and ORDER[top.cell(*a)] > ORDER[top.cell(*b)]:
            return False
    return True


def cell_counts(top: TopLevelV2) -> Dict[str, int]:
    counts = {t: 0 for t in ORDER}
    for combo in itertools.product(ORDER, repeat=3):
        counts[top.cell(*combo)] += 1
    return counts


def scenarios(out: str, seed: int) -> Dict[str, Any]:
    import yaml

    from experiments.hfs.v2 import labels, run_all, score

    spec = yaml.safe_load(open(os.path.join("experiments", "hfs", "scenarios.yaml"), encoding="utf-8"))
    relabel = yaml.safe_load(open(os.path.join("experiments", "hfs", "relabel_v2.yaml"), encoding="utf-8"))["labels"]
    items = spec["scenarios"]
    with open("config.yaml", encoding="utf-8") as f:
        base = yaml.safe_load(f)
    work = os.path.join(out, "work")
    results = run_all(items, base, seed, work, names=("v2", "v2_additive"))
    shutil.rmtree(work, ignore_errors=True)
    results = {"non_overestimating": results["v2"], "additive": results["v2_additive"]}
    truth = labels(items, relabel)
    summary = {}
    for name, res in results.items():
        levels = [r["level"] for r in res.values()]
        summary[name] = {"high": levels.count("high"), "critical": levels.count("critical"),
                         "high_or_critical": round((levels.count("high") + levels.count("critical")) / len(levels), 4),
                         **{k: v for k, v in score(res, truth).items() if not k.endswith("_ids")}}
    main, add = results["non_overestimating"], results["additive"]
    disagree = [{"id": s["id"], "label": truth[s["id"]], "non_overestimating": main[s["id"]]["level"],
                 "additive": add[s["id"]]["level"], "subsystems": main[s["id"]]["subsystems"]}
                for s in items if main[s["id"]]["level"] != add[s["id"]]["level"]]
    rows = ["id,label,non_overestimating,non_overestimating_risk,additive,additive_risk"]
    rows += [f"{s['id']},{truth[s['id']]},{results['non_overestimating'][s['id']]['level']},"
             f"{results['non_overestimating'][s['id']]['risk']:.4f},{results['additive'][s['id']]['level']},"
             f"{results['additive'][s['id']]['risk']:.4f}" for s in items]
    with open(os.path.join(out, "scenarios.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    return {"n": len(items), "summary": summary, "disagree": disagree}


def readme(data: Dict[str, Any], points: int, grid3: int) -> str:
    lines = ["# Top level: the non-overestimating approach vs the additive approach", "",
             "Generated by `python -m tools.top_compare`. One Mamdani system R(R1, R2, R3), 64 rules, firing strength "
             "= min of the three memberships, implication min, aggregation max, centroid; inputs on [0, 1].", "",
             "| | Non-overestimating (default) | Additive |", "| -- | -- | -- |"]
    for t in ORDER:
        lines.append(f"| cells {t} | {data['cells']['non_overestimating'][t]} | {data['cells']['additive'][t]} |")
    lines += [f"| cells where the tables differ | {data['differ']} of 64 | |",
              f"| table monotonic (no cell lower than a cell below it in every input) | "
              f"{data['table_monotonic']['non_overestimating']} | {data['table_monotonic']['additive']} |",
              f"| symmetry: largest difference of permuted surfaces | {data['symmetry']['non_overestimating']} | "
              f"{data['symmetry']['additive']} |",
              f"| mean R(additive) − R(non-overestimating) on the {points} × {points} × {len(FIXED)} grid | "
              f"{data['difference']['mean']} | |",
              f"| largest R(additive) − R(non-overestimating) | {data['difference']['max']} | |",
              "| share of the grid where additive > non-overestimating by ≥ 0.05 | "
              f"{data['difference']['share_005']} | |", "",
              "Every cell of the additive table is at least as high as the non-overestimating one: "
              "e.g. M, M, L → H instead of M; "
              "H, M, L → HH instead of H; M, M, M → HH instead of H.", "",
              f"## Monotonicity of the crisp output ({grid3}³ grid)", "",
              "| Table | Input | Falls | Largest fall | Level drops |", "| -- | -- | -- | -- | -- |"]
    for name in TABLES:
        for k, m in data["monotonicity"][name].items():
            lines.append(f"| {name} | {k} | {m['falls']} / {m['steps']} | {m['max_fall']} | {m['level_drops']} |")
    lines += ["", "Min / max Mamdani with centroid is not exactly monotonic even on a monotonic table: where two "
              "neighbouring rules with the same output cross at 0.5, the aggregated strength of their term drops and "
              "the centroid moves a little towards the neighbouring term. The falls stay at the level of the lower "
              "systems (≈ 0.03).", "",
              "## Figures", "",
              *[f"- [{f}]({f})" for f in data["figures"]]]
    if data.get("scenarios"):
        s = data["scenarios"]
        lines += ["", f"## Article 1 scenarios ({s['n']}, V2 hierarchy, labels with `relabel_v2.yaml`)", "",
                  "| Table | H | HH | Share H or HH | Accuracy | Macro-F1 | False alarms | Missed | Missed critical |",
                  "| -- | -- | -- | -- | -- | -- | -- | -- | -- |"]
        for name, m in s["summary"].items():
            lines.append(f"| {name} | {m['high']} | {m['critical']} | {m['high_or_critical']:.2f} | "
                         f"{m['accuracy']:.2f} | {m['macro_f1']:.3f} | {m['false_alarms']} | {m['missed']} | "
                         f"{m['missed_critical']} |")
        lines += ["", "The labels are the draft expert labels of `experiments/hfs/scenarios.yaml`, written before the "
                  "non-overestimating table existed — they are not an expert's own judgement.", "",
                  f"Scenarios where the tables disagree: {len(s['disagree'])}.", "",
                  "| Scenario | Label | Non-overestimating | Additive | Subsystems (term, risk) |",
                  "| -- | -- | -- | -- | -- |"]
        for d in s["disagree"]:
            subs = ", ".join(f"{k} {t} {v:.2f}" for k, (t, v) in d["subsystems"].items())
            lines.append(f"| {d['id']} | {d['label']} | {d['non_overestimating']} | {d['additive']} | {subs} |")
        lines += ["", "Per scenario: [scenarios.csv](scenarios.csv)."]
    return "\n".join(lines) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    from tools.make_docs_figures import cube_cells, cube_png, cube_slices

    parser = argparse.ArgumentParser(description="Compare the non-overestimating and the additive top-level approaches")
    parser.add_argument("--out", default=OUT)
    parser.add_argument("--dir", default=V2_DIR)
    parser.add_argument("--points", type=int, default=51)
    parser.add_argument("--figure-points", type=int, default=plotting.POINTS,
                        help="points per input of the figures (the statistics use --points)")
    parser.add_argument("--grid3", type=int, default=26, help="points per input of the 3-D monotonicity grid")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-scenarios", action="store_true")
    args = parser.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    t = tops(args.dir)
    z = {name: surfaces(top, args.points) for name, top in t.items()}
    zf = z if args.figure_points == args.points else {
        name: surfaces(top, args.figure_points) for name, top in t.items()}
    for name in os.listdir(args.out):                      # no leftovers of an earlier run
        if name.endswith(".png"):
            os.remove(os.path.join(args.out, name))
    figures = []
    for name in TABLES:
        figures.append(os.path.basename(plot_surfaces(
            zf[name], os.path.join(args.out, f"surface_{name}_r1_r2.png"), f"R(R1, R2) — {NAME_UK[name]}",
            "R, ризик 0–1")))
    diff_fig = {v: zf["additive"][v] - zf["non_overestimating"][v] for v in FIXED}
    figures.append(os.path.basename(plot_difference(diff_fig, os.path.join(args.out, "difference_r1_r2.png"))))
    figures.append(os.path.basename(plot_surfaces(diff_fig, os.path.join(args.out, "difference_r1_r2_3d.png"),
                                                  "R(адитивний) − R(без завищення)", "ΔR", "RdBu_r", (-1, 1))))
    diff = {v: z["additive"][v] - z["non_overestimating"][v] for v in FIXED}
    cells = {name: cube_cells(args.dir, name) for name in TABLES}
    for name in TABLES:
        figures.append(os.path.basename(cube_png(cells[name], args.out, f"cube_{name}",
                                                 f"Куб загрози — {NAME_UK[name]}")))
        figures.append(os.path.basename(cube_slices(cells[name], args.out, f"slices_{name}",
                                                    against=cells["non_overestimating"] if name == "additive"
                                                    else None)))
    every = np.concatenate([d.ravel() for d in diff.values()])
    data: Dict[str, Any] = {
        "cells": {name: cell_counts(top) for name, top in t.items()},
        "differ": sum(t["non_overestimating"].cell(*c) != t["additive"].cell(*c)
                      for c in itertools.product(ORDER, repeat=3)),
        "table_monotonic": {name: table_monotonic(top) for name, top in t.items()},
        "symmetry": {name: symmetry(top, z[name], args.points) for name, top in t.items()},
        "difference": {"mean": round(float(every.mean()), 4), "max": round(float(every.max()), 4),
                       "min": round(float(every.min()), 4), "share_005": round(float((every >= 0.05).mean()), 4)},
        "monotonicity": {name: monotonicity(top, args.grid3) for name, top in t.items()},
        "figures": figures}
    if not args.no_scenarios:
        data["scenarios"] = scenarios(args.out, args.seed)
    with open(os.path.join(args.out, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme(data, args.points, args.grid3))
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in data.items() if k != "figures"}, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: data[k] for k in ("differ", "symmetry", "difference", "table_monotonic")}, ensure_ascii=False))
    if data.get("scenarios"):
        print(json.dumps(data["scenarios"]["summary"], ensure_ascii=False))
    print(f"→ {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
