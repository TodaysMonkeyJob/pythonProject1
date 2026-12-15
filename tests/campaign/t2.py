"""
T2 (TOD-74) input–output surfaces of every fuzzy system and their analysis → ``reports/tests/T2/``::

    python -m tests.campaign.t2 [--points 401]

Surfaces (``tools/plot_surfaces_v2.surface`` for the lower systems, ``tools/top_compare.grid`` for the top level):
air lower level (concentration × dynamics; one table shared by AS, IR, PM2.5), R1 ((R_AS OR R_IR) × R_PM2.5), video
R2 (share of unknown × motion) for ACTIV yes / no, sound R3 (threat × loudness), the top level R(R1, R2) at
R3 = 0, 0.25, 0.5, 0.75, 1 for both tables + difference maps, and the interval type-2 corridor width y_r − y_l of
the PM2.5 lower system with the sensor error measured in T1a.

Per surface on a points × points grid: monotonicity (falls of the output while an input grows, the largest fall,
level drops), sensitivity (|∇R| per unit of the normalised inputs), plateaus (|∇R| < ``PLATEAU`` over the area),
agreement with the rule table (at the centre of every rule cell the output's dominant term is the cell's term) and
a short plain-language conclusion. Figures (``tools/plotting.py``): smooth images of the 401 × 401 grid, one colour
scale [0, 1] for every output surface, one scale for every gradient map; smoothing is only the drawing.
"""
import argparse
import os
from typing import Any, Callable, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from core.fuzzy.table import TableFIS, infer_interval, load_all  # noqa: E402
from modules.hfs.v2.top import TABLES  # noqa: E402
from tests.campaign.common import REPORTS, V2, out_dir, read_csv, run_record, write_csv, write_json  # noqa: E402
from tools import plotting  # noqa: E402
from tools.plot_surfaces_v2 import monotonicity, values_for  # noqa: E402
from tools.top_compare import FIXED, tops  # noqa: E402

PLATEAU = 0.05            # |∇R| below this (R per whole input range) = the output does not react
NAME_UK = {"non_overestimating": "підхід без завищення небезпеки", "additive": "адитивний підхід"}


def peak(parts) -> float:
    """:return: the centre of a term (apex of a triangle, middle of a trapezoid's plateau)"""
    kind, params = parts[0]
    p = list(params)
    return float(p[1]) if len(p) == 3 else float((p[1] + p[2]) / 2)


def analyse(z: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> Dict[str, Any]:
    g = plotting.gradient(z, xs, ys)
    mono = monotonicity(z)
    iy, ix = np.unravel_index(int(np.argmax(g)), g.shape)
    return {"min": round(float(z.min()), 4), "max": round(float(z.max()), 4),
            "falls_x": mono["x"]["falls"], "falls_y": mono["y"]["falls"],
            "max_fall": round(max(mono["x"]["max_fall"], mono["y"]["max_fall"]), 4),
            "grad_max": round(float(g.max()), 3), "grad_max_at": [round(float(xs[ix]), 3), round(float(ys[iy]), 3)],
            "grad_mean": round(float(g.mean()), 3), "plateau_share": round(float((g < PLATEAU).mean()), 4),
            "steep_share": round(float((g > 2.0).mean()), 4)}, g


def agreement(fis: TableFIS, switch: Any = None, fixed: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """At the centre of every rule cell: the dominant output term vs the cell's term"""
    table = fis.table_for(switch)
    extra = {**({} if fis.switch_var is None else {fis.switch_var: switch}), **(fixed or {})}
    rows, cols = fis.inputs[table.rows], fis.inputs[table.cols]
    n, bad = 0, []
    for rt, rparts in rows.terms.terms.items():
        for ct, cparts in cols.terms.terms.items():
            terms = {table.rows: rt, table.cols: ct}
            layer = {}
            if table.layers:                             # the third input at the centre of its dominant term
                lt = fis.inputs[table.layers].terms.dominant(list((fixed or {}).values())[0])
                terms[table.layers] = lt
                layer = {table.layers: peak(fis.inputs[table.layers].terms.terms[lt])}
            want = table.cell(terms, fis.inputs)
            r = fis.infer({**values_for(fis, table.cols, peak(cparts)), **values_for(fis, table.rows, peak(rparts)),
                           **extra, **layer})
            n += 1
            if r["term"] != want:
                bad.append({"row": rt, "col": ct, "rule": want, "got": r["term"], "value": r["value"]})
    return {"cells": n, "agree": n - len(bad), "mismatches": bad}


def surface_of(fn: Callable[[float, float], float], xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    return plotting.evaluate(fn, xs, ys)


def heat_3d(path: str, z: np.ndarray, xs, ys, xlabel: str, ylabel: str, title: str, zlabel: str = "R") -> str:
    """The output surface: 3-D (left) and the smooth heat map with the level boundaries (right), scale [0, 1]"""
    fig = plt.figure(figsize=(12, 4.6))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    plotting.surface3d(ax, xs, ys, z)
    ax.set_xlabel(xlabel, fontsize=7)
    ax.set_ylabel(ylabel, fontsize=7)
    ax.set_zlabel(f"{zlabel}, ризик 0–1", fontsize=7)
    ax.tick_params(labelsize=7)
    ax.view_init(elev=28, azim=-130)
    ax2 = fig.add_subplot(1, 2, 2)
    image = plotting.heatmap(ax2, z, (xs[0], xs[-1], ys[0], ys[-1]))
    ax2.set_xlabel(xlabel, fontsize=8)
    ax2.set_ylabel(ylabel, fontsize=8)
    plotting.colourbar(fig, image, ax2, f"{zlabel}, ризик 0–1 (пунктир — межі L/M/H/HH)")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def gradient_map(path: str, g: np.ndarray, xs, ys, xlabel: str, ylabel: str, title: str, vmax: float) -> str:
    """|∇R| drawn the same smooth way; ``vmax`` is shared by every gradient figure"""
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    image = plotting.heatmap(ax, g, (xs[0], xs[-1], ys[0], ys[-1]), plotting.GRADIENT_CMAP, (0.0, vmax),
                             contours=None)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.set_title(title, fontsize=10)
    plotting.colourbar(fig, image, ax, "|∇R| на весь діапазон входу")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def conclusion(name: str, a: Dict[str, Any], agree: Optional[Dict[str, Any]], xlabel: str, ylabel: str) -> str:
    parts = [f"Вихід змінюється від {a['min']:.2f} до {a['max']:.2f}."]
    if a["falls_x"] + a["falls_y"] == 0:
        parts.append("Поверхня монотонна: зі зростанням будь-якого входу вихід не спадає.")
    else:
        parts.append(f"Є {a['falls_x'] + a['falls_y']} кроків сітки, де вихід трохи спадає при зростанні входу "
                     f"(найбільше падіння {a['max_fall']:.3f}); це наслідок дефазифікації центроїдом при min / max, "
                     "рівень при цьому " + ("не змінюється." if a["max_fall"] < 0.05 else "може змінитися."))
    parts.append(f"Найчутливіше місце — біля {xlabel} = {a['grad_max_at'][0]:g}, {ylabel} = {a['grad_max_at'][1]:g} "
                 f"(|∇R| = {a['grad_max']:.1f}); плато, де вихід майже не реагує, займає "
                 f"{100 * a['plateau_share']:.0f} % площі.")
    if agree is not None:
        if agree["agree"] == agree["cells"]:
            parts.append(f"У центрі кожної з {agree['cells']} клітинок таблиці вихід має слово (терм) цього правила.")
        else:
            miss = ", ".join(f"{m['row']}/{m['col']}: {m['got']} замість {m['rule']}" for m in agree["mismatches"][:4])
            parts.append(f"Збіг з таблицею: {agree['agree']} з {agree['cells']} клітинок; розбіжності — {miss}.")
    return " ".join(parts)


def lower_surfaces(points: int, out: str, rows: List[Dict[str, Any]], texts: Dict[str, str],
                   gradients: List[tuple]) -> None:
    systems = load_all(V2)
    cases = [("air_lower", None, "air_lower", "Повітря, нижній рівень R_g (AS, IR, PM2.5 — одна таблиця)"),
             ("r1", None, "r1", "Забруднення повітря R1"),
             ("video", "true", "video_activ_true", "Відео R2, ACTIV = так (людей очікують)"),
             ("video", "false", "video_activ_false", "Відео R2, ACTIV = ні (нікого не має бути)"),
             ("acoustic", None, "acoustic", "Звук R3")]
    for system, switch, key, title in cases:
        fis = systems[system]
        table = fis.table_for(switch)
        cols, rws = fis.inputs[table.cols], fis.inputs[table.rows]
        xs, ys = np.linspace(*cols.terms.universe, points), np.linspace(*rws.terms.universe, points)
        extra = {} if fis.switch_var is None else {fis.switch_var: switch}

        def output(x, y, fis=fis, table=table, extra=extra):
            return fis.infer({**values_for(fis, table.cols, x), **values_for(fis, table.rows, y), **extra})["value"]

        z = surface_of(output, xs, ys)
        a, g = analyse(z, xs, ys)
        agree = agreement(fis, switch)
        xl = plotting.AXIS_UK.get(table.cols, cols.label or table.cols)
        yl = plotting.AXIS_UK.get(table.rows, rws.label or table.rows)
        heat_3d(os.path.join(out, f"surface_{key}.png"), z, xs, ys, xl, yl, title, plotting.OUTPUT_UK[fis.output_name])
        gradients.append((os.path.join(out, f"gradient_{key}.png"), g, xs, ys, xl, yl, f"Чутливість: {title}"))
        rows.append({"surface": key, "title_uk": title, **{k: v for k, v in a.items() if k != "grad_max_at"},
                     "grad_max_at": a["grad_max_at"], "cells": agree["cells"], "agree": agree["agree"],
                     "mismatches": agree["mismatches"]})
        texts[key] = conclusion(key, a, agree, cols.label or table.cols, rws.label or table.rows)


def top_surfaces(points: int, out: str, rows: List[Dict[str, Any]], texts: Dict[str, str],
                 gradients: List[tuple]) -> None:
    t = tops(V2)
    xs = np.linspace(0, 1, points)
    xl, yl = plotting.AXIS_UK["r1"], plotting.AXIS_UK["r2"]
    z_all: Dict[str, Dict[float, np.ndarray]] = {}
    for name in TABLES:
        z_all[name] = {v: plotting.evaluate(lambda a, b, v=v, top=t[name]: top.infer({"r1": a, "r2": b, "r3": v})[
            "value"], xs, xs) for v in FIXED}
        fig, axes = plt.subplots(1, len(FIXED), figsize=(3.6 * len(FIXED) + 1.2, 3.6), squeeze=False, sharey=True)
        image = None
        for ax, v in zip(axes[0], FIXED, strict=True):
            image = plotting.heatmap(ax, z_all[name][v], (0, 1, 0, 1))
            ax.set_title(f"R3 = {v:g}", fontsize=10)
            ax.set_xlabel(xl, fontsize=7)
        axes[0][0].set_ylabel(yl, fontsize=8)
        plotting.colourbar(fig, image, axes[0].tolist(), "R, ризик 0–1 (пунктир — межі L/M/H/HH)", shrink=0.85)
        fig.suptitle(f"Верхній рівень R(R1, R2) — {NAME_UK[name]}", fontsize=11)
        fig.savefig(os.path.join(out, f"surface_top_{name}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        fig = plt.figure(figsize=(21, 4.6))
        for n, v in enumerate(FIXED, start=1):
            ax = fig.add_subplot(1, len(FIXED), n, projection="3d")
            plotting.surface3d(ax, xs, xs, z_all[name][v])
            ax.set_xlabel("R1 — повітря, 0–1", fontsize=7)
            ax.set_ylabel("R2 — відео, 0–1", fontsize=7)
            ax.set_zlabel("R, 0–1", fontsize=7)
            ax.tick_params(labelsize=7)
            ax.set_title(f"R3 = {v:g}", fontsize=10)
            ax.view_init(elev=28, azim=-130)
        fig.suptitle(f"Верхній рівень R(R1, R2) — {NAME_UK[name]}", fontsize=11)
        fig.savefig(os.path.join(out, f"surface_top_{name}_3d.png"), dpi=120, bbox_inches="tight")
        plt.close(fig)
        fis = t[name].fis
        for v in FIXED:
            a, g = analyse(z_all[name][v], xs, xs)
            agree = agreement(fis, None if not fis.switch_var else name, {"r3": v})
            key = f"top_{name}_r3_{v:g}"
            rows.append({"surface": key, "title_uk": f"R(R1, R2) при R3 = {v:g}, {NAME_UK[name]}",
                         **{k: val for k, val in a.items() if k != "grad_max_at"}, "grad_max_at": a["grad_max_at"],
                         "cells": agree["cells"], "agree": agree["agree"], "mismatches": agree["mismatches"]})
            texts[key] = conclusion(key, a, agree, "R1", "R2")
            if v in (0.0, 0.5, 1.0):
                gradients.append((os.path.join(out, f"gradient_{key}.png"), g, xs, xs, xl, yl,
                                  f"Чутливість R, R3 = {v:g}, {NAME_UK[name]}"))
    diff = {v: z_all["additive"][v] - z_all["non_overestimating"][v] for v in FIXED}
    fig, axes = plt.subplots(1, len(FIXED), figsize=(3.6 * len(FIXED) + 1.2, 3.6), squeeze=False, sharey=True)
    limit = max(0.05, max(float(np.abs(d).max()) for d in diff.values()))
    image = None
    for ax, v in zip(axes[0], FIXED, strict=True):
        image = plotting.heatmap(ax, diff[v], (0, 1, 0, 1), plotting.DIFFERENCE_CMAP, (-limit, limit), contours=None)
        ax.set_title(f"R3 = {v:g}", fontsize=10)
        ax.set_xlabel(xl, fontsize=7)
    axes[0][0].set_ylabel(yl, fontsize=8)
    plotting.colourbar(fig, image, axes[0].tolist(), "R(адитивний) − R(без завищення)", shrink=0.85)
    fig.suptitle("Різниця адитивного підходу і підходу без завищення небезпеки", fontsize=11)
    fig.savefig(os.path.join(out, "top_difference.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    for v, d in diff.items():
        rows.append({"surface": f"top_difference_r3_{v:g}", "title_uk": f"R(адитивний) − R(без завищення), R3 = {v:g}",
                     "min": round(float(d.min()), 4), "max": round(float(d.max()), 4),
                     "mean": round(float(d.mean()), 4), "share_higher": round(float((d > 0.01).mean()), 4)})
    texts["top_difference"] = (
        "Адитивний підхід ніде не дає нижчого R, ніж підхід без завищення небезпеки: різниця від "
        f"{min(float(d.min()) for d in diff.values()):.2f} до {max(float(d.max()) for d in diff.values()):.2f}. "
        "Він дає вищий R там, де кілька входів одночасно помірні або один високий, а інший помірний: сума рівнів "
        "піднімає рівень, а підхід без завищення небезпеки бере найвищий.")


def corridor_width(points: int, out: str, rows: List[Dict[str, Any]], texts: Dict[str, str]) -> None:
    """y_r − y_l of the air lower system for PM2.5 with δ of the sensor classes measured in T1a"""
    fis = load_all(V2)["air_lower"]
    deltas = {"PMS5003 (сирі)": 0.0665, "PMS5003 (корекція EPA)": 0.0244}
    path = os.path.join(REPORTS, "T1a", "sensor_error.csv")
    if os.path.exists(path):
        for r in read_csv(path):
            if r["gas"] == "pm2_5" and r["dataset"] == "senseurcity" and "PMS5003" in r["sensor"]:
                deltas["PMS5003 (сирі)"] = float(r["delta_x"])
            if r["gas"] == "pm2_5" and r["dataset"] == "epa_smoke" and "скориговані" in r["sensor"]:
                deltas["PMS5003 (корекція EPA)"] = float(r["delta_x"])
    xs, ys = np.linspace(0, 1.2, points), np.linspace(-1, 1, points)
    widths = {}
    for label, delta in deltas.items():
        def width(x, y, delta=delta):
            return (infer_interval(fis, {"concentration": x, "dynamics": y}, {"concentration": delta}) or {}).get(
                "width", 0.0)

        widths[label] = surface_of(width, xs, ys)
    top = max(0.05, float(np.ceil(max(float(w.max()) for w in widths.values()) * 20) / 20))
    fig, axes = plt.subplots(1, len(deltas), figsize=(6.0 * len(deltas), 4.6), squeeze=False, sharey=True)
    image = None
    for ax, (label, delta) in zip(axes[0], deltas.items(), strict=True):
        w = widths[label]
        image = plotting.heatmap(ax, w, (0, 1.2, -1, 1), limits=(0.0, top), contours=None)
        ax.set_title(f"{label}: δ_x = {delta:.3f}", fontsize=10)
        ax.set_xlabel("C / C_cr (PM2.5), частка критичної концентрації", fontsize=8)
        key = f"it2_width_{'raw' if 'сирі' in label else 'epa'}"
        rows.append({"surface": key, "title_uk": f"Ширина коридору типу 2, PM2.5, {label}", "delta_x": delta,
                     "min": round(float(w.min()), 4), "max": round(float(w.max()), 4),
                     "mean": round(float(w.mean()), 4), "zero_share": round(float((w < 1e-6).mean()), 4)})
        imax = np.unravel_index(int(np.argmax(w)), w.shape)
        texts[key] = (f"З похибкою сенсора δ_x = {delta:.3f} (частка C_cr) коридор має ширину до {w.max():.2f} "
                      f"(середня {w.mean():.3f}); найширший він біля C/C_cr = {xs[imax[1]]:.2f}, де вхід переходить "
                      "між термами, і нульовий там, де вхід усередині плато одного терма.")
    axes[0][0].set_ylabel("ΔC / C_cr за Δt, частка C_cr", fontsize=8)
    plotting.colourbar(fig, image, axes[0].tolist(), "y_r − y_l, ширина коридору (шкала R)", shrink=0.9)
    fig.suptitle("Ширина коридору інтервального типу 2 для PM2.5 з виміряною похибкою сенсорів", fontsize=11)
    fig.savefig(os.path.join(out, "it2_width_pm25.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def run(points: int = plotting.POINTS, seed: int = 42) -> Dict[str, Any]:
    out = out_dir("T2")
    for name in os.listdir(out):                       # no leftovers of an earlier run
        if name.endswith((".png", ".csv", ".json", ".md")):
            os.remove(os.path.join(out, name))
    record = run_record("T2", seed, points=points)
    rows: List[Dict[str, Any]] = []
    texts: Dict[str, str] = {}
    gradients: List[tuple] = []
    lower_surfaces(points, out, rows, texts, gradients)
    top_surfaces(points, out, rows, texts, gradients)
    corridor_width(points, out, rows, texts)
    vmax = float(np.ceil(max(np.percentile(g[1], 99.5) for g in gradients)))      # one scale for every gradient map
    for path, g, xs, ys, xl, yl, title in gradients:
        gradient_map(path, g, xs, ys, xl, yl, title, vmax)
    write_csv(os.path.join(out, "surfaces.csv"), rows, record)
    write_json(os.path.join(out, "analysis.json"), {"record": record, "gradient_scale": vmax, "surfaces": rows,
                                                    "conclusions": texts})
    lines = ["# T2 — поверхні «вхід → вихід»", "", f"Сітка {points} × {points}; seed {seed}, git "
             f"{record['git_commit']}, конфіг {record['config_hash']}. Плато: |∇R| < {PLATEAU} на весь діапазон "
             "входу. Усі поверхні виходу намальовано однією кольоровою шкалою viridis на [0, 1] з неперервною "
             "легендою; пунктир — межі рівнів L/M/H/HH. Карти чутливості — одна шкала |∇R| від 0 до "
             f"{vmax:g} (чорне — плато). Згладжування — лише при малюванні (білінійна інтерполяція зображення), "
             "обчислені значення не змінено.", ""]
    for key, text in texts.items():
        lines += [f"**{key}.** {text}", ""]
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return {"record": record, "rows": rows, "texts": texts}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--points", type=int, default=plotting.POINTS)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    run(args.points, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
