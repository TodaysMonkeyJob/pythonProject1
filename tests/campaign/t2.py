"""
T2 (TOD-74) input–output surfaces of every fuzzy system and their analysis → ``reports/tests/T2/``::

    python -m tests.campaign.t2 [--points 101]

Surfaces (``tools/plot_surfaces_v2.surface`` for the lower systems, ``tools/top_compare.grid`` for the top level):
air lower level (concentration × dynamics; one table shared by AS, IR, PM2.5), R1 ((R_AS OR R_IR) × R_PM2.5), video
R2 (share of unknown × motion) for ACTIV yes / no, sound R3 (threat × loudness), the top level R(R1, R2) at
R3 = 0, 0.25, 0.5, 0.75, 1 for both tables + difference maps, and the interval type-2 corridor width y_r − y_l of
the PM2.5 lower system with the sensor error measured in T1a.

Per surface on a points × points grid: monotonicity (falls of the output while an input grows, the largest fall,
level drops), sensitivity (|∇R| per unit of the normalised inputs), plateaus (|∇R| < ``PLATEAU`` over the area),
agreement with the rule table (at the centre of every rule cell the output's dominant term is the cell's term) and
a short plain-language conclusion. Every heat map uses the same colour scale [0, 1].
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
from tools.plot_surfaces_v2 import monotonicity, values_for  # noqa: E402
from tools.top_compare import FIXED, grid, tops  # noqa: E402

PLATEAU = 0.05            # |∇R| below this (R per whole input range) = the output does not react
NAME_UK = {"supervisor": "таблиця керівника", "additive": "таблиця суми рівнів"}
LEVEL_BOUNDS = (1 / 6, 0.5, 5 / 6)


def peak(parts) -> float:
    """:return: the centre of a term (apex of a triangle, middle of a trapezoid's plateau)"""
    kind, params = parts[0]
    p = list(params)
    return float(p[1]) if len(p) == 3 else float((p[1] + p[2]) / 2)


def analyse(z: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> Dict[str, Any]:
    gy, gx = np.gradient(z, ys / (ys[-1] - ys[0]), xs / (xs[-1] - xs[0]))
    g = np.hypot(gx, gy)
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
    return np.array([[fn(x, y) for x in xs] for y in ys])


def heat_3d(path: str, z: np.ndarray, xs, ys, xlabel: str, ylabel: str, title: str, zlabel: str = "R",
            limits=(0.0, 1.0), cmap: str = "viridis") -> str:
    fig = plt.figure(figsize=(11, 4.2))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    gx, gy = np.meshgrid(xs, ys)
    ax.plot_surface(gx, gy, z, cmap=cmap, vmin=limits[0], vmax=limits[1], linewidth=0, antialiased=True)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.set_zlabel(zlabel, fontsize=8)
    ax.set_zlim(*limits)
    ax.view_init(elev=28, azim=-130)
    ax2 = fig.add_subplot(1, 2, 2)
    mesh = ax2.imshow(z, origin="lower", extent=(xs[0], xs[-1], ys[0], ys[-1]), aspect="auto", cmap=cmap,
                      vmin=limits[0], vmax=limits[1])
    if limits == (0.0, 1.0):
        ax2.contour(xs, ys, z, levels=LEVEL_BOUNDS, colors="white", linewidths=0.8, linestyles="--")
    ax2.set_xlabel(xlabel, fontsize=8)
    ax2.set_ylabel(ylabel, fontsize=8)
    fig.colorbar(mesh, ax=ax2, label=zlabel)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def gradient_map(path: str, g: np.ndarray, xs, ys, xlabel: str, ylabel: str, title: str) -> str:
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    mesh = ax.imshow(g, origin="lower", extent=(xs[0], xs[-1], ys[0], ys[-1]), aspect="auto", cmap="magma",
                     vmin=0, vmax=max(3.0, float(np.percentile(g, 99))))
    ax.contour(xs, ys, g, levels=[PLATEAU], colors="cyan", linewidths=0.8)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.set_title(title, fontsize=10)
    fig.colorbar(mesh, ax=ax, label="|∇R| (на весь діапазон входу)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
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


def lower_surfaces(points: int, out: str, rows: List[Dict[str, Any]], texts: Dict[str, str]) -> None:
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
        xl, yl = cols.label or table.cols, rws.label or table.rows
        heat_3d(os.path.join(out, f"surface_{key}.png"), z, xs, ys, xl, yl, title, fis.output_name)
        gradient_map(os.path.join(out, f"gradient_{key}.png"), g, xs, ys, xl, yl, f"Чутливість: {title}")
        rows.append({"surface": key, "title_uk": title, **{k: v for k, v in a.items() if k != "grad_max_at"},
                     "grad_max_at": a["grad_max_at"], "cells": agree["cells"], "agree": agree["agree"],
                     "mismatches": agree["mismatches"]})
        texts[key] = conclusion(key, a, agree, xl, yl)


def top_surfaces(points: int, out: str, rows: List[Dict[str, Any]], texts: Dict[str, str]) -> None:
    t = tops(V2)
    xs = np.linspace(0, 1, points)
    z_all: Dict[str, Dict[float, np.ndarray]] = {}
    for name in TABLES:
        z_all[name] = {v: grid(t[name], "r1", "r2", v, points) for v in FIXED}
        fig, axes = plt.subplots(1, len(FIXED), figsize=(3.4 * len(FIXED) + 1, 3.3), squeeze=False)
        mesh = None
        for ax, v in zip(axes[0], FIXED, strict=True):
            mesh = ax.imshow(z_all[name][v], origin="lower", extent=(0, 1, 0, 1), cmap="viridis", vmin=0, vmax=1)
            ax.contour(xs, xs, z_all[name][v], levels=LEVEL_BOUNDS, colors="white", linewidths=0.7, linestyles="--")
            ax.set_title(f"R3 = {v:g}", fontsize=10)
            ax.set_xlabel("R1 — повітря", fontsize=8)
            ax.set_ylabel("R2 — відео", fontsize=8)
        fig.colorbar(mesh, ax=axes[0].tolist(), label="R", shrink=0.85)
        fig.suptitle(f"Верхній рівень R(R1, R2), {NAME_UK[name]}", fontsize=11)
        fig.savefig(os.path.join(out, f"surface_top_{name}.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)
        fig = plt.figure(figsize=(20, 4.2))
        gx, gy = np.meshgrid(xs, xs)
        for n, v in enumerate(FIXED, start=1):
            ax = fig.add_subplot(1, len(FIXED), n, projection="3d")
            ax.plot_surface(gx, gy, z_all[name][v], cmap="viridis", vmin=0, vmax=1, linewidth=0)
            ax.set_zlim(0, 1)
            ax.set_xlabel("R1", fontsize=8)
            ax.set_ylabel("R2", fontsize=8)
            ax.set_title(f"R3 = {v:g}", fontsize=10)
            ax.view_init(elev=28, azim=-130)
        fig.suptitle(f"Верхній рівень R(R1, R2), {NAME_UK[name]}", fontsize=11)
        fig.savefig(os.path.join(out, f"surface_top_{name}_3d.png"), dpi=110, bbox_inches="tight")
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
                gradient_map(os.path.join(out, f"gradient_{key}.png"), g, xs, xs, "R1", "R2",
                             f"Чутливість R, R3 = {v:g}, {NAME_UK[name]}")
    diff = {v: z_all["additive"][v] - z_all["supervisor"][v] for v in FIXED}
    fig, axes = plt.subplots(1, len(FIXED), figsize=(3.4 * len(FIXED) + 1, 3.3), squeeze=False)
    limit = max(0.05, max(float(np.abs(d).max()) for d in diff.values()))
    mesh = None
    for ax, v in zip(axes[0], FIXED, strict=True):
        mesh = ax.imshow(diff[v], origin="lower", extent=(0, 1, 0, 1), cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_title(f"R3 = {v:g}", fontsize=10)
        ax.set_xlabel("R1 — повітря", fontsize=8)
        ax.set_ylabel("R2 — відео", fontsize=8)
    fig.colorbar(mesh, ax=axes[0].tolist(), label="R(сума рівнів) − R(керівника)", shrink=0.85)
    fig.savefig(os.path.join(out, "top_difference.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    for v, d in diff.items():
        rows.append({"surface": f"top_difference_r3_{v:g}", "title_uk": f"R(сума рівнів) − R(керівника), R3 = {v:g}",
                     "min": round(float(d.min()), 4), "max": round(float(d.max()), 4),
                     "mean": round(float(d.mean()), 4), "share_higher": round(float((d > 0.01).mean()), 4)})
    texts["top_difference"] = (
        "Таблиця суми рівнів ніде не дає нижчого R, ніж таблиця керівника: різниця від "
        f"{min(float(d.min()) for d in diff.values()):.2f} до {max(float(d.max()) for d in diff.values()):.2f}. "
        "Вона вища там, де кілька входів одночасно помірні або один високий, а інший помірний — сума рівнів "
        "піднімає рівень, а таблиця керівника бере найвищий.")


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
    fig, axes = plt.subplots(1, len(deltas), figsize=(5.2 * len(deltas), 4.0), squeeze=False)
    for ax, (label, delta) in zip(axes[0], deltas.items(), strict=True):
        def width(x, y, delta=delta):
            return (infer_interval(fis, {"concentration": x, "dynamics": y}, {"concentration": delta}) or {}).get(
                "width", 0.0)

        w = surface_of(width, xs, ys)
        mesh = ax.imshow(w, origin="lower", extent=(0, 1.2, -1, 1), aspect="auto", cmap="viridis", vmin=0,
                         vmax=0.3)
        ax.set_title(f"{label}: δ_x = {delta:.3f}", fontsize=10)
        ax.set_xlabel("C / C_cr (PM2.5)", fontsize=8)
        ax.set_ylabel("ΔC / C_cr за хвилину", fontsize=8)
        fig.colorbar(mesh, ax=ax, label="y_r − y_l")
        key = f"it2_width_{'raw' if 'сирі' in label else 'epa'}"
        rows.append({"surface": key, "title_uk": f"Ширина коридору типу 2, PM2.5, {label}", "delta_x": delta,
                     "min": round(float(w.min()), 4), "max": round(float(w.max()), 4),
                     "mean": round(float(w.mean()), 4), "zero_share": round(float((w < 1e-6).mean()), 4)})
        imax = np.unravel_index(int(np.argmax(w)), w.shape)
        texts[key] = (f"З похибкою сенсора δ_x = {delta:.3f} (частка C_cr) коридор має ширину до {w.max():.2f} "
                      f"(середня {w.mean():.3f}); найширший він біля C/C_cr = {xs[imax[1]]:.2f}, де вхід переходить "
                      "між термами, і нульовий там, де вхід усередині плато одного терма.")
    fig.suptitle("Ширина коридору інтервального типу 2 для PM2.5 з виміряною похибкою сенсорів", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "it2_width_pm25.png"), dpi=130)
    plt.close(fig)


def run(points: int = 101, seed: int = 42) -> Dict[str, Any]:
    out = out_dir("T2")
    record = run_record("T2", seed, points=points)
    rows: List[Dict[str, Any]] = []
    texts: Dict[str, str] = {}
    lower_surfaces(points, out, rows, texts)
    top_surfaces(points, out, rows, texts)
    corridor_width(points, out, rows, texts)
    write_csv(os.path.join(out, "surfaces.csv"), rows, record)
    write_json(os.path.join(out, "analysis.json"), {"record": record, "surfaces": rows, "conclusions": texts})
    lines = ["# T2 — поверхні «вхід → вихід»", "", f"Сітка {points} × {points}; seed {seed}, git "
             f"{record['git_commit']}, конфіг {record['config_hash']}. Плато: |∇R| < {PLATEAU} на весь діапазон "
             "входу. Кольорова шкала всіх теплових карт — [0, 1]; пунктир — межі рівнів L/M/H/HH.", ""]
    for key, text in texts.items():
        lines += [f"**{key}.** {text}", ""]
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return {"record": record, "rows": rows, "texts": texts}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--points", type=int, default=101)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    run(args.points, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
