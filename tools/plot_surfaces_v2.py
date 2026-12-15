"""
Input-output surfaces of the V2 rule-table systems (TOD-58) → ``reports/surfaces/v2/``::

    python -m tools.plot_surfaces_v2 [--out reports/surfaces/v2] [--points 401]

One 3-D surface per system of ``config/fuzzy/v2`` over its two table inputs (an OR input is driven through its first
member variable, the others 0; a switched system gets one surface per table), plus ``README.md`` with the
monotonicity check: grid steps where the output falls although an input grows. Every input of these tables is
oriented "more = riskier" (the dynamics: rising = riskier). Min / max Mamdani is not exactly monotonic here (small
centroid dips where equal rows cross, see the README); V1 used prod / sum for exact monotonicity. Drawing:
``tools/plotting.py`` (fine mesh, smooth shading, no mesh lines, one colour scale [0, 1]).
"""
import argparse
import os
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from core.fuzzy.table import V2_DIR, TableFIS, load_all  # noqa: E402
from tools import plotting  # noqa: E402


def values_for(fis: TableFIS, name: str, x: float) -> Dict[str, float]:
    i = fis.inputs[name]
    return {i.or_of[0]: x, **{m: 0.0 for m in i.or_of[1:]}} if i.or_of else {name: x}


def surface(fis: TableFIS, points: int, switch: Any = None, fixed: Optional[Dict[str, float]] = None):
    """:param fixed: values of the inputs that are not on the axes (a 3-D table: its third input)"""
    table = fis.table_for(switch)
    cols, rows = fis.inputs[table.cols], fis.inputs[table.rows]
    xs = np.linspace(*cols.terms.universe, points)
    ys = np.linspace(*rows.terms.universe, points)
    extra = {**({} if fis.switch_var is None else {fis.switch_var: switch}), **(fixed or {})}
    z = plotting.evaluate(lambda x, y: fis.infer({**values_for(fis, table.cols, x), **values_for(fis, table.rows, y),
                                                  **extra})["value"], xs, ys)
    return table, xs, ys, z


def monotonicity(z: np.ndarray, levels: Optional[np.ndarray] = None, eps: float = 1e-6) -> Dict[str, Any]:
    """
    :param levels: the dominant output term of every grid point as its index (L 0 … HH 3)
    :return: per axis (cols = x, rows = y): falling steps, the largest fall below the running maximum (any two
             points, not only neighbours) and the steps where the dominant term goes down
    """
    out = {}
    for axis, name in ((1, "x"), (0, "y")):
        steps = np.diff(z, axis=axis)
        out[name] = {"falls": int((steps < -eps).sum()), "steps": int(steps.size),
                     "max_fall": round(float((np.maximum.accumulate(z, axis=axis) - z).max()), 4),
                     "level_drops": 0 if levels is None else int((np.diff(levels, axis=axis) < 0).sum())}
    return out


def levels_of(fis: TableFIS, z: np.ndarray) -> np.ndarray:
    order = {t: i for i, t in enumerate(fis.output.terms)}
    return np.vectorize(lambda v: order[fis.output.dominant(float(v))])(z)


def plot(fis: TableFIS, points: int, path: str, switch: Any = None,
         fixed: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    table, xs, ys, z = surface(fis, points, switch, fixed)
    fig = plt.figure(figsize=(6.4, 4.8))
    ax = fig.add_subplot(projection="3d")
    image = plotting.surface3d(ax, xs, ys, z)
    ax.set_xlabel(plotting.AXIS_UK.get(table.cols, fis.inputs[table.cols].label or table.cols), fontsize=7)
    ax.set_ylabel(plotting.AXIS_UK.get(table.rows, fis.inputs[table.rows].label or table.rows), fontsize=7)
    out = plotting.OUTPUT_UK.get(fis.output_name, fis.output_name)
    ax.set_zlabel(f"{out}, ризик 0–1", fontsize=8)
    ax.tick_params(labelsize=7)
    plotting.colourbar(fig, image, ax, f"{out}, ризик 0–1", shrink=0.6, pad=0.12)
    title = plotting.TITLE_UK.get(fis.name, fis.name) + ("" if switch is None else
                                                          f", {plotting.SWITCH_UK.get(str(switch), switch)}") + \
        "".join(f", {k.upper()} = {v:g}" for k, v in (fixed or {}).items())
    ax.set_title(title, fontsize=9)
    ax.view_init(elev=28, azim=-130)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return monotonicity(z, levels_of(fis, z))


def surface_cases(fis: TableFIS) -> List[tuple]:
    """:return: (switch, fixed inputs) of every surface of a system — a 3-D table: its third input at 0, ½ and 1"""
    out = []
    for switch in ([None] if fis.switch_var is None else list(fis.tables)):
        layers = fis.table_for(switch).layers
        out += [(switch, None)] if not layers else [(switch, {layers: v}) for v in (0.0, 0.5, 1.0)]
    return out


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="V2 rule-table surfaces and monotonicity")
    parser.add_argument("--dir", default=V2_DIR)
    parser.add_argument("--out", default=os.path.join("reports", "surfaces", "v2"))
    parser.add_argument("--points", type=int, default=plotting.POINTS)
    args = parser.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    for name in os.listdir(args.out):                      # no leftovers of an earlier run
        if name.endswith(".png"):
            os.remove(os.path.join(args.out, name))
    lines = ["# V2 rule-table surfaces (TOD-58)", "",
             "Generated by `python -m tools.plot_surfaces_v2`. Monotonicity on a "
             f"{args.points} × {args.points} grid: steps where the output falls although the input grows, the "
             "largest fall below an earlier value, and steps where the dominant term goes down.", "",
             "Mamdani min / max with the spec's tables is not exactly monotonic: where two rows (or columns) with "
             "the same output terms cross at 0.5 each — e.g. \"decreasing\" and \"stable\" — the aggregated "
             "strength of their term drops to 0.5 and the centroid moves towards the neighbouring term. The falls "
             "are small (≈ 0.03) but can cross the H / HH boundary near it.", "",
             "| System | Figure | Falls along x | Falls along y | Largest fall | Level drops x / y |",
             "| -- | -- | -- | -- | -- | -- |"]
    for name, fis in load_all(args.dir).items():
        for switch, fixed in surface_cases(fis):
            figure = (f"{name}.png" if switch is None else f"{name}_{switch}.png" if fis.alternatives
                      else f"{name}_{fis.switch_var}_{switch}.png")
            if fixed:
                figure = figure[:-4] + "".join(f"_{k}_{v:g}" for k, v in fixed.items()) + ".png"
            m = plot(fis, args.points, os.path.join(args.out, figure), switch, fixed)
            worst = max(m["x"]["max_fall"], m["y"]["max_fall"])
            lines.append(f"| {name} | [{figure}]({figure}) | {m['x']['falls']} / {m['x']['steps']} | "
                         f"{m['y']['falls']} / {m['y']['steps']} | {worst:.4f} | "
                         f"{m['x']['level_drops']} / {m['y']['level_drops']} |")
            print(f"{figure:<28} largest fall {worst:.4f}")
    with open(os.path.join(args.out, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"→ {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
