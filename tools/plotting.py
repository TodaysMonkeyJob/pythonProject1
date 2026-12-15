"""
Shared drawing of input–output surfaces (TOD-80): a fuzzy system's output on a fine continuous grid drawn as a smooth
image, never as blocks.

* ``evaluate(fn, xs, ys)`` — the output at every grid point (rows = ``ys``, columns = ``xs``), computed exactly; rows
  are spread over processes (``fork``) when there are many points. The values are never smoothed or filtered.
* ``heatmap(ax, z, extent)`` — ``imshow`` with bilinear interpolation (drawing only), one perceptually uniform colour
  map and the same scale [0, 1] for every output surface, optional thin contour lines at the level boundaries.
* ``gradient(z, xs, ys)`` — |∇R| per whole input range on the same grid (for the numbers; not drawn, TOD-81).
* ``surface3d(ax, xs, ys, z)`` — a fine mesh (every grid point up to ``MESH``), smooth shading, no mesh lines.
"""
import multiprocessing
import os
from typing import Callable, Optional, Sequence, Tuple

import numpy as np

POINTS = 401                     # grid of every surface figure (points per input)
MESH = 201                       # largest mesh of a 3-D surface (points per input; the grid is thinned to it)
CMAP = "viridis"                 # every output surface on [0, 1]
LIMITS = (0.0, 1.0)
LEVEL_BOUNDS = (1 / 6, 0.5, 5 / 6)   # L/M, M/H, H/HH: midpoints between the peaks of the risk terms
AXIS_UK = {"concentration": r"$C_g\,/\,C_g^{cr}$, частка критичної концентрації",
           "dynamics": r"$\Delta C_g\,/\,C_g^{cr}$ за $\Delta t$, частка критичної",
           "r_as_or_ir": r"$R_{AS}$ АБО $R_{IR}$, ризик 0–1", "r_pm25": r"$R_{PM2.5}$, ризик 0–1",
           "share": r"Частка неідентифікованих $N_{unk}\,/\,N$, 0–1", "intensity": "Інтенсивність руху, 0–1",
           "threat": "Рівень загрози фрагмента, 0–1", "loudness": "Гучність над фоном, дБ",
           "r1": "R1 — повітря, ризик 0–1", "r2": "R2 — відео, ризик 0–1", "r3": "R3 — звук, ризик 0–1"}
OUTPUT_UK = {"r_g": "$R_g$", "r1": "R1", "r2": "R2", "r3": "R3", "r": "R"}
TITLE_UK = {"air_lower": "Повітря, нижній рівень $R_g$", "r1": "Забруднення повітря R1", "video": "Відео R2",
            "acoustic": "Звук R3", "top": "Загальна загроза R"}
SWITCH_UK = {"true": "ACTIV = так (людей очікують)", "false": "ACTIV = ні (нікого не має бути)",
             "non_overestimating": "підхід без завищення небезпеки", "additive": "адитивний підхід"}
DIFFERENCE_CMAP = "RdBu_r"

_FN: Optional[Callable[[float, float], float]] = None
_XS: Optional[np.ndarray] = None


def _row(y: float) -> list:
    return [_FN(float(x), float(y)) for x in _XS]


def evaluate(fn: Callable[[float, float], float], xs: np.ndarray, ys: np.ndarray, workers: Optional[int] = None
             ) -> np.ndarray:
    """
    :param fn: output of the system for (x, y)
    :return: array [len(ys), len(xs)] of fn(x, y)
    """
    global _FN, _XS
    workers = workers if workers is not None else min(8, os.cpu_count() or 1)
    if workers <= 1 or len(xs) * len(ys) < 20000 or "fork" not in multiprocessing.get_all_start_methods():
        return np.array([[fn(float(x), float(y)) for x in xs] for y in ys])
    _FN, _XS = fn, np.asarray(xs)
    try:
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            rows = pool.map(_row, [float(y) for y in ys], chunksize=max(1, len(ys) // (4 * workers)))
    finally:
        _FN, _XS = None, None
    return np.array(rows)


def gradient(z: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """:return: |∇z| with both inputs scaled to their whole range (change of the output per whole input range)"""
    gy, gx = np.gradient(z, ys / (ys[-1] - ys[0]), xs / (xs[-1] - xs[0]))
    return np.hypot(gx, gy)


def heatmap(ax, z: np.ndarray, extent: Tuple[float, float, float, float], cmap: str = CMAP,
            limits: Tuple[float, float] = LIMITS, contours: Optional[Sequence[float]] = LEVEL_BOUNDS,
            contour_colour: str = "white"):
    """Smooth image of ``z`` (rows = y). Interpolation is only the drawing; contours are thin lines on top.

    :return: the image (for a colour bar)
    """
    image = ax.imshow(z, origin="lower", extent=extent, aspect="auto", cmap=cmap, vmin=limits[0], vmax=limits[1],
                      interpolation="bilinear")
    if contours:
        xs = np.linspace(extent[0], extent[1], z.shape[1])
        ys = np.linspace(extent[2], extent[3], z.shape[0])
        if float(z.min()) < max(contours) and float(z.max()) > min(contours):
            ax.contour(xs, ys, z, levels=list(contours), colors=contour_colour, linewidths=0.6, linestyles="--")
    ax.grid(False)
    return image


def surface3d(ax, xs: np.ndarray, ys: np.ndarray, z: np.ndarray, cmap: str = CMAP,
              limits: Tuple[float, float] = LIMITS):
    """A fine 3-D mesh with smooth shading and no mesh lines (the grid is thinned to at most ``MESH`` points)"""
    step = max(1, int(np.ceil((max(len(xs), len(ys)) - 1) / (MESH - 1))))
    gx, gy = np.meshgrid(xs[::step], ys[::step])
    surf = ax.plot_surface(gx, gy, z[::step, ::step], cmap=cmap, vmin=limits[0], vmax=limits[1], rstride=1,
                           cstride=1, linewidth=0, edgecolor="none", antialiased=False, shade=True)
    ax.set_zlim(*limits)
    return surf


def colourbar(fig, image, ax, label: str, **kw):
    """A continuous colour bar (no bins)"""
    bar = fig.colorbar(image, ax=ax, label=label, **kw)
    bar.outline.set_linewidth(0.5)
    return bar
