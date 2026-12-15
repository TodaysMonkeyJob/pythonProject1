"""
Figures of the short documentation of the autonomous system (``docs/system_part1_uk.md``), generated from the rule
tables and term sets of ``config/fuzzy/v2`` — never drawn by hand, so they always match the code.

    python -m tools.make_docs_figures [--out docs/figures] [--pdf]

* ``hierarchy.png`` — sensors → subsystems → top level;
* ``mf_<set>.png`` — membership functions of every input and of the risk output; ``mf_type2.png`` — a type-1 term
  and its interval type-2 footprint;
* ``rules_<system>.png`` — the rule tables as coloured matrices (the four risk colours);
* ``surface_<system>.png`` — output surfaces (copied from ``reports/v2/surfaces`` when present);
* ``threat_cube.png`` (300 dpi), ``threat_cube_slices.png``, ``threat_cube.html`` — the overall threat R for all
  4 × 4 × 4 level combinations of R1, R2, R3 (the non-overestimating approach), computed by the top level of the running
  system; ``threat_cube_slices_additive.png`` — the additive table, cells that differ marked;
  ``top_difference.png`` — R(additive) − R(non-overestimating) on continuous inputs (``tools/top_compare.py``);
* ``docs/rules.html`` (next to the figures folder) — every rule table on one page (``tools/make_rules_page.py``);
* ``example.json`` — the worked example of the document (sensor readings → R1, R2, R3 → R with the fired rules).

``--pdf`` also exports ``docs/system_part1_uk.pdf`` (headless Chrome, ``tools/logic_docs/render.py``).
"""
import argparse
import itertools
import json
import os
import shutil
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402

from core.fuzzy.membership import evaluate  # noqa: E402
from core.fuzzy.table import V2_DIR, TableFIS, TermSet, load_all  # noqa: E402

OUT = os.path.join("docs", "figures")
DOC = os.path.join("docs", "system_part1_uk.md")
LEVELS = ("L", "M", "H", "HH")
# colour-blind safe and distinct in greyscale (CIE L* ≈ 77, 93, 58, 28): teal, pale yellow, orange, dark red
COLOURS = {"L": "#7fcdbb", "M": "#ffeda0", "H": "#e6550d", "HH": "#8b0000"}
TEXT_ON = {"L": "black", "M": "black", "H": "white", "HH": "white"}
LEVEL_UK = {"L": "L — низький", "M": "M — помірний", "H": "H — високий", "HH": "HH — критичний"}
TERM_UK = {"safe": "безпечна", "moderate": "помірна", "dangerous": "небезпечна", "critical": "критична",
           "decreasing": "зменшується", "stable": "не змінюється", "increasing": "збільшується",
           "none": "немає", "somewhat": "частково", "many": "багато", "all": "всі",
           "L": "L", "M": "M", "H": "H", "HH": "HH"}
SETS = {"concentration": "Відносна концентрація C / C_кр (індекс суміші)",
        "dynamics": "Зміна індексу суміші за 60 с, частки C_кр",
        "unknown_share": "Частка неідентифікованих осіб",
        "motion": "Інтенсивність руху (частка кадру)",
        "loudness": "Гучність над фоном мікрофона, дБ",
        "threat": "Рівень загрози фрагмента мовлення",
        "risk": "Ризик (вихід кожної підсистеми)"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "savefig.bbox": "tight"})


def common(directory: str = V2_DIR) -> Dict[str, TermSet]:
    import yaml

    with open(os.path.join(directory, "common.yaml"), encoding="utf-8") as f:
        spec = yaml.safe_load(f) or {}
    return {name: TermSet.from_spec(value) for name, value in spec.items()}


# --- hierarchy, membership functions, rule matrices ------------------------------------------------------------------

def hierarchy(out: str) -> str:
    fig, ax = plt.subplots(figsize=(12, 5.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def box(x, y, w, h, text, colour):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05", fc=colour, ec="#333",
                                    lw=1))
        ax.text(x, y, text, ha="center", va="center", fontsize=9)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10, color="#555", lw=1))

    gases = [(1.2, "Задушливі гази\nCO, CO₂, H₂S", "R_AS"),
             (3.4, "Подразнювальні гази\nNH₃, NO₂, SO₂, Cl₂,\nрозчинники", "R_IR"),
             (5.6, "Тверді частинки\nPM2.5", "R_PM2.5")]
    for x, text, node in gases:
        box(x, 0.8, 2.0, 1.1, text, "#eeeeee")
        box(x, 2.5, 1.7, 0.75, f"{node}\n(12 правил)", COLOURS["L"])
        arrow(x, 1.38, x, 2.1)
        arrow(x, 2.9, 3.4 + (x - 3.4) * 0.3, 3.55)
    box(8.0, 0.8, 1.9, 1.1, "Камера:\nобличчя, рух", "#eeeeee")
    box(10.6, 0.8, 1.9, 1.1, "Мікрофон:\nгучність, слова", "#eeeeee")
    box(3.4, 3.95, 2.3, 0.75, "R1 — повітря\n(16 правил)", COLOURS["M"])
    box(8.0, 3.95, 2.3, 0.75, "R2 — відео\n(24 правила)", COLOURS["M"])
    box(10.6, 3.95, 2.3, 0.75, "R3 — звук\n(9 правил)", COLOURS["M"])
    arrow(8.0, 1.38, 8.0, 3.55)
    arrow(10.6, 1.38, 10.6, 3.55)
    box(7.0, 5.5, 5.4, 0.8, "R — загальна загроза\nодна система: R1 × R2 × R3  (64 правила)", COLOURS["H"])
    for x in (3.4, 8.0, 10.6):
        arrow(x, 4.35, 7.0 + (x - 7.0) * 0.45, 5.08)
    path = os.path.join(out, "hierarchy.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def membership(name: str, terms: TermSet, out: str) -> str:
    lo, hi = terms.universe
    x = np.linspace(lo, hi, 601)
    fig, ax = plt.subplots(figsize=(6.4, 2.4))
    palette = list(COLOURS.values()) if len(terms.terms) == 4 else ["#7fcdbb", "#fdb863", "#8b0000"]
    for (term, parts), colour in zip(terms.terms.items(), palette, strict=False):
        y = np.asarray(evaluate(parts, x), dtype=float)
        ax.plot(x, y, color="#333" if colour == COLOURS["M"] else colour, lw=1.8 if colour != COLOURS["M"] else 1.2,
                ls="--" if colour == COLOURS["M"] else "-", label=TERM_UK.get(term, term))
        ax.fill_between(x, y, color=colour, alpha=0.25)
    ax.set_ylim(0, 1.05)
    ax.set_xlim(lo, hi)
    ax.set_xlabel(SETS.get(name, name))
    ax.set_ylabel("належність μ")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.32), ncol=len(terms.terms), frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    path = os.path.join(out, f"mf_{name}.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def type2(out: str) -> str:
    """A triangular type-1 term and its interval type-2 set with an uncertain centre c ± δ (Mendel 2017), computed by
    the engine's own ``core.fuzzy.it2.term_interval``: the upper function is a trapezoid with a flat top on
    [c − δ, c + δ], the lower one the min of the triangles shifted by ±δ (apex at c, below 1)."""
    from core.fuzzy.it2 import term_interval
    from core.fuzzy.membership import parse_term

    x = np.linspace(0, 1, 601)
    a, c, b, delta = 0.2, 0.5, 0.8, 0.1
    parts = parse_term(["tri", a, c, b])
    type1 = np.asarray(evaluate(parts, x), dtype=float)
    lower, upper = (np.array(v) for v in zip(*(term_interval(parts, float(v), delta, 0.0, 1.0) for v in x),
                                             strict=True))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.0), sharey=True)
    axes[0].plot(x, type1, color="#333", lw=2)
    axes[0].fill_between(x, type1, color=COLOURS["L"], alpha=0.4)
    axes[0].set_title("тип 1: одна належність для кожного x", fontsize=9)
    axes[0].set_xticks([a, c, b], ["a", "c", "b"])
    axes[1].fill_between(x, lower, upper, color=COLOURS["H"], alpha=0.35, label="слід невизначеності")
    axes[1].plot(x, upper, color="#8b0000", lw=1.6, label="верхня функція")
    axes[1].plot(x, lower, color="#333", lw=1.4, ls="--", label="нижня функція")
    axes[1].plot(x, type1, color="#555", lw=0.8, ls=":", label="тип 1")
    for v in (c - delta, c + delta):
        axes[1].axvline(v, color="#888", lw=0.6, ls=":")
    axes[1].set_xticks([c - delta, c, c + delta], ["c − δ", "c", "c + δ"])
    axes[1].set_title("інтервальний тип 2: центр c відомий з точністю ±δ", fontsize=9)
    axes[1].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, frameon=False)
    for ax in axes:
        ax.set_ylim(0, 1.08)
        ax.set_xlim(0, 1)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("μ")
    path = os.path.join(out, "mf_type2.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def matrix(fis: TableFIS, out: str, name: str, switch: Any = None, title: str = "") -> str:
    table = fis.table_for(switch)
    rows = list(fis.inputs[table.rows].terms.terms)
    cols = list(fis.inputs[table.cols].terms.terms)
    fig, ax = plt.subplots(figsize=(1.1 * len(cols) + 1.6, 0.75 * len(rows) + 1.2))
    for r, row in enumerate(table.cells):
        for c, cell in enumerate(row):
            ax.add_patch(plt.Rectangle((c, len(rows) - 1 - r), 0.96, 0.96, color=COLOURS[cell]))
            ax.text(c + 0.48, len(rows) - 1 - r + 0.48, cell, ha="center", va="center", fontsize=11,
                    fontweight="bold", color=TEXT_ON[cell])
    ax.set_xlim(0, len(cols))
    ax.set_ylim(0, len(rows))
    ax.set_xticks([c + 0.48 for c in range(len(cols))], [TERM_UK.get(t, t) for t in cols], fontsize=8)
    ax.set_yticks([len(rows) - 1 - r + 0.48 for r in range(len(rows))], [TERM_UK.get(t, t) for t in rows],
                  fontsize=8)
    ax.set_xlabel(fis.input_label(table.cols) or table.cols, fontsize=9)
    ax.set_ylabel(fis.input_label(table.rows) or table.rows, fontsize=9)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    if title:
        ax.set_title(title, fontsize=10)
    path = os.path.join(out, f"rules_{name}.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def surfaces(out: str, source: str = os.path.join("reports", "v2", "surfaces")) -> List[str]:
    copied = []
    if os.path.isdir(source):
        for name in sorted(os.listdir(source)):
            if name.endswith(".png"):
                shutil.copyfile(os.path.join(source, name), os.path.join(out, f"surface_{name}"))
                copied.append(os.path.join(out, f"surface_{name}"))
    return copied


# --- the threat cube -------------------------------------------------------------------------------------------------

def cube_cells(directory: str = V2_DIR, table: Optional[str] = None) -> List[Dict[str, str]]:
    """:return: the overall threat for every level of R1, R2, R3 — the running top level (``TopLevelV2.combine``)
    with each subsystem fully at its level; ``table``: non_overestimating | additive (default: the one of top.yaml)"""
    from modules.hfs.v2.hierarchy import Hierarchy
    from modules.hfs.v2.top import TopLevelV2

    top = TopLevelV2(Hierarchy(directory), directory, table)
    points = top.fis.term_points()
    cells = []
    for r1, r2, r3 in itertools.product(LEVELS, repeat=3):
        nodes = {k: {"value": points[t], "term": t, "value_up": points[t]} for k, t in (("r1", r1), ("r2", r2),
                                                                                        ("r3", r3))}
        decision = top.combine(nodes)
        cells.append({"r1": r1, "r2": r2, "r3": r3, "r": decision["term"]})
    return cells


def cube_png(cells: Sequence[Dict[str, str]], out: str, name: str = "threat_cube",
             title: str = "Куб загрози: R для всіх 64 поєднань рівнів R1, R2, R3") -> str:
    """64 semi-transparent cubes with gaps, coloured by the overall threat R; three-quarter view"""
    gap = 0.4                                   # wide gaps: the inner cells stay visible
    fig = plt.figure(figsize=(9.5, 7.5))
    ax = fig.add_subplot(projection="3d")
    for cell in cells:
        i, j, k = (LEVELS.index(cell[key]) for key in ("r1", "r2", "r3"))
        lo, size = np.array([i, j, k]) + gap / 2, 1 - gap
        xx, yy, zz = np.meshgrid(*([v, v + size] for v in lo), indexing="ij")
        colour = np.empty((1, 1, 1), dtype=object)
        colour[0, 0, 0] = matplotlib.colors.to_rgba(COLOURS[cell["r"]], 0.7 if cell["r"] != "HH" else 0.38)
        ax.voxels(xx, yy, zz, np.ones((1, 1, 1), dtype=bool), facecolors=colour,
                  edgecolor=(0.25, 0.25, 0.25, 0.6), linewidth=0.4)
    ticks = [t + 0.5 for t in range(len(LEVELS))]
    ax.set_xticks(ticks, LEVELS)
    ax.set_yticks(ticks, LEVELS)
    ax.set_zticks(ticks, LEVELS)
    ax.set_xlabel("R1 — повітря", labelpad=6)
    ax.set_ylabel("R2 — відео", labelpad=6)
    ax.set_zlabel("R3 — звук", labelpad=6)
    ax.view_init(elev=22, azim=-55)
    ax.set_box_aspect((1, 1, 1))
    fig.legend(handles=[Patch(facecolor=COLOURS[t], edgecolor="#333", label=LEVEL_UK[t]) for t in LEVELS],
               title="загальна загроза R", loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=4, fontsize=9)
    ax.set_title(title, fontsize=11)
    path = os.path.join(out, f"{name}.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def cube_slices(cells: Sequence[Dict[str, str]], out: str, name: str = "threat_cube_slices",
                against: Optional[Sequence[Dict[str, str]]] = None) -> str:
    """Four 4 × 4 slices (one per level of R3); ``against``: cells of another table — where it differs, its term is
    written under this one's"""
    by = {(c["r1"], c["r2"], c["r3"]): c["r"] for c in cells}
    other = {(c["r1"], c["r2"], c["r3"]): c["r"] for c in against or []}
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2), gridspec_kw={"wspace": 0.45})
    for ax, r3 in zip(axes, LEVELS, strict=True):
        for i, r1 in enumerate(LEVELS):
            for j, r2 in enumerate(LEVELS):
                term = by[(r1, r2, r3)]
                ax.add_patch(plt.Rectangle((i, j), 0.95, 0.95, color=COLOURS[term]))
                differs = other and other[(r1, r2, r3)] != term
                ax.text(i + 0.475, j + (0.6 if differs else 0.475), term, ha="center", va="center", fontsize=10,
                        fontweight="bold", color=TEXT_ON[term])
                if differs:
                    ax.text(i + 0.475, j + 0.25, f"S: {other[(r1, r2, r3)]}", ha="center", va="center",
                            fontsize=7.5, color=TEXT_ON[term])
                    ax.add_patch(plt.Rectangle((i + 0.03, j + 0.03), 0.89, 0.89, fill=False, ec="black", lw=1.6,
                                               ls="--"))
        ax.set_xlim(0, 4)
        ax.set_ylim(0, 4)
        ax.set_xticks([t + 0.475 for t in range(4)], LEVELS)
        ax.set_yticks([t + 0.475 for t in range(4)], LEVELS)
        ax.set_xlabel("R1 — повітря")
        ax.set_ylabel("R2 — відео")
        ax.set_title(f"R3 (звук) = {r3}")
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.legend(handles=[Patch(facecolor=COLOURS[t], edgecolor="#333", label=LEVEL_UK[t]) for t in LEVELS],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.16), frameon=False)
    path = os.path.join(out, f"{name}.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


CUBE_HTML = """<!DOCTYPE html>
<html lang="uk"><head><meta charset="utf-8"><title>Куб загрози</title>
<style>body{font-family:system-ui,sans-serif;margin:16px;color:#222}canvas{border:1px solid #ccc;cursor:grab}
#tip{position:absolute;pointer-events:none;background:#fff;border:1px solid #888;padding:4px 8px;font-size:13px;
display:none;border-radius:4px}.legend span{display:inline-block;width:14px;height:14px;margin:0 4px 0 12px;
border:1px solid #333;vertical-align:middle}</style></head><body>
<h3>Куб загрози: R для всіх 64 поєднань рівнів R1 (повітря), R2 (відео), R3 (звук)</h3>
<p>Перетягніть мишею, щоб обертати; наведіть на кубик, щоб побачити R1, R2, R3 → R.</p>
<div class="legend">__LEGEND__</div>
<canvas id="c" width="760" height="620"></canvas><div id="tip"></div>
<script>
const CELLS = __CELLS__, COL = __COLOURS__, LV = ["L","M","H","HH"];
const cv = document.getElementById("c"), g = cv.getContext("2d"), tip = document.getElementById("tip");
let yaw = -0.95, pitch = 0.42, drag = null, hover = null;
const S = 70, GAP = 0.18;
function rot(p){ // p: [x,y,z] in cube units centred at 0
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  let x = p[0]*cy - p[1]*sy, y = p[0]*sy + p[1]*cy, z = p[2];
  let y2 = y*cp - z*sp, z2 = y*sp + z*cp;
  return [cv.width/2 + x*S, cv.height/2 - z2*S, y2];
}
const FACES = [[0,1,3,2],[4,5,7,6],[0,1,5,4],[2,3,7,6],[0,2,6,4],[1,3,7,5]];
function corners(i,j,k){const o=[i-2+GAP/2,j-2+GAP/2,k-2+GAP/2], s=1-GAP, out=[];
  for(let a=0;a<2;a++)for(let b=0;b<2;b++)for(let c=0;c<2;c++)out.push([o[0]+a*s,o[1]+b*s,o[2]+c*s]);
  return [out[0],out[4],out[2],out[6],out[1],out[5],out[3],out[7]];}
function draw(){
  g.clearRect(0,0,cv.width,cv.height);
  const polys = [];
  CELLS.forEach((c,n)=>{const i=LV.indexOf(c.r1), j=LV.indexOf(c.r2), k=LV.indexOf(c.r3);
    const pts = corners(i,j,k).map(rot);
    FACES.forEach(f=>{const q=f.map(v=>pts[v]); polys.push({q, d:q.reduce((s,p)=>s+p[2],0)/4, c, n});});});
  polys.sort((a,b)=>b.d-a.d);
  polys.forEach(p=>{g.beginPath(); p.q.forEach((v,ix)=>ix?g.lineTo(v[0],v[1]):g.moveTo(v[0],v[1])); g.closePath();
    g.globalAlpha = hover===p.n ? 0.95 : 0.45; g.fillStyle = COL[p.c.r]; g.fill();
    g.globalAlpha = 0.7; g.strokeStyle = hover===p.n ? "#000" : "#444"; g.stroke();});
  g.globalAlpha = 1; g.fillStyle = "#222"; g.font = "13px system-ui";
  const axes = [["R1 — повітря",[2.6,-2,-2]],["R2 — відео",[-2,2.6,-2]],["R3 — звук",[-2,-2,2.7]]];
  axes.forEach(([t,p])=>{const q=rot(p); g.fillText(t,q[0],q[1]);});
  LV.forEach((l,ix)=>{[[ix-1.5,-2.35,-2.2],[-2.35,ix-1.5,-2.2],[-2.35,-2.35,ix-1.5]].forEach(p=>{const q=rot(p);
    g.fillText(l,q[0]-6,q[1]+4);});});
}
function pick(mx,my){let best=null,bd=1e9;
  CELLS.forEach((c,n)=>{const i=LV.indexOf(c.r1), j=LV.indexOf(c.r2), k=LV.indexOf(c.r3);
    const p = rot([i-1.5,j-1.5,k-1.5]); const d=Math.hypot(p[0]-mx,p[1]-my) - p[2]*2;
    if(Math.hypot(p[0]-mx,p[1]-my) < S*0.45 && d<bd){bd=d;best=n;}});return best;}
cv.onmousedown=e=>{drag=[e.clientX,e.clientY];cv.style.cursor="grabbing";};
window.onmouseup=()=>{drag=null;cv.style.cursor="grab";};
cv.onmousemove=e=>{const r=cv.getBoundingClientRect();
  if(drag){yaw+=(e.clientX-drag[0])*0.01;pitch=Math.max(-1.4,Math.min(1.4,pitch+(e.clientY-drag[1])*0.01));
    drag=[e.clientX,e.clientY];}
  hover = pick(e.clientX-r.left,e.clientY-r.top);
  if(hover!==null){const c=CELLS[hover]; tip.style.display="block"; tip.style.left=(e.pageX+12)+"px";
    tip.style.top=(e.pageY+12)+"px"; tip.textContent=`R1=${c.r1}, R2=${c.r2}, R3=${c.r3} → R=${c.r}`;}
  else tip.style.display="none"; draw();};
draw();
</script></body></html>
"""


def cube_html(cells: Sequence[Dict[str, str]], out: str, name: str = "threat_cube") -> str:
    legend = "".join(f'<span style="background:{COLOURS[t]}"></span>{LEVEL_UK[t]}' for t in LEVELS)
    html = (CUBE_HTML.replace("__CELLS__", json.dumps(list(cells))).replace("__COLOURS__", json.dumps(COLOURS))
            .replace("__LEGEND__", legend))
    path = os.path.join(out, f"{name}.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path


# --- the worked example ----------------------------------------------------------------------------------------------

EXAMPLE = {
    "readings": [{"gas": "ammonia", "concentration": 90, "unit": "ppm", "device": "ec-1"},
                 {"gas": "carbon_monoxide", "concentration": 100, "unit": "ppm", "device": "ec-1"},
                 {"gas": "pm2_5", "concentration": 20, "unit": "ug_m3", "device": "pm"}],
    "video": {"share": 1.0, "intensity": 0.12, "activ": False},
    "speech": {"text": "Хто тут? Тікайте!", "loudness_db": 22.0},
}


def example(directory: str = V2_DIR) -> Dict[str, Any]:
    """:return: the document's worked example through the running V2 systems (air, video, sound, top level)"""
    from modules.audio.keywords import DangerWords
    from modules.hfs.gas_normalize import GasTable
    from modules.hfs.v2.air import AirPollution
    from modules.hfs.v2.hierarchy import Hierarchy
    from modules.hfs.v2.top import TopLevelV2

    hierarchy = Hierarchy(directory)
    systems = load_all(directory)
    air = AirPollution(Hierarchy(directory), GasTable.load(os.path.join("config", "gases.yaml")))
    by_device: Dict[str, List[Dict[str, Any]]] = {}
    for r in EXAMPLE["readings"]:
        by_device.setdefault(r["device"], []).append({k: r[k] for k in ("gas", "concentration", "unit")})
    for device, readings in by_device.items():
        air.observe("lab", device, {"readings": readings}, 0)
    air_result = air.evaluate("lab", 0)
    video = systems["video"].infer(EXAMPLE["video"])
    threat = DangerWords.load({"db": None}).threat(EXAMPLE["speech"]["text"])
    sound = systems["acoustic"].infer({"threat": threat["threat"], "loudness": EXAMPLE["speech"]["loudness_db"]})

    def up(name, result):
        return {**result, "value_up": hierarchy.pass_value(systems[name], result["value"], result)}

    nodes = {"r1": air_result["r1"], "r2": up("video", video), "r3": up("acoustic", sound)}
    top = TopLevelV2(hierarchy, directory, "non_overestimating").combine(nodes)
    additive = TopLevelV2(hierarchy, directory, "additive").combine(nodes)

    def fired(result, n=3):
        return [{"rule": f["text"], "strength": round(f["strength"], 2)} for f in (result.get("fired") or [])[:n]]

    return {"inputs": {k: round(v, 3) for k, v in air_result["inputs"].items() if isinstance(v, (int, float))},
            "air_nodes": {k: {"value": round(v["value"], 3), "term": v["term"]}
                          for k, v in (air_result.get("nodes") or {}).items() if v},
            "r1": {"value": round(air_result["r1"]["value"], 3), "term": air_result["r1"]["term"],
                   "fired": fired(air_result["r1"])},
            "r2": {"value": round(video["value"], 3), "term": video["term"], "fired": fired(video)},
            "threat": threat["threat"], "words": threat["words"], "dangerous": threat["dangerous"],
            "r3": {"value": round(sound["value"], 3), "term": sound["term"], "fired": fired(sound)},
            "up": {k: {"value": round(nodes[k]["value_up"], 3),
                       "degrees": {t: round(v, 2) for t, v in
                                   systems["top"].output.degrees(nodes[k]["value_up"]).items() if v > 0}}
                   for k in ("r1", "r2", "r3")},
            "r": {"value": round(top["overall"], 3), "term": top["term"],
                  "fired": fired({"fired": top["fired"]["r"]}, 4)},
            "r_additive": {"value": round(additive["overall"], 3), "term": additive["term"]},
            "chain": top["chain_text"]}


# --- all ---------------------------------------------------------------------------------------------------------

def build(out: str = OUT, directory: str = V2_DIR) -> Dict[str, Any]:
    os.makedirs(out, exist_ok=True)
    systems = load_all(directory)
    files = [hierarchy(out), type2(out)]
    files += [membership(name, terms, out) for name, terms in common(directory).items() if name in SETS]
    files += [matrix(systems["air_lower"], out, "air_lower", title="R_AS, R_IR, R_PM2.5 (12 правил)"),
              matrix(systems["r1"], out, "r1", title="R1 — повітря (16 правил)"),
              matrix(systems["video"], out, "video_true", "true", title="R2, ACTIV = так (людей очікують)"),
              matrix(systems["video"], out, "video_false", "false", title="R2, ACTIV = ні (нікого не має бути)"),
              matrix(systems["acoustic"], out, "acoustic", title="R3 — звук (9 правил)"),
              ]
    files += surfaces(out)
    cells = cube_cells(directory, "non_overestimating")
    additive = cube_cells(directory, "additive")
    files += [cube_png(cells, out), cube_slices(cells, out), cube_html(cells, out),
              cube_slices(additive, out, "threat_cube_slices_additive", against=cells)]
    from tools.top_compare import difference_figure

    files.append(difference_figure(out, directory))
    from tools.make_rules_page import write as rules_page

    files.append(rules_page(os.path.join(os.path.dirname(out.rstrip(os.sep)) or ".", "rules.html"), directory))
    worked = example(directory)
    with open(os.path.join(out, "example.json"), "w", encoding="utf-8") as f:
        json.dump(worked, f, ensure_ascii=False, indent=1)
    files.append(os.path.join(out, "example.json"))
    return {"files": files, "cells": cells, "example": worked}


def export_pdf(doc: str = DOC) -> str:
    """docs/system_part1_uk.md → .pdf next to it (headless Chrome); '' when Chrome is not installed"""
    from tools.logic_docs import render
    from tools.logic_docs.build import markdown_blocks

    with open(doc, encoding="utf-8") as f:
        text = f.read()
    base = os.path.dirname(doc)
    blocks = markdown_blocks(text, base)
    html_path = os.path.splitext(doc)[0] + ".html"
    page = render.to_html(blocks, "Автономна система безпеки — частина 1")
    # a short document: sections run on (no page per section), figures a little smaller
    page = page.replace("page-break-before: always;", "page-break-before: auto;", 1)
    page = page.replace("figure img { max-width: 100%; }", "figure img { max-width: 78%; }", 1)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(page)
    pdf_path = os.path.splitext(doc)[0] + ".pdf"
    ok = render.html_to_pdf(html_path, pdf_path)
    os.remove(html_path)
    return pdf_path if ok else ""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default=OUT)
    parser.add_argument("--pdf", action="store_true", help=f"also export {DOC} to PDF")
    args = parser.parse_args(argv)
    result = build(args.out)
    print(f"{len(result['files'])} files → {args.out}")
    print(json.dumps(result["example"]["r"], ensure_ascii=False), result["example"]["chain"])
    if args.pdf:
        print(export_pdf() or "PDF not exported: headless Chrome not found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
