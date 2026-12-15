"""
T1 (TOD-73) Monte Carlo: inputs drawn at random over the whole input ranges straight into the decision core (the V2
hierarchy ``Hierarchy.evaluate`` → both ``TopLevelV2`` tables), including combinations that cannot happen (a rise
with no gas, motion with nobody in view).

* ``uniform`` — every input uniform over its universe, ACTIV a coin;
* ``realistic`` — 85 % calm (gas near clean background, few people, quiet), 5 % each a gas / camera / sound event
  in one subsystem; drawn from Beta distributions.

Safety (TOD-53) is applied as in operation when a mixture index reaches 1 (one gas per type at C_cr).
Checks: distribution of R and the share of each level; monotonicity — every input raised by 1 % of its range must not
lower R (all inputs are "more = more danger"; ACTIV excluded); jumps — a 1 % change that moves R by more than
``JUMP`` (0.15 = almost half a level).
"""
from typing import Any, Dict, List, Optional

import numpy as np

from modules.hfs.v2.hierarchy import Hierarchy
from modules.hfs.v2.top import ORDER, TABLES, TopLevelV2
from tests.campaign.common import V2

RANGES = {"x_as": (0.0, 1.2), "d_as": (-1.0, 1.0), "x_ir": (0.0, 1.2), "d_ir": (-1.0, 1.0),
          "x_pm25": (0.0, 1.2), "d_pm25": (-1.0, 1.0), "p_unknown": (0.0, 1.0), "m_motion": (0.0, 1.0),
          "t_threat": (0.0, 1.0), "l_loudness": (0.0, 40.0)}
INPUTS = list(RANGES)
EPS = 0.01
JUMP = 0.15
MONO_TOL = 1e-3


class Core:
    """The decision core of the V2 hierarchy for direct inputs."""

    def __init__(self, directory: str = V2):
        self.hierarchy = Hierarchy(directory)
        self.tops = {t: TopLevelV2(self.hierarchy, directory, t) for t in TABLES}

    def decide(self, x: Dict[str, Any]) -> Dict[str, Any]:
        measured = {k: x.get(k) for k in INPUTS}
        nodes = self.hierarchy.evaluate(measured, {"activ": bool(x.get("activ", True))})
        safety = {"critical": True, "explosive": False, "text": "C ≥ C_cr"} if any(
            (x.get(k) or 0) >= 1.0 for k in ("x_as", "x_ir", "x_pm25")) else None
        out = {"r1": nodes.get("r1"), "r2": nodes.get("r2"), "r3": nodes.get("r3")}
        decisions = {t: top.combine(out, safety) for t, top in self.tops.items()}
        return {"nodes": out, "decisions": decisions}


def draw(rng: np.random.Generator, n: int, kind: str) -> List[Dict[str, Any]]:
    if kind == "uniform":
        cols = {k: rng.uniform(lo, hi, n) for k, (lo, hi) in RANGES.items()}
    else:
        cols = {"x_as": rng.beta(1.2, 25, n) * 1.2, "x_ir": rng.beta(1.2, 25, n) * 1.2,
                "x_pm25": rng.beta(1.5, 20, n) * 1.2, "p_unknown": np.where(rng.random(n) < 0.8, 0.0,
                                                                           rng.random(n)),
                "m_motion": rng.beta(1.2, 12, n), "t_threat": np.where(rng.random(n) < 0.9, 0.0, rng.beta(2, 3, n)),
                "l_loudness": rng.gamma(2.0, 3.0, n).clip(0, 40)}
        event = rng.choice(4, size=n, p=[0.85, 0.05, 0.05, 0.05])   # 0 = calm; 1 gas, 2 camera, 3 sound event
        hot = rng.random(n)
        cols["x_ir"] = np.where(event == 1, hot * 1.2, cols["x_ir"])
        cols["m_motion"] = np.where(event == 2, hot, cols["m_motion"])
        cols["p_unknown"] = np.where(event == 2, rng.random(n), cols["p_unknown"])
        cols["t_threat"] = np.where(event == 3, hot, cols["t_threat"])
        cols["l_loudness"] = np.where(event == 3, rng.uniform(5, 40, n), cols["l_loudness"])
        for g in ("as", "ir", "pm25"):
            cols[f"d_{g}"] = np.clip(rng.normal(0, 0.03, n) + np.where(event == 1, hot * 0.3, 0), -1, 1)
    activ = rng.random(n) < 0.5
    return [{**{k: round(float(v[i]), 5) for k, v in cols.items()}, "activ": bool(activ[i])} for i in range(n)]


def run(rng: np.random.Generator, n_uniform: int, n_realistic: int, n_mono: int) -> Dict[str, Any]:
    core = Core()
    rows: List[Dict[str, Any]] = []
    for kind, n in (("uniform", n_uniform), ("realistic", n_realistic)):
        for x in draw(rng, n, kind):
            d = core.decide(x)
            row = {"dist": kind, **x}
            for k in ("r1", "r2", "r3"):
                row[k] = d["nodes"][k]["value"] if d["nodes"][k] else None
            for t in TABLES:
                row[f"r_{t}"] = d["decisions"][t]["overall"]
                row[f"term_{t}"] = d["decisions"][t]["term"]
            rows.append(row)
    mono = monotonicity(core, rng, rows, n_mono)
    return {"rows": rows, **mono}


def monotonicity(core: Core, rng: np.random.Generator, rows: List[Dict[str, Any]], n: int) -> Dict[str, Any]:
    """:return: {violations: [...], jumps: [...], checked: n × inputs} for a random subsample"""
    idx = rng.choice(len(rows), size=min(n, len(rows)), replace=False)
    violations, jumps = [], []
    for i in idx:
        base = {k: rows[i][k] for k in (*INPUTS, "activ")}
        before = {t: rows[i][f"r_{t}"] for t in TABLES}
        for name in INPUTS:
            lo, hi = RANGES[name]
            step = EPS * (hi - lo)
            if base[name] + step > hi:
                continue
            d = core.decide({**base, name: base[name] + step})
            for t in TABLES:
                after = d["decisions"][t]["overall"]
                delta = after - before[t]
                item = {"table": t, "input": name, "value": base[name], "delta_r": round(delta, 4),
                        "r_before": before[t], "r_after": after, **{k: base[k] for k in (*INPUTS, "activ")}}
                if delta < -MONO_TOL:
                    violations.append(item)
                if abs(delta) > JUMP:
                    jumps.append(item)
    return {"violations": violations, "jumps": jumps, "checked": len(idx) * len(INPUTS)}


def summary(result: Dict[str, Any]) -> Dict[str, Any]:
    rows = result["rows"]
    out: Dict[str, Any] = {"samples": len(rows), "checked": result["checked"]}
    for dist in ("uniform", "realistic"):
        part = [r for r in rows if r["dist"] == dist]
        for t in TABLES:
            terms = [r[f"term_{t}"] for r in part]
            values = np.array([r[f"r_{t}"] for r in part])
            out[f"{dist}_{t}"] = {"n": len(part), **{lv: round(terms.count(lv) / len(part), 4) for lv in ORDER},
                                  "alarm_share": round(sum(x in ("H", "HH") for x in terms) / len(part), 4),
                                  "mean": round(float(values.mean()), 4),
                                  "p05": round(float(np.percentile(values, 5)), 4),
                                  "p95": round(float(np.percentile(values, 95)), 4)}
    for t in TABLES:
        v = [x for x in result["violations"] if x["table"] == t]
        j = [x for x in result["jumps"] if x["table"] == t]
        out[f"monotonic_{t}"] = {"violations": len(v), "worst": round(min((x["delta_r"] for x in v), default=0.0), 4),
                                 "by_input": {k: sum(x["input"] == k for x in v) for k in INPUTS},
                                 "jumps": len(j), "largest_jump": round(max((abs(x["delta_r"]) for x in j),
                                                                            default=0.0), 4),
                                 "jumps_by_input": {k: sum(x["input"] == k for x in j) for k in INPUTS}}
    return out


def plot(path: str, result: Dict[str, Any]) -> Optional[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = result["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
    bins = np.linspace(0, 1, 51)
    for ax, dist in zip(axes, ("uniform", "realistic"), strict=True):
        for t, colour in (("non_overestimating", "#e6550d"), ("additive", "#3182bd")):
            values = [r[f"r_{t}"] for r in rows if r["dist"] == dist]
            ax.hist(values, bins=bins, histtype="step", linewidth=1.6, color=colour,
                    label={"non_overestimating": "підхід без завищення небезпеки", "additive": "адитивний підхід"}[t])
        for b in (1 / 6, 0.5, 5 / 6):
            ax.axvline(b, color="#999", linewidth=0.8, linestyle=":")
        ax.set_title({"uniform": "рівномірний розподіл входів", "realistic": "реалістичний розподіл входів"}[dist],
                     fontsize=10)
        ax.set_xlabel("R")
        ax.set_ylabel("кількість зразків")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
