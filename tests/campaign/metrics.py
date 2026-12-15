"""
T1 (TOD-73) metrics of labelled scenarios: accuracy, confusion matrix L / M / H / HH, missed threats (expected H / HH,
got L / M), false alarms (expected L / M, got H / HH), decision delay (s from the event start to the first H / HH) —
per top table; and the Monte Carlo checks (distribution, monotonicity, jumps).
"""
from typing import Any, Dict, List, Optional

import numpy as np

from modules.hfs.v2.top import ORDER, TABLES

ALARM = ("H", "HH")


def confusion(truth: List[str], pred: List[str]) -> List[List[int]]:
    """:return: rows = expected L … HH, columns = got L … HH"""
    m = [[0] * len(ORDER) for _ in ORDER]
    for t, p in zip(truth, pred, strict=True):
        m[ORDER.index(t)][ORDER.index(p)] += 1
    return m


def macro_f1(truth: List[str], pred: List[str]) -> float:
    scores = []
    for level in ORDER:
        tp = sum(t == level and p == level for t, p in zip(truth, pred, strict=True))
        fp = sum(t != level and p == level for t, p in zip(truth, pred, strict=True))
        fn = sum(t == level and p != level for t, p in zip(truth, pred, strict=True))
        if tp + fp + fn == 0:
            continue
        scores.append(2 * tp / (2 * tp + fp + fn))
    return round(float(np.mean(scores)), 4) if scores else 0.0


def scores(results: List[Dict[str, Any]], table: str, key: str = "predicted") -> Dict[str, Any]:
    """:param key: predicted (the highest level of any decision step) | sustained (held ≥ 3 steps in a row)"""
    rows = [{**r, "predicted": r[key]} for r in results if r.get("expected") and r[key].get(table)]
    truth = [r["expected"] for r in rows]
    pred = [r["predicted"][table] for r in rows]
    missed = [r["id"] for r in rows if r["expected"] in ALARM and r["predicted"][table] not in ALARM]
    false = [r["id"] for r in rows if r["expected"] not in ALARM and r["predicted"][table] in ALARM]
    above = [r["id"] for r in rows if ORDER.index(r["predicted"][table]) > ORDER.index(r["expected"])]
    below = [r["id"] for r in rows if ORDER.index(r["predicted"][table]) < ORDER.index(r["expected"])]
    delays = [r["delay_s"][table] for r in rows if r["expected"] in ALARM and r.get("event_start_s") is not None
              and r["delay_s"].get(table) is not None]
    n_alarm = sum(t in ALARM for t in truth)
    return {"n": len(rows), "accuracy": round(float(np.mean(np.array(truth) == np.array(pred))), 4) if rows else None,
            "macro_f1": macro_f1(truth, pred), "confusion": confusion(truth, pred),
            "missed_threats": len(missed), "missed_ids": missed, "n_threats": n_alarm,
            "false_alarms": len(false), "false_alarm_ids": false, "n_calm": len(rows) - n_alarm,
            "above": len(above), "below": len(below), "above_ids": above, "below_ids": below,
            "missed_hh": sum(r["expected"] == "HH" and r["predicted"][table] != "HH" for r in rows),
            "delay_mean_s": round(float(np.mean(delays)), 2) if delays else None,
            "delay_median_s": round(float(np.median(delays)), 2) if delays else None,
            "delay_max_s": round(float(np.max(delays)), 2) if delays else None,
            "delay_n": len(delays)}


def all_scores(results: List[Dict[str, Any]], key: str = "predicted") -> Dict[str, Dict[str, Any]]:
    names = list(results[0][key]) if results else list(TABLES)
    return {t: scores(results, t, key) for t in names}


def score_rows(name: str, s: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for table, v in s.items():
        out.append({"set": name, "table": table, **{k: v[k] for k in (
            "n", "accuracy", "macro_f1", "missed_threats", "n_threats", "false_alarms", "n_calm", "above", "below",
            "missed_hh", "delay_mean_s", "delay_median_s", "delay_max_s")}})
    return out


def confusion_rows(name: str, s: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for table, v in s.items():
        for i, level in enumerate(ORDER):
            out.append({"set": name, "table": table, "expected": level,
                        **{f"got_{g}": v["confusion"][i][j] for j, g in enumerate(ORDER)}})
    return out


def plot_confusion(path: str, s: Dict[str, Dict[str, Any]], title: str) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(s), figsize=(4.2 * len(s), 3.8))
    for ax, (table, v) in zip(np.atleast_1d(axes), s.items(), strict=True):
        m = np.array(v["confusion"])
        ax.imshow(m, cmap="Blues")
        for i in range(len(ORDER)):
            for j in range(len(ORDER)):
                ax.text(j, i, str(m[i, j]), ha="center", va="center",
                        color="white" if m[i, j] > m.max() / 2 else "black", fontsize=11)
        ax.set_xticks(range(len(ORDER)), ORDER)
        ax.set_yticks(range(len(ORDER)), ORDER)
        ax.set_xlabel("рівень системи")
        ax.set_ylabel("очікуваний рівень")
        name = {"non_overestimating": "підхід без завищення небезпеки",
                "additive": "адитивний підхід"}.get(table, table)
        ax.set_title(f"{name}: точність {v['accuracy']:.2f}" if v["accuracy"] is not None else name, fontsize=10)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def level_share(values: List[Optional[str]]) -> Dict[str, float]:
    known = [v for v in values if v]
    return {t: round(sum(v == t for v in known) / len(known), 4) if known else 0.0 for t in ORDER}
