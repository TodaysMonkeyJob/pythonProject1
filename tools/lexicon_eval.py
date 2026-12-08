"""
L1 (TOD-63) evaluation of the danger-word lexicon: does a fragment contain danger?

    python -m tools.lexicon_eval [--out reports/lexicon] [--seed 42] [--sample 2000]

Sets (labelled sentences; the downloaded ones live in git-ignored ``data/lexicon/raw/eval/``,
``python -m tools.lexicon_eval --fetch``):

* own — ``data/lexicon/eval_own.csv``: 100 Ukrainian + 50 English household sentences (half emergencies, half calm
  speech with words that look dangerous: «ніж» = than, «вогонь» = great, "this song is fire");
* objects — ``data/lexicon/eval_objects.csv``: 10 Ukrainian life threats per object (warehouse, school, hospital,
  police, fire station, street, home) → recall per object. Written together with the object categories of the
  lexicon: a smoke test, not an unbiased estimate;
* ThreatCore (Bruni et al. 2026, EN): explicit + implicit threats vs non-threats, also explicit only;
* EmoBench-UA test (Dementieva et al. 2025, UK): the Fear label vs the rest — fear in written posts, not emergencies:
  a loose proxy, reported for completeness;
* Ukrainian toxicity corpus (ukr-detect, 2024): toxic vs not — swearing is not danger, so the share of toxic texts
  flagged shows how often the lexicon mistakes insults for danger.

Prediction = the lexicon finds at least one danger word / phrase (t_basic > 0) → precision / recall / F1. The degree
d only matters through the weighted threat, so the sensitivity runs (α = 0.3 / 0.5 / 0.7, unequal level spacing
0.1 / 0.4 / 0.7 / 1.0, negation on) report the ROC AUC of t_weighted and the share of own sentences whose acoustic R3
level (``config/fuzzy/v2/acoustic.yaml`` at a medium loudness) changes against the default.
"""
import argparse
import csv
import json
import os
import random
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

from modules.audio.lexicon import DEFAULT_SEED, Lexicon

RAW = os.path.join("data", "lexicon", "raw", "eval")
OWN = os.path.join("data", "lexicon", "eval_own.csv")
OBJECTS = os.path.join("data", "lexicon", "eval_objects.csv")
DATASETS = {
    "emobench_ua_test.tsv": "https://huggingface.co/datasets/ukr-detect/ukr-emotions-binary/resolve/main/test.tsv",
    "ukr_toxicity.tsv": "https://huggingface.co/datasets/ukr-detect/ukr-toxicity-dataset/resolve/main/train.tsv",
    "threatcore.csv": "https://raw.githubusercontent.com/DavideBruni/ThreatCore/main/ThreatCore_data.csv",
}
VARIANTS = {
    "default (α 0.5, equal levels)": {},
    "α 0.3": {"alpha": 0.3},
    "α 0.7": {"alpha": 0.7},
    "unequal levels 0.1 / 0.4 / 0.7 / 1.0": {"levels": {"L": 0.1, "M": 0.4, "H": 0.7, "HH": 1.0}},
    "negation on (× 0.3)": {"negation": True},
    "fuzzy on (edit distance 1)": {"fuzzy": True},
}
LOUDNESS_DB = 15.0          # a medium loudness above the background for the R3 level comparison


def fetch(raw: str = RAW) -> None:
    os.makedirs(raw, exist_ok=True)
    for name, url in DATASETS.items():
        path = os.path.join(raw, name)
        if not os.path.exists(path):
            print(f"download {url}")
            urllib.request.urlretrieve(url, path)


def read_sets(raw: str = RAW, own: str = OWN, sample: int = 2000, seed: int = 42
              ) -> Dict[str, Tuple[str, List[Tuple[str, int]]]]:
    """:return: {name: (language, [(text, label)])} of the sets that are available"""
    rng = random.Random(seed)
    sets: Dict[str, Tuple[str, List[Tuple[str, int]]]] = {}
    with open(own, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for lang in ("uk", "en"):
        sets[f"own {lang}"] = (lang, [(r["text"], int(r["danger"])) for r in rows if r["lang"] == lang])
    path = os.path.join(raw, "threatcore.csv")
    if os.path.exists(path):
        with open(path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        rows = rng.sample(rows, min(sample, len(rows)))
        sets["ThreatCore (explicit + implicit)"] = ("en", [(r["Text"], int(r["Class"] != "non threat")) for r in rows])
        sets["ThreatCore (explicit only)"] = ("en", [(r["Text"], int(r["Class"] == "explicit threat")) for r in rows
                                                     if r["Class"] != "implicit threat"])
    path = os.path.join(raw, "emobench_ua_test.tsv")
    if os.path.exists(path):
        with open(path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        sets["EmoBench-UA test (Fear)"] = ("uk", [(r["text"], int(r["Fear"])) for r in rows])
    path = os.path.join(raw, "ukr_toxicity.tsv")
    if os.path.exists(path):
        with open(path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        rows = rng.sample(rows, min(sample, len(rows)))
        sets["Ukrainian toxicity (toxic)"] = ("uk", [(r["text"], int(r["toxic"])) for r in rows])
    return sets


def prf(pred: Sequence[int], gold: Sequence[int]) -> Dict[str, Any]:
    tp = sum(p and g for p, g in zip(pred, gold, strict=True))
    fp = sum(p and not g for p, g in zip(pred, gold, strict=True))
    fn = sum(g and not p for p, g in zip(pred, gold, strict=True))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"n": len(gold), "positives": sum(gold), "flagged": sum(pred), "tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3),
            "flagged_share_of_negatives": round(fp / max(1, len(gold) - sum(gold)), 3)}


def auc(scores: Sequence[float], gold: Sequence[int]) -> Optional[float]:
    """:return: ROC AUC (Mann–Whitney, ties = ½), None without both classes"""
    pos = [s for s, g in zip(scores, gold, strict=True) if g]
    neg = [s for s, g in zip(scores, gold, strict=True) if not g]
    if not pos or not neg:
        return None
    ranked = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg])
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        average = (i + j + 1) / 2
        rank_sum += average * sum(label for _, label in ranked[i:j])
        i = j
    return round((rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)), 3)


def r3_level(t: float) -> str:
    from core.fuzzy.table import V2_DIR, TableFIS

    global _ACOUSTIC
    if "_ACOUSTIC" not in globals():
        _ACOUSTIC = TableFIS.load(os.path.join(V2_DIR, "acoustic.yaml"))
    return _ACOUSTIC.infer({"threat": t, "loudness": LOUDNESS_DB})["term"]


def objects(lexicon: Lexicon, path: str = OBJECTS) -> Dict[str, Any]:
    """:return: per object (and all): share of its life threats the lexicon finds, and the missed ones"""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    out: Dict[str, Any] = {}
    for context in [*dict.fromkeys(r["context"] for r in rows), "all"]:
        mine = [r for r in rows if context in ("all", r["context"])]
        found = [lexicon.score(r["text"])["n_danger"] > 0 for r in mine]
        out[context] = {"threats": len(mine), "found": sum(found), "recall": round(sum(found) / len(mine), 3),
                        "missed": [r["text"] for r, hit in zip(mine, found, strict=True) if not hit]}
    return out


def evaluate(sets, seed_dir: str = DEFAULT_SEED, lexicon_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {"sets": {}, "variants": {}, "misses": {}}
    out["objects"] = objects(Lexicon.from_config({**(lexicon_config or {}), "db": None, "seed": seed_dir}))
    lexicons = {name: Lexicon.load(db=None, seed=seed_dir, **options) for name, options in VARIANTS.items()}
    default = lexicons["default (α 0.5, equal levels)"]
    own_levels = {}
    for variant, lexicon in lexicons.items():
        rows = {}
        for name, (lang, items) in sets.items():
            scores = [lexicon.score(text) for text, _ in items]
            gold = [label for _, label in items]
            pred = [int(s["n_danger"] > 0) for s in scores]
            rows[name] = {"lang": lang, **prf(pred, gold), "auc_weighted": auc([s["t_weighted"] for s in scores], gold)}
            if name.startswith("own"):
                own_levels.setdefault(variant, []).extend(r3_level(s["t_weighted"]) for s in scores)
            if lexicon is default and name.startswith("own"):        # public sets: counts only (licences, slurs)
                out["misses"][name] = {
                    "missed": [t for (t, g), p in zip(items, pred, strict=True) if g and not p][:12],
                    "false_alarms": [(t, [m["entry"] for m in s["matches"][:3]])
                                     for (t, g), p, s in zip(items, pred, scores, strict=True) if p and not g][:12]}
        out["variants"][variant] = rows
    out["sets"] = out["variants"]["default (α 0.5, equal levels)"]
    base = own_levels["default (α 0.5, equal levels)"]
    out["r3_level_changes"] = {variant: round(sum(a != b for a, b in zip(levels, base, strict=True)) / len(base), 3)
                               for variant, levels in own_levels.items()}
    return out


def report_md(result: Dict[str, Any]) -> str:
    lines = ["# Danger-word lexicon — evaluation", "",
             "`python -m tools.lexicon_eval` — prediction: the fragment contains at least one danger word or phrase "
             "of the lexicon. Large sets are sampled (2000, seed 42).", "",
             "| set | lang | n | positives | precision | recall | F1 | flagged negatives | AUC of t_weighted |",
             "| -- | -- | -- | -- | -- | -- | -- | -- | -- |"]
    for name, r in result["sets"].items():
        lines.append(f"| {name} | {r['lang']} | {r['n']} | {r['positives']} | {r['precision']} | {r['recall']} | "
                     f"{r['f1']} | {r['flagged_share_of_negatives']} | {r['auc_weighted']} |")
    lines += ["", "How to read: *own* sentences are household emergencies vs calm speech — the use case. ThreatCore "
              "threats are written social-media threats, many implicit («you know where I live»), which no word list "
              "finds. EmoBench-UA Fear is written fear (anxiety, news), not an emergency, so its recall is a loose "
              "proxy. On the toxicity corpus the lexicon should flag few texts: insults are not danger.", "",
              "## Sensitivity (TOD-63): α and the level spacing", "",
              "The binary decision does not depend on α or the level numbers; the weighted threat does. AUC of "
              "t_weighted per set, and the share of own sentences whose acoustic R3 level (at "
              f"{LOUDNESS_DB:g} dB above the background) differs from the default.", "",
              "| variant | " + " | ".join(result["sets"]) + " | R3 level changed (own) |",
              "| -- | " + " | ".join("--" for _ in result["sets"]) + " | -- |"]
    for variant, rows in result["variants"].items():
        cells = [f"{rows[name]['auc_weighted']} (F1 {rows[name]['f1']})" for name in result["sets"]]
        lines.append(f"| {variant} | " + " | ".join(cells) + f" | {result['r3_level_changes'][variant]} |")
    lines += ["", "## Objects: life threats typical of each object", "",
              "`data/lexicon/eval_objects.csv`: 10 Ukrainian sentences per object, every one a threat to life or "
              "health. Written together with the object categories of the lexicon — a smoke test, not an unbiased "
              "estimate; precision is measured on the own sentences above (half of them calm).", "",
              "| object | threats | found | recall | missed |", "| -- | -- | -- | -- | -- |"]
    for context, r in result["objects"].items():
        lines.append(f"| {context} | {r['threats']} | {r['found']} | {r['recall']} | "
                     f"{'; '.join(r['missed'][:3]) or '—'} |")
    lines += ["", "## Examples (default lexicon, own sentences only — the public sets are reported as counts)", ""]
    for name, misses in result["misses"].items():
        lines.append(f"**{name}** — missed: " + ("; ".join(f"«{t[:80]}»" for t in misses["missed"][:6]) or "none"))
        lines.append("")
        alarms = "; ".join(f"«{t[:80]}» ({', '.join(e)})" for t, e in misses["false_alarms"][:6]) or "none"
        lines.append(f"false alarms: {alarms}")
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default=os.path.join("reports", "lexicon"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample", type=int, default=2000)
    parser.add_argument("--fetch", action="store_true", help="download the public sets first")
    args = parser.parse_args(argv)
    if args.fetch:
        fetch()
    import yaml

    with open("config.yaml", encoding="utf-8") as f:
        lexicon_config = (yaml.safe_load(f) or {}).get("lexicon") or {}
    result = evaluate(read_sets(sample=args.sample, seed=args.seed), lexicon_config=lexicon_config)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "eval.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    with open(os.path.join(args.out, "eval.md"), "w", encoding="utf-8") as f:
        f.write(report_md(result))
    for name, r in result["sets"].items():
        print(f"{name}: P {r['precision']} R {r['recall']} F1 {r['f1']} AUC {r['auc_weighted']}")
    for context, r in result["objects"].items():
        print(f"object {context}: {r['found']} of {r['threats']} threats found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
