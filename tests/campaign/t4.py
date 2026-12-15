"""
T4 (TOD-76) natural speech through the sound subsystem → ``reports/tests/T4/``::

    python -m tests.campaign.t4 [--seed 42] [--quick]

Every fragment of ``tests/campaign/speech/manifest.csv`` goes the way a microphone segment goes: gain to
``audio.mic.asr_target_dbfs`` (``mic_controller.normalise_gain``) → local faster-Whisper with the deployed options
(``whisper_client.local_transcriber``: languages uk / en, beam 5, hallucination filters; the hub's main path is Azure
Whisper — not used here, it sends the audio out) → the danger-word lexicon (``DangerWords``, committed seed) →
threat t → R3 (the V2 acoustic system).

* recognition — word error rate (WER) per language, condition (normal / shout / far), source, noise;
* danger words — recall (found / present in the reference) and precision (correct / found) per category, the words
  lost and what they turned into, false finds on calm speech; where a miss comes from: recognition (the word is not
  in the transcript) or the lexicon (a danger phrase without any lexicon word);
* R3 from the transcript vs R3 from the reference text vs the expected R3;
* noise — babble of three other speakers and white noise at SNR 20, 10, 5, 0 dB on a subset;
* model size — tiny / base / small on a subset: WER, danger-word recall and the real-time factor.
"""
import argparse
import csv
import logging
import os
import re
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List

import numpy as np
import soundfile as sf
import yaml

from modules.hfs.v2.hierarchy import Hierarchy
from tests.campaign import oracle
from tests.campaign.common import REPO, V2, out_dir, run_record, write_csv, write_json
from tests.campaign.speech.build import AUDIO, MANIFEST, RATE

SNRS = (20, 10, 5, 0)
NOISES = ("babble", "white")
MODELS = ("tiny", "base", "small")


def normalise(text: str) -> List[str]:
    text = text.lower().replace("’", "'").replace("ʼ", "'").replace("`", "'")
    text = re.sub(r"[^\w'\s-]", " ", text)
    return [w.strip("'-") for w in text.split() if w.strip("'-")]


def wer(ref: str, hyp: str) -> Dict[str, int]:
    r, h = normalise(ref), normalise(hyp)
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    d[:, 0], d[0, :] = np.arange(len(r) + 1), np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    return {"errors": int(d[len(r), len(h)]), "words": len(r)}


class Recogniser:
    def __init__(self, model: str):
        from modules.audio.mic_controller import normalise_gain
        from modules.audio.whisper_client import local_transcriber

        with open(os.path.join(REPO, "config.yaml"), encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        mic = {**cfg["audio"]["mic"], "local_model": model}
        self.target, self.max_gain = float(mic.get("asr_target_dbfs", -20)), float(mic.get("asr_max_gain_db", 40))
        self.transcribe = local_transcriber({"audio": {"mic": mic}})
        self.transcribe.warm_up()
        self.gain = normalise_gain

    def __call__(self, audio: np.ndarray) -> Dict[str, Any]:
        pcm = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
        pcm, _ = self.gain(pcm, self.target, self.max_gain)
        began = time.perf_counter()
        out = self.transcribe(pcm, RATE)
        seconds = time.perf_counter() - began
        return {"text": out.get("text", ""), "language": out.get("language"), "seconds": seconds,
                "rtf": seconds / (len(audio) / RATE)}


def mix(speech: np.ndarray, noise: np.ndarray, snr: float) -> np.ndarray:
    noise = np.resize(noise, len(speech))
    ps, pn = float(np.mean(speech ** 2)) or 1e-12, float(np.mean(noise ** 2)) or 1e-12
    return (speech + noise * np.sqrt(ps / (pn * 10 ** (snr / 10)))).astype(np.float32)


def babble(rows: List[Dict[str, str]], rng: np.random.Generator, n: int) -> np.ndarray:
    calm = [r for r in rows if r["source"] == "fleurs"]
    parts = [sf.read(os.path.join(AUDIO, calm[int(i)]["file"]), dtype="float32")[0]
             for i in rng.choice(len(calm), size=3, replace=False)]
    out = np.zeros(n, np.float32)
    for p in parts:
        out += np.resize(p, n)
    return out


class Scorer:
    """Lexicon + R3 of a text at a loudness (the V2 acoustic path)"""

    def __init__(self):
        self.words = oracle._words()
        self.hierarchy = Hierarchy(V2)

    def __call__(self, text: str, loud: float) -> Dict[str, Any]:
        found = sorted({m.entry for m in self.words.find(text, loud)})
        t = oracle.threat_of(text, loud)
        r3 = self.hierarchy.evaluate({"t_threat": t, "l_loudness": loud})["r3"]
        return {"found": found, "threat": round(t, 4), "r3": r3["term"], "r3_value": r3["value"]}


def run_fragment(row: Dict[str, str], audio: np.ndarray, rec: Recogniser, score: Scorer, condition: str,
                 model: str) -> Dict[str, Any]:
    loud = float(row["loudness_db"])
    asr = rec(audio)
    hyp, ref = score(asr["text"], loud), score(row["text"], loud)
    w = wer(row["text"], asr["text"])
    expected = [x for x in row["expected_words"].split("|") if x]
    return {"id": row["id"], "source": row["source"], "language": row["language"], "kind": row["kind"],
            "condition": condition, "speech": row["condition"], "category": row["category"], "model": model,
            "reference": row["text"], "transcript": asr["text"], "asr_language": asr["language"],
            "wer_errors": w["errors"], "wer_words": w["words"], "rtf": round(asr["rtf"], 3),
            "seconds": round(asr["seconds"], 3), "expected_words": "|".join(expected),
            "found_words": "|".join(hyp["found"]), "hit": "|".join(sorted(set(expected) & set(hyp["found"]))),
            "lost": "|".join(sorted(set(expected) - set(hyp["found"]))),
            "extra": "|".join(sorted(set(hyp["found"]) - set(expected))), "threat_ref": ref["threat"],
            "threat_asr": hyp["threat"], "r3_ref": ref["r3"], "r3_asr": hyp["r3"], "r3_expected": row["expected_r3"],
            # a danger phrase the lexicon does not know even shouted (shout-only words count at ≥ shout_db)
            "lexicon_gap": row["kind"] == "danger" and not score.words.find(row["text"], 40.0)}


def aggregate(rows: List[Dict[str, Any]], keys: List[str]) -> List[Dict[str, Any]]:
    groups: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    out = []
    for key, items in sorted(groups.items()):
        exp = sum(len([x for x in r["expected_words"].split("|") if x]) for r in items)
        hit = sum(len([x for x in r["hit"].split("|") if x]) for r in items)
        found = sum(len([x for x in r["found_words"].split("|") if x]) for r in items)
        calm = [r for r in items if not r["expected_words"]]
        out.append({**dict(zip(keys, key, strict=True)), "n": len(items),
                    "wer": round(sum(r["wer_errors"] for r in items) / max(1, sum(r["wer_words"] for r in items)), 4),
                    "recall": round(hit / exp, 4) if exp else None, "precision": round(hit / found, 4) if found
                    else None, "danger_words": exp,
                    "false_find_rate": round(sum(bool(r["found_words"]) for r in calm) / len(calm), 4) if calm
                    else None,
                    "r3_asr_eq_ref": round(float(np.mean([r["r3_asr"] == r["r3_ref"] for r in items])), 4),
                    "r3_asr_eq_expected": round(float(np.mean([r["r3_asr"] == r["r3_expected"] for r in items])),
                                                4),
                    "rtf_median": round(float(np.median([r["rtf"] for r in items])), 3)})
    return out


def run(seed: int, quick: bool = False) -> Dict[str, Any]:
    logging.disable(logging.WARNING)
    rng = np.random.default_rng(seed)
    out = out_dir("T4")
    record = run_record("T4", seed)
    if not os.path.exists(MANIFEST):
        from tests.campaign.speech import build

        build.main(["--seed", str(seed)])
    with open(MANIFEST, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if os.path.exists(os.path.join(AUDIO, r["file"]))]
    if quick:
        rows = rows[::6]
    score = Scorer()
    results: List[Dict[str, Any]] = []
    base = Recogniser("base")
    audio = {r["id"]: sf.read(os.path.join(AUDIO, r["file"]), dtype="float32")[0] for r in rows}
    for i, r in enumerate(rows):
        results.append(run_fragment(r, audio[r["id"]], base, score, "clean", "base"))
        if (i + 1) % 50 == 0:
            print(f"  T4 clean {i + 1} / {len(rows)}", flush=True)
    danger = [r for r in rows if r["expected_words"]]
    calm = [r for r in rows if not r["expected_words"]]
    k = 10 if quick else 40
    subset = [danger[int(i)] for i in rng.choice(len(danger), size=min(k, len(danger)), replace=False)] + \
        [calm[int(i)] for i in rng.choice(len(calm), size=min(k, len(calm)), replace=False)]
    for noise in NOISES:
        for snr in (SNRS if noise == "babble" else (10, 0)):
            for r in subset:
                x = audio[r["id"]]
                n = babble(rows, rng, len(x)) if noise == "babble" else rng.normal(0, 1, len(x)).astype(np.float32)
                results.append(run_fragment(r, mix(x, n, snr), base, score, f"{noise}_{snr}dB", "base"))
        print(f"  T4 noise {noise} done", flush=True)
    for model in ("tiny", "small"):
        rec = Recogniser(model)
        for r in subset:
            results.append(run_fragment(r, audio[r["id"]], rec, score, "clean", model))
        print(f"  T4 model {model} done", flush=True)
    write_csv(os.path.join(out, "fragments.csv"), results, record)
    clean = [r for r in results if r["condition"] == "clean" and r["model"] == "base"]
    tables = {
        "by_language": aggregate(clean, ["language"]),
        "by_source": aggregate(clean, ["source", "kind"]),
        "by_speech": aggregate(clean, ["speech", "language"]),
        "by_category": aggregate([r for r in clean if r["category"]], ["category"]),
        "by_noise": aggregate([r for r in results if r["model"] == "base" and r["id"] in {s["id"] for s in subset}],
                              ["condition"]),
        "by_model": aggregate([r for r in results if r["condition"] == "clean" and r["id"] in
                               {s["id"] for s in subset}], ["model"]),
    }
    for name, table in tables.items():
        write_csv(os.path.join(out, f"{name}.csv"), table, record)
    lost = Counter()
    turned: Dict[str, Counter] = defaultdict(Counter)
    for r in clean:
        for word in [x for x in r["lost"].split("|") if x]:
            lost[word] += 1
            turned[word][r["transcript"][:80]] += 1
    errors = [{"word": w, "lost": n, "examples": " / ".join(t for t, _ in turned[w].most_common(3))}
              for w, n in lost.most_common(30)]
    write_csv(os.path.join(out, "lost_words.csv"), errors, record)
    extra = Counter(w for r in clean if not r["expected_words"] for w in r["extra"].split("|") if w)
    write_csv(os.path.join(out, "false_finds.csv"), [{"word": w, "count": n} for w, n in extra.most_common(30)],
              record)
    gaps = sorted({r["reference"] for r in clean if r["lexicon_gap"]})
    sources = Counter((r["source"], r["licence"]) for r in rows)
    write_csv(os.path.join(out, "audio_list.csv"), [{"id": r["id"], "file": r["file"], "source": r["source"],
                                                    "licence": r["licence"], "speaker": r["speaker"],
                                                    "language": r["language"], "kind": r["kind"]} for r in rows],
              record)
    attribution = {"lexicon_gap": len(gaps),
                   "recognition": sum(bool(r["lost"]) for r in clean),
                   "false_find_on_calm": sum(bool(r["found_words"]) for r in clean if not r["expected_words"])}
    summary = {"record": record, "fragments": len(rows), "with_danger_words": len(danger), "subset": len(subset),
               "tables": tables, "lexicon_gaps": gaps, "attribution": attribution,
               "sources": [{"source": s, "licence": lic, "n": n} for (s, lic), n in sources.items()],
               "confusion_r3": _confusion(clean)}
    write_json(os.path.join(out, "summary.json"), summary)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary_md(summary, errors))
    logging.disable(logging.NOTSET)
    return summary


def _confusion(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    order = ["L", "M", "H", "HH"]
    m = [[0] * 4 for _ in order]
    for r in rows:
        m[order.index(r["r3_expected"])][order.index(r["r3_asr"])] += 1
    return {"order": order, "rows_expected_cols_asr": m}


def summary_md(s: Dict[str, Any], errors: List[Dict[str, Any]]) -> str:
    rec = s["record"]
    lines = ["# T4 — природне мовлення", "", f"seed {rec['seed']}, git {rec['git_commit']}, конфіг {rec['config_hash']}"
             f"; {s['fragments']} фрагментів, {s['with_danger_words']} з небезпечними словами.", "",
             "| Група | n | WER | Повнота | Точність | Хибні знахідки на спокійному | R3 з тексту ASR = R3 з еталону |",
             "| -- | -- | -- | -- | -- | -- | -- |"]
    for name in ("by_language", "by_source", "by_speech", "by_noise", "by_model"):
        for r in s["tables"][name]:
            label = " / ".join(str(v) for k, v in r.items() if k in ("language", "source", "kind", "speech",
                                                                      "condition", "model"))
            lines.append(f"| {name}: {label} | {r['n']} | {r['wer']} | {r['recall']} | {r['precision']} | "
                         f"{r['false_find_rate']} | {r['r3_asr_eq_ref']} |")
    a = s["attribution"]
    lines += ["", f"Джерела помилок: фраз без жодного слова словника {a['lexicon_gap']}; фрагментів, де розпізнавання "
              f"загубило небезпечне слово, {a['recognition']}; спокійних фрагментів із хибною знахідкою "
              f"{a['false_find_on_calm']}.", "", "Найчастіше загублені слова:", ""]
    for e in errors[:10]:
        lines.append(f"* {e['word']} — {e['lost']} раз(и); розпізнано як: {e['examples']}")
    lines += ["", "Небезпечні фрази без слова словника: " + "; ".join(s["lexicon_gaps"][:10])]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    run(args.seed, args.quick)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
