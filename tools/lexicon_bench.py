"""
L1 (TOD-63) lookup speed of the danger-word lexicon at scale.

    python -m tools.lexicon_bench [--entries 1000000] [--phrases 100000] [--fragments 5000] [--out reports/lexicon]

The real lexicon (the committed seed) plus ``--entries`` synthetic single-word entries (random Cyrillic / Latin
lemmas, 3 forms each) and ``--phrases`` synthetic 2–3 word phrases; fragments of 5–30 words mixing calm words,
lexicon words, forms and phrases. Reports p50 / p99 / max per fragment, build time and the process RSS
(``reports/lexicon/bench.md`` + ``bench.json``). Run it on the Raspberry Pi for the target (p99 < 1 ms at 1 M entries).
"""
import argparse
import json
import os
import platform
import random
import resource
import sys
import time
from typing import Any, Dict, List

from modules.audio.lexicon import DEFAULT_SEED, Lexicon, read_seed

UK = "абвгґдеєжзиіїйклмнопрстуфхцчшщьюя"
EN = "abcdefghijklmnopqrstuvwxyz"
CALM = ("ми", "вчора", "довго", "говорили", "про", "погоду", "на", "складі", "все", "гаразд", "сьогодні", "дуже",
        "тепло", "and", "the", "weather", "is", "nice", "today", "we", "talked", "about", "work")


def rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1 << 20) if sys.platform == "darwin" else peak / 1024, 1)      # bytes on macOS, KiB Linux


def synthetic(rng: random.Random, entries: int, phrases: int):
    rows, forms, words = [], [], []
    for k in range(entries):
        alphabet = UK if k % 2 else EN
        lemma = "".join(rng.choice(alphabet) for _ in range(rng.randint(5, 11)))
        words.append(lemma)
        rows.append({"lemma": lemma, "lang": "uk" if k % 2 else "en", "category": "synthetic",
                     "level": "LMHH"[k % 3] if k % 3 < 2 else "HH", "i": 0.5, "is_phrase": 0})
        forms += [(lemma + suffix, lemma, 0) for suffix in ("и", "ою")] if k % 2 else \
                 [(lemma + suffix, lemma, 0) for suffix in ("s", "ed")]
    for _ in range(phrases):
        lemma = " ".join(rng.choice(words) for _ in range(rng.randint(2, 3)))
        rows.append({"lemma": lemma, "lang": "en", "category": "synthetic", "level": "H", "i": 0.5, "is_phrase": 1})
    return rows, forms, words


def fragments(rng: random.Random, count: int, vocabulary: List[str], phrases: List[str]) -> List[str]:
    out = []
    for _ in range(count):
        size = rng.randint(5, 30)
        tokens = []
        while len(tokens) < size:
            roll = rng.random()
            if roll < 0.7:
                tokens.append(rng.choice(CALM))
            elif roll < 0.9:
                tokens.append(rng.choice(vocabulary))
            else:
                tokens += rng.choice(phrases).split()
        out.append(" ".join(tokens[:30]) + ("!" if rng.random() < 0.2 else ""))
    return out


def bench(entries: int = 1_000_000, phrases: int = 100_000, count: int = 5000, seed: int = 42,
          seed_dir: str = DEFAULT_SEED) -> Dict[str, Any]:
    rng = random.Random(seed)
    base = rss_mb()
    real_rows, real_forms, _ = read_seed(seed_dir)
    rows, forms, words = synthetic(rng, entries, phrases)
    started = time.perf_counter()
    lexicon = Lexicon(real_rows + rows, real_forms + forms)
    build_sec = time.perf_counter() - started
    vocabulary = words[:5000] + [r["lemma"] for r in real_rows if not int(r["is_phrase"])]
    phrase_list = [r["lemma"] for r in rows if r["is_phrase"]][:5000] + \
                  [r["lemma"] for r in real_rows if int(r["is_phrase"])]
    texts = fragments(rng, count, vocabulary, phrase_list)
    for text in texts[:200]:                                     # warm-up
        lexicon.score(text)
    times = []
    for text in texts:
        t0 = time.perf_counter()
        lexicon.score(text)
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()

    def pct(p: float) -> float:
        return round(times[min(len(times) - 1, int(p * len(times)))], 4)

    return {"entries": len(lexicon), "synthetic_entries": entries, "synthetic_phrases": phrases,
            "real_entries": len(real_rows), "fragments": count, "words_per_fragment": "5–30",
            "build_sec": round(build_sec, 2), "p50_ms": pct(0.5), "p99_ms": pct(0.99), "max_ms": round(times[-1], 4),
            "rss_mb_before": base, "rss_mb_peak": rss_mb(), "machine": platform.platform(),
            "processor": platform.machine(), "python": platform.python_version(),
            "target": "p99 < 1 ms on the Raspberry Pi 5 at 1 M entries"}


def report_md(result: Dict[str, Any]) -> str:
    verdict = "met" if result["p99_ms"] < 1 else "NOT met"
    return "\n".join([
        "# Danger-word lexicon — lookup benchmark", "",
        f"`python -m tools.lexicon_bench` on {result['machine']} ({result['processor']}, Python {result['python']}).",
        "", "| | |", "| -- | -- |",
        f"| entries in the lookup | {result['entries']:,} ({result['real_entries']} real + "
        f"{result['synthetic_entries']:,} synthetic words + {result['synthetic_phrases']:,} synthetic phrases) |",
        f"| fragments | {result['fragments']} of {result['words_per_fragment']} words |",
        f"| build (compile) | {result['build_sec']} s |",
        f"| p50 per fragment | {result['p50_ms']} ms |", f"| p99 per fragment | {result['p99_ms']} ms |",
        f"| max | {result['max_ms']} ms |",
        f"| memory (peak RSS) | {result['rss_mb_peak']} MB (before loading: {result['rss_mb_before']} MB) |", "",
        f"Target {result['target']}: {verdict} on this machine. The lookup does one hash lookup per word and one "
        "Aho–Corasick pass per fragment, so its time does not grow with the size of the lexicon; the memory does "
        "(Python dicts). Run the same command on the Raspberry Pi for the deployment numbers.", ""])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--entries", type=int, default=1_000_000)
    parser.add_argument("--phrases", type=int, default=100_000)
    parser.add_argument("--fragments", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=os.path.join("reports", "lexicon"))
    args = parser.parse_args(argv)
    result = bench(args.entries, args.phrases, args.fragments, args.seed)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "bench.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    with open(os.path.join(args.out, "bench.md"), "w", encoding="utf-8") as f:
        f.write(report_md(result))
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
