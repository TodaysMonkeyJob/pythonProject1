"""
L1 (TOD-63) build the danger-word lexicon from ``data/lexicon/taxonomy.yaml`` and the published lexicons.

    python -m tools.lexicon_build fetch          # download the sources into data/lexicon/raw/ (git-ignored)
    python -m tools.lexicon_build build          # taxonomy + sources → data/lexicon/danger_words.csv,
                                                 # danger_forms.csv (the committed seed), reports/lexicon/build.md
    python -m tools.lexicon_build candidates     # words of the sources not in the lexicon → reports/lexicon/
                                                 # candidates_{uk,en}.csv for review
    python -m tools.lexicon_build shout-candidates   # content words of the phrases that are no entry → reports/
                                                 # lexicon/shout_candidates.csv (which ones count when shouted)
    python -m tools.lexicon_build load [--db …]  # seed → the SQLite master copy (a new version)

Per entry (taxonomy item): lemma (pymorphy3 / lemminflect), all forms, level from the category's event level and rule
(``lexicon_store.level_of``), S, I = NRC Emotion Intensity score (fear; anger for threat categories) of the English
word / of the Ukrainian entry's gloss, else the category mean, d = (S + I) / 2, and the sources the word was found in:
NRC-EIL (English, or the Ukrainian translation column), EmoLex (fear / anger = 1; Ukrainian translation), CrisisLex
(CrisisLexRec terms), Grievance Dictionary (threat / violence / weaponry / murder / help / suicide categories, the
dictionary's stems matched as prefixes), and the official basis of the category. A word found in none of them carries
"expert (this work)". HurtLex is used only to flag words that are also listed as offensive.
"""
import argparse
import csv
import os
import re
import urllib.request
import zipfile
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml

from modules.audio.lexicon import DEFAULT_DB, DEFAULT_SEED, LEVELS, SEED_ENTRIES, SEED_FORMS, normal_key, normalise
from modules.audio.lexicon_store import (CONTEXTS, SCHEMA, SEED_COLUMNS, Intensity, LexiconStore, Morphology,
                                         level_of, now_iso, write_csv)

TAXONOMY = os.path.join("data", "lexicon", "taxonomy.yaml")
RAW = os.path.join("data", "lexicon", "raw")
REPORT_DIR = os.path.join("reports", "lexicon")
SOURCES = {
    "nrc_eil.zip": "https://saifmohammad.com/WebDocs/Lexicons/NRC-Emotion-Intensity-Lexicon.zip",
    "emolex.zip": "https://saifmohammad.com/WebDocs/Lexicons/NRC-Emotion-Lexicon.zip",
    "crisislex.zip": "https://github.com/sajao/CrisisLex/blob/master/releases/CrisisLexLexicon-v1.0.zip?raw=true",
    "grievance_7plus.csv": "https://raw.githubusercontent.com/Isabellevdv/grievancedictionary/main/dictionary_versions/"
                           "dictionary_7plus.csv",
    "hurtlex_UK.tsv": "https://raw.githubusercontent.com/valeriobasile/hurtlex/master/lexica/UK/1.2/hurtlex_UK.tsv",
    "hurtlex_EN.tsv": "https://raw.githubusercontent.com/valeriobasile/hurtlex/master/lexica/EN/1.2/hurtlex_EN.tsv",
}
GRIEVANCE_CATEGORIES = ("threat", "violence", "weaponry", "murder", "help", "suicide")
NRC_DIR = os.path.join(RAW, "nrc_eil", "NRC-Emotion-Intensity-Lexicon")
EMOLEX_DIR = os.path.join(RAW, "emolex", "NRC-Emotion-Lexicon")


def fetch(raw: str = RAW) -> None:
    os.makedirs(raw, exist_ok=True)
    for name, url in SOURCES.items():
        path = os.path.join(raw, name)
        if not os.path.exists(path):
            print(f"download {url}")
            urllib.request.urlretrieve(url, path)
        if name.endswith(".zip"):
            with zipfile.ZipFile(path) as z:
                z.extractall(os.path.join(raw, name[:-4]))
    print(f"sources in {raw}")


class Sources:
    """The published lexicons, read from ``data/lexicon/raw`` (absent files → that source is not used)."""

    def __init__(self, raw: str = RAW):
        self.raw = raw
        self.nrc = Intensity(os.path.join(raw, "nrc_eil", "NRC-Emotion-Intensity-Lexicon",
                                          "NRC-Emotion-Intensity-Lexicon-v1.txt"))
        self.nrc_uk: Dict[str, Set[str]] = defaultdict(set)          # Ukrainian word → English words
        self.nrc_uk_scores: Dict[str, Dict[str, float]] = defaultdict(dict)
        path = os.path.join(raw, "nrc_eil", "NRC-Emotion-Intensity-Lexicon", "OneFilePerLanguage",
                            "Ukrainian-NRC-Emotion-Intensity-Lexicon-v1.txt")
        for row in self._tsv(path, header=True):
            if len(row) == 4:
                uk = normal_key(row[3])
                self.nrc_uk[uk].add(row[0])
                self.nrc_uk_scores[uk][row[1]] = max(self.nrc_uk_scores[uk].get(row[1], 0.0), float(row[2]))
        self.emolex: Set[str] = set()
        for row in self._tsv(os.path.join(EMOLEX_DIR.replace(RAW, raw, 1), "NRC-Emotion-Lexicon-Wordlevel-v0.92.txt")):
            if len(row) == 3 and row[1] in ("fear", "anger") and row[2] == "1":
                self.emolex.add(row[0])
        self.emolex_uk: Set[str] = set()
        path = os.path.join(raw, "emolex", "NRC-Emotion-Lexicon", "OneFilePerLanguage", "Ukrainian-NRC-EmoLex.txt")
        rows = self._tsv(path)
        if rows:
            header = rows[0]
            for row in rows[1:]:
                values = dict(zip(header, row, strict=False))
                if values.get("fear") == "1" or values.get("anger") == "1":
                    self.emolex_uk.add(normal_key(values.get("Ukrainian Word", "")))
        self.crisislex: Set[str] = set()
        self.crisislex_terms: Set[str] = set()
        for row in self._tsv(os.path.join(raw, "crisislex", "CrisisLexLexicon", "CrisisLexRec.txt")):
            if row and row[0].strip():
                term = normal_key(row[0])
                self.crisislex_terms.add(term)
                self.crisislex.update(term.split())
        self.grievance: Dict[str, List[str]] = defaultdict(list)          # stem → categories
        path = os.path.join(raw, "grievance_7plus.csv")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if row["category"] in GRIEVANCE_CATEGORIES:
                        self.grievance[normal_key(row["word"])].append(row["category"])
        self.hurtlex: Dict[str, Set[str]] = {"uk": set(), "en": set()}
        for lang, name in (("uk", "hurtlex_UK.tsv"), ("en", "hurtlex_EN.tsv")):
            for row in self._tsv(os.path.join(raw, name), header=True):
                if len(row) >= 5:
                    self.hurtlex[lang].add(normal_key(row[4]))

    @staticmethod
    def _tsv(path: str, header: bool = False) -> List[List[str]]:
        if not os.path.exists(path):
            return []
        with open(path, encoding="utf-8") as f:
            rows = [line.rstrip("\n").split("\t") for line in f]
        return rows[1:] if header else rows

    def grievance_of(self, word: str) -> List[str]:
        """:return: Grievance Dictionary categories of the word (its stems are matched as prefixes of ≥ 4 letters
        leaving ≤ 3 letters, or exactly)"""
        out: Set[str] = set()
        for token in normalise(word) or [word]:
            for cut in range(0, 4):
                stem = token[:len(token) - cut] if cut else token
                if (cut == 0 or len(stem) >= 4) and stem in self.grievance:
                    out.update(self.grievance[stem])
        return sorted(out)

    def found_in(self, lang: str, lemma: str, written: str, gloss: str) -> List[str]:
        words = {lemma, normal_key(written)}
        found = []
        if lang == "en":
            if any(self.nrc.scores.get(w) for w in words) or any(self.nrc.scores.get(t) for t in lemma.split()
                                                                  if len(lemma.split()) > 1):
                found.append("NRC-EIL")
            if words & self.emolex or (len(lemma.split()) > 1 and set(lemma.split()) & self.emolex):
                found.append("EmoLex")
            if words & self.crisislex_terms or words & self.crisislex:
                found.append("CrisisLex")
            categories = sorted({c for w in words for c in self.grievance_of(w)})
            if categories:
                found.append(f"Grievance ({', '.join(categories)})")
        else:
            if words & set(self.nrc_uk):
                found.append("NRC-EIL uk")
            if words & self.emolex_uk:
                found.append("EmoLex uk")
        return found


def items(category: Dict[str, Any], lang: str, shout: bool = False) -> List[Tuple[str, str, List[str]]]:
    """:return: (written, gloss, excluded forms) of the words and phrases of a category in one language (``shout``:
    its shout-only words instead)"""
    out = []
    listed = category.get(f"{lang}_shout") or [] if shout else \
        [*(category.get(lang) or []), *(category.get(f"{lang}_phrases") or [])]
    for item in listed:
        if isinstance(item, dict):
            out.append((str(item["w"]), str(item.get("gloss", "")), [normal_key(x) for x in item.get("exclude") or []]))
        else:
            written, _, gloss = str(item).partition("=")
            out.append((written.strip(), gloss.strip(), []))
    return out


def entry_row(name: str, category: Dict[str, Any], lang: str, lemma: str, written: str, gloss: str, phrase: bool,
              levels: Dict[str, float], sources: "Sources", added: str, shout: bool = False) -> Dict[str, Any]:
    """:return: one lexicon entry of a taxonomy item (I may still be None: the category mean is filled in later)"""
    rule = int(category["rule"])
    level = level_of(category["event_level"], rule)
    emotion = category.get("emotion", "fear")
    found = sources.found_in(lang, lemma, written, gloss)
    if lang == "uk" and gloss:
        found += [f"{source} via gloss" for source in sources.found_in("en", normal_key(gloss), gloss, "")]
    english = written if lang == "en" else gloss
    i = sources.nrc.of(english, emotion) if english else None
    i_source = f"NRC-EIL {emotion}" + ("" if lang == "en" else " (gloss)")
    if i is None and lang == "uk":
        scores = sources.nrc_uk_scores.get(lemma, {})
        if emotion in scores:
            i, i_source = scores[emotion], f"NRC-EIL {emotion} (uk translation)"
    return {"lemma": lemma, "lang": lang, "category": name, "axis": category["axis"],
            "official_code": category["code"], "event_level": category["event_level"], "rule": rule,
            "level": level, "s": levels[level], "i": i, "i_source": i_source if i is not None else "",
            "is_phrase": int(phrase), "shout": int(shout), "written": written, "gloss": gloss, "lexical": found,
            "basis": f"{category['code']} (rule {rule})", "emotion": emotion,
            "note": "verify the article sanction against zakon.rada.gov.ua" if category.get("verify") else "",
            "contexts": ", ".join(category.get("contexts") or []),
            "reviewed_by": "draft (not reviewed)", "added_at": added, "hurtlex": lemma in sources.hurtlex[lang]}


def build(taxonomy: str = TAXONOMY, seed: str = DEFAULT_SEED, raw: str = RAW, report_dir: str = REPORT_DIR,
          morphology: Optional[Morphology] = None) -> Dict[str, Any]:
    with open(taxonomy, encoding="utf-8") as f:
        spec = yaml.safe_load(f) or {}
    levels = {**LEVELS, **(spec.get("levels") or {})}
    sources = Sources(raw)
    morph = morphology or Morphology()
    entries: Dict[Tuple[str, str], Dict[str, Any]] = {}
    forms: List[Dict[str, Any]] = []
    duplicates, homographs = [], []
    added = str(spec.get("added") or now_iso()[:10])
    known: Dict[str, str] = {}                         # form → lemma as the readers will resolve it
    for phrases, shout in ((False, False), (True, False), (False, True)):   # words, phrases (on the words' forms),
        if phrases:                                                         # shout-only words
            for f in sorted((f for f in forms if f["kind"] == 0), key=lambda f: (f["lang"], f["lemma"], f["form"])):
                known.setdefault(f["form"], f["lemma"])
        for name, category in (spec.get("categories") or {}).items():
            unknown = set(category.get("contexts") or []) - set(CONTEXTS)
            if unknown:
                raise ValueError(f"taxonomy {name}: unknown contexts {sorted(unknown)}")
            for lang in ("uk", "en"):
                for written, gloss, exclude in items(category, lang, shout):
                    if (len(normalise(written)) > 1) != phrases:
                        continue
                    if shout:
                        lemma, word_forms = morph.lemma_forms(written, lang)
                        entry_forms = [{"form": f, "lemma": lemma, "lang": lang, "kind": 1} for f in word_forms
                                       if f not in known]
                    elif phrases:
                        lemma, pairs = morph.phrase(written, lang, known)
                        entry_forms = [{"form": f, "lemma": lem, "lang": lang, "kind": 1} for f, lem in pairs]
                    else:
                        lemma, word_forms = morph.lemma_forms(written, lang)
                        word_forms = [f for f in word_forms if f not in exclude]
                        entry_forms = [{"form": f, "lemma": lemma, "lang": lang, "kind": 0} for f in word_forms]
                        entry_forms += [{"form": f, "lemma": lemma, "lang": lang, "kind": 2} for f in exclude]
                        homographs += [(lang, lemma, form, ", ".join(other)) for form in word_forms
                                       for other in [morph.homographs(form, lemma, lang)] if other]
                    row = entry_row(name, category, lang, lemma, written, gloss, phrases, levels, sources, added,
                                    shout)
                    key = (lemma, lang, shout)
                    if key in entries:
                        kept = entries[key]
                        duplicates.append((lang, lemma, kept["category"], name))
                        both = [c for c in CONTEXTS if c in f"{kept['contexts']}, {row['contexts']}".split(", ")]
                        kept["contexts"] = row["contexts"] = ", ".join(both)
                        if levels[row["level"]] > levels[kept["level"]]:
                            row["note"] = (row["note"] + "; " if row["note"] else "") + f"also in {kept['category']}"
                            entries[key] = row
                        else:
                            kept["note"] = (kept["note"] + "; " if kept["note"] else "") + f"also in {name}"
                        continue
                    entries[key] = row
                    forms.extend(entry_forms)
                    if phrases or shout:
                        for f in entry_forms:
                            known.setdefault(f["form"], f["lemma"])
    by_category: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for row in entries.values():
        if row["i"] is not None:
            by_category[(row["category"], row["emotion"])].append(row["i"])
    overall = [i for values in by_category.values() for i in values]
    for row in entries.values():
        if row["i"] is None:
            values = by_category.get((row["category"], row["emotion"])) or overall
            row["i"] = round(sum(values) / len(values), 4)
            row["i_source"] = f"category mean ({row['emotion']})"
        row["i"] = round(float(row["i"]), 4)
        row["degree"] = round(0.5 * row["s"] + 0.5 * row["i"], 4)
        row["sources"] = "; ".join([*(row["lexical"] or ["expert (this work)"]), row["basis"]])
    rows = sorted(entries.values(), key=lambda r: (r["lang"], r["is_phrase"], r["shout"], r["category"], r["lemma"]))
    unique_forms, seen = [], set()
    for f in sorted(forms, key=lambda f: (f["kind"], f["lang"], f["lemma"], f["form"])):
        key = (f["form"], f["lemma"], f["lang"], f["kind"])
        if key not in seen:
            seen.add(key)
            unique_forms.append(f)
    write_csv(os.path.join(seed, SEED_ENTRIES), SEED_COLUMNS, rows)
    write_csv(os.path.join(seed, SEED_FORMS), ("form", "lemma", "lang", "kind"), unique_forms)
    summary = summarise(rows, unique_forms, duplicates, homographs)
    os.makedirs(report_dir, exist_ok=True)
    with open(os.path.join(report_dir, "build.md"), "w", encoding="utf-8") as f:
        f.write(build_report(summary))
    return summary


def summarise(rows, forms, duplicates, homographs) -> Dict[str, Any]:
    out: Dict[str, Any] = {"entries": len(rows), "forms": len(forms), "duplicates": duplicates,
                           "homographs": homographs, "by_lang": {}}
    for lang in ("uk", "en"):
        mine = [r for r in rows if r["lang"] == lang]
        sources = Counter()
        for r in mine:
            for s in r["lexical"] or ["expert (this work)"]:
                sources[re.sub(r" \(.*?\)", "", s)] += 1
        out["by_lang"][lang] = {
            "lemmas": sum(not r["is_phrase"] and not r["shout"] for r in mine),
            "phrases": sum(r["is_phrase"] for r in mine), "shout": sum(r["shout"] for r in mine),
            "levels": Counter(r["level"] for r in mine), "rules": Counter(r["rule"] for r in mine),
            "axes": Counter(r["axis"] for r in mine), "sources": sources,
            "i_sources": Counter(r["i_source"].split(" (")[0] for r in mine),
            "hurtlex": sorted(r["lemma"] for r in mine if r["hurtlex"]),
            "categories": Counter(r["category"] for r in mine),
            "contexts": Counter(c for r in mine for c in r["contexts"].split(", ") if c)}
    return out


def build_report(summary: Dict[str, Any]) -> str:
    lines = ["# Danger-word lexicon — build report", "",
             "Generated by `python -m tools.lexicon_build build` from `data/lexicon/taxonomy.yaml` and the published "
             "lexicons (`docs/lexicon_sources.md`). Entries are drafts until reviewed (`reviewed_by`).", "",
             f"Entries: {summary['entries']}, stored forms: {summary['forms']}.", "",
             "| | uk | en |", "| -- | -- | -- |"]
    uk, en = summary["by_lang"]["uk"], summary["by_lang"]["en"]
    lines += [f"| lemmas | {uk['lemmas']} | {en['lemmas']} |", f"| phrases | {uk['phrases']} | {en['phrases']} |",
              f"| shout-only words | {uk['shout']} | {en['shout']} |"]
    for level in ("L", "M", "H", "HH"):
        lines.append(f"| level {level} | {uk['levels'][level]} | {en['levels'][level]} |")
    for rule in range(1, 7):
        lines.append(f"| rule {rule} | {uk['rules'][rule]} | {en['rules'][rule]} |")
    for axis in ("civil", "medical", "crime", "help", "none"):
        lines.append(f"| axis {axis} | {uk['axes'][axis]} | {en['axes'][axis]} |")
    lines += ["", "## Lexical sources (an entry can have several)", "", "| source | uk | en |", "| -- | -- | -- |"]
    for source in sorted(set(uk["sources"]) | set(en["sources"])):
        lines.append(f"| {source} | {uk['sources'][source]} | {en['sources'][source]} |")
    lines += ["", "## Where I comes from", "", "| I source | uk | en |", "| -- | -- | -- |"]
    for source in sorted(set(uk["i_sources"]) | set(en["i_sources"])):
        lines.append(f"| {source} | {uk['i_sources'][source]} | {en['i_sources'][source]} |")
    lines += ["", "## Categories", "", "| category | uk | en |", "| -- | -- | -- |"]
    for category in sorted(set(uk["categories"]) | set(en["categories"])):
        lines.append(f"| {category} | {uk['categories'][category]} | {en['categories'][category]} |")
    lines += ["", "## Objects (entries typical for each; every word counts everywhere)", "",
              "| object | uk | en |", "| -- | -- | -- |"]
    for context in CONTEXTS:
        lines.append(f"| {context} | {uk['contexts'][context]} | {en['contexts'][context]} |")
    lines += ["", "## Also listed in HurtLex (offensive-word lexicon) — check they are danger words, not insults", ""]
    for lang in ("uk", "en"):
        lines.append(f"- {lang}: " + (", ".join(summary["by_lang"][lang]["hurtlex"]) or "none"))
    lines += ["", f"## Duplicates across categories ({len(summary['duplicates'])}; the higher level is kept)", ""]
    lines += [f"- {lang} «{lemma}»: {a} / {b}" for lang, lemma, a, b in summary["duplicates"]]
    lines += ["", f"## Homographs ({len(summary['homographs'])}): forms that can also be another word", "",
              "Review: a common other reading → add the form to the item's `exclude` list in the taxonomy.", "",
              "| lang | lemma | form | other readings |", "| -- | -- | -- | -- |"]
    lines += [f"| {lang} | {lemma} | {form} | {other} |" for lang, lemma, form, other in summary["homographs"][:400]]
    return "\n".join(lines) + "\n"


def candidates(seed: str = DEFAULT_SEED, raw: str = RAW, report_dir: str = REPORT_DIR, threshold: float = 0.7
               ) -> Dict[str, int]:
    """Words of the sources with a strong fear / anger score that the lexicon lacks → CSV for review."""
    sources = Sources(raw)
    with open(os.path.join(seed, SEED_ENTRIES), encoding="utf-8") as f:
        known = {(r["lemma"], r["lang"]) for r in csv.DictReader(f)}
    rows = {"en": [], "uk": []}
    for word, scores in sorted(sources.nrc.scores.items()):
        best = max(scores.get("fear", 0.0), scores.get("anger", 0.0))
        if best >= threshold and (word, "en") not in known:
            rows["en"].append({"word": word, "fear": scores.get("fear", ""), "anger": scores.get("anger", ""),
                               "grievance": ", ".join(sources.grievance_of(word)),
                               "crisislex": int(word in sources.crisislex)})
    for word, scores in sorted(sources.nrc_uk_scores.items()):
        best = max(scores.get("fear", 0.0), scores.get("anger", 0.0))
        if best >= threshold and (word, "uk") not in known and word:
            rows["uk"].append({"word": word, "fear": scores.get("fear", ""), "anger": scores.get("anger", ""),
                               "english": ", ".join(sorted(sources.nrc_uk[word]))})
    os.makedirs(report_dir, exist_ok=True)
    write_csv(os.path.join(report_dir, "candidates_en.csv"), ("word", "fear", "anger", "grievance", "crisislex"),
              rows["en"])
    write_csv(os.path.join(report_dir, "candidates_uk.csv"), ("word", "fear", "anger", "english"), rows["uk"])
    return {lang: len(values) for lang, values in rows.items()}


STOPWORDS = {"the", "a", "an", "is", "be", "are", "i", "he", "she", "we", "you", "they", "it", "my", "me", "his", "her",
             "our", "in", "on", "of", "to", "at", "and", "or", "not", "no", "have", "has", "get", "got", "with", "from",
             "by", "for", "this", "there", "will", "up", "down", "out", "all", "off", "into", "your", "them", "now",
             "here", "please", "call"}


def shout_candidates(seed: str = DEFAULT_SEED, taxonomy: str = TAXONOMY, report_dir: str = REPORT_DIR,
                     morphology: Optional[Morphology] = None) -> Dict[str, int]:
    """Every content word of the phrases that is not an entry itself → reports/lexicon/shout_candidates.csv with the
    phrases it comes from and whether the taxonomy lists it as a shout-only word (the reviewer's choice)."""
    with open(os.path.join(seed, SEED_ENTRIES), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    words = {(r["lemma"], r["lang"]) for r in rows if r["is_phrase"] == "0" and r["shout"] == "0"}
    chosen = {(r["lemma"], r["lang"]) for r in rows if r["shout"] == "1"}
    morph = morphology or Morphology()
    found: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in rows:
        if r["is_phrase"] != "1":
            continue
        for token in r["lemma"].split():
            if (token, r["lang"]) in words or len(token) < 3 or token in STOPWORDS:
                continue
            if r["lang"] == "uk" and str(morph.uk.parse(token)[0].tag.POS) not in ("NOUN", "VERB", "INFN", "ADJF"):
                continue
            item = found.setdefault((token, r["lang"]), {"lang": r["lang"], "word": token, "phrases": [],
                                                         "categories": set(), "shout_only": 0})
            item["phrases"].append(r["written"])
            item["categories"].add(r["category"])
            item["shout_only"] = int((token, r["lang"]) in chosen)
    out = [{**v, "phrases": "; ".join(v["phrases"][:4]), "categories": ", ".join(sorted(v["categories"]))}
           for _, v in sorted(found.items())]
    os.makedirs(report_dir, exist_ok=True)
    write_csv(os.path.join(report_dir, "shout_candidates.csv"),
              ("lang", "word", "shout_only", "categories", "phrases"), out)
    return {"candidates": len(out), "shout_only": sum(v["shout_only"] for v in out)}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("fetch", "build", "candidates", "shout-candidates", "load"))
    parser.add_argument("--db", default=DEFAULT_DB)
    parser.add_argument("--seed", default=DEFAULT_SEED)
    parser.add_argument("--by", default="tools.lexicon_build")
    args = parser.parse_args(argv)
    if args.command == "fetch":
        fetch()
    elif args.command == "build":
        summary = build(seed=args.seed)
        for lang, values in summary["by_lang"].items():
            print(f"{lang}: {values['lemmas']} lemmas, {values['phrases']} phrases, {values['shout']} shout-only")
        print(f"forms {summary['forms']}, duplicates {len(summary['duplicates'])}, "
              f"homographs {len(summary['homographs'])} → {REPORT_DIR}/build.md")
    elif args.command == "candidates":
        print(candidates(seed=args.seed))
    elif args.command == "shout-candidates":
        print(shout_candidates(seed=args.seed))
    else:
        store = LexiconStore(args.db, SCHEMA)
        count = store.import_seed(args.seed, by=args.by)
        print(f"{count} entries → {args.db} (version {store.version()})")


if __name__ == "__main__":
    main()
