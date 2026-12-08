"""
L1 (TOD-63) the writable side of the danger-word lexicon: the SQLite master copy (``data/lexicon/schema.sql``) with
a version and a history, the form generator and the emotion intensity of new entries.

* ``Morphology`` — every form of a lemma: pymorphy3 with the Ukrainian dictionary (VESUM-based ``pymorphy3-dicts-uk``)
  and lemminflect for English, imported lazily (only the writer needs them, readers use the stored forms);
* ``Intensity`` — I of a word: NRC Emotion Intensity Lexicon score (fear, or anger for the threat categories) of the
  English word or of the Ukrainian entry's checked gloss, else the mean of its category;
* ``LexiconStore`` — create from the seed CSVs, add / update / delete (each bumps ``meta.version``, which the readers'
  ``Lexicon.maybe_reload`` picks up), search, export back to the seed.
"""
import csv
import json
import os
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from modules.audio.lexicon import LEVELS, SEED_ENTRIES, SEED_FORMS, normal_key, normalise

SCHEMA = os.path.join("data", "lexicon", "schema.sql")
NRC_EIL = os.path.join("data", "lexicon", "raw", "nrc_eil", "NRC-Emotion-Intensity-Lexicon",
                       "NRC-Emotion-Intensity-Lexicon-v1.txt")
AXES = ("medical", "crime", "civil", "help", "none")
ORDER = ("L", "M", "H", "HH")
SEED_COLUMNS = ("lemma", "lang", "category", "axis", "official_code", "event_level", "rule", "level", "s", "i",
                "i_source", "degree", "is_phrase", "shout", "written", "gloss", "sources", "note", "contexts",
                "reviewed_by", "added_at")
CONTEXTS = ("warehouse", "school", "hospital", "police", "fire_station", "street", "home")


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def level_of(event_level: str, rule: int) -> str:
    """:return: the entry level from the event's level and the TOD-63 rule (3 and 6: one level down, never below L;
    4: H; 5: L)"""
    if rule == 4:
        return "H"
    if rule == 5:
        return "L"
    index = ORDER.index(event_level)
    return ORDER[max(0, index - 1)] if rule in (3, 6) else event_level


class Morphology:
    """Lemma and all inflected forms of a word (uk: pymorphy3, en: lemminflect)."""

    def __init__(self):
        self._uk = None

    @property
    def uk(self):
        if self._uk is None:
            import pymorphy3

            self._uk = pymorphy3.MorphAnalyzer(lang="uk")
        return self._uk

    def lemma_forms(self, word: str, lang: str) -> Tuple[str, List[str]]:
        """:return: (normalised lemma, its normalised forms incl. the lemma and the word as written)"""
        word = normal_key(word)
        if not word or " " in word:
            return word, [word]
        if lang == "uk":
            parses = self.uk.parse(word)
            own = [p for p in parses if normal_key(p.normal_form) == word]
            # a form that is also an adjective / participle («впала»): the verb or noun reading is the lemma
            main = [p for p in parses if str(p.tag.POS) in ("NOUN", "VERB", "INFN")] or parses
            lemma = word if own else normal_key(main[0].normal_form)
            # every paradigm of the lemma: both aspects of a verb («викличте» → викликати → «викликай» too)
            chosen = [p for p in [*parses, *self.uk.parse(lemma)] if normal_key(p.normal_form) == lemma]
            forms = {normal_key(x.word) for p in chosen for x in p.lexeme}
        else:
            from lemminflect import getAllInflections, getAllLemmas

            lemmas = getAllLemmas(word)
            own = any(word in values for values in lemmas.values())
            lemma = word if own or not lemmas else next(iter(lemmas.get("VERB") or lemmas.get("NOUN") or
                                                             next(iter(lemmas.values()))))
            forms = {f for values in getAllInflections(lemma).values() for f in values}
        forms = [f for f in forms if f]
        return lemma, list(dict.fromkeys([lemma, word, *sorted(forms)]))

    def phrase(self, text: str, lang: str, known: Optional[Dict[str, str]] = None
               ) -> Tuple[str, List[Tuple[str, str]]]:
        """
        :param known: form → lemma the readers already use (the stored forms): a word of the phrase that is such a
                      form gets that lemma, so the phrase is found exactly as the readers lemmatise the text
        :return: (lemma sequence, (form, lemma) of the words of the phrase that are not ``known`` yet)
        """
        known = known or {}
        lemmas, forms = [], []
        for token in normalise(text):
            if token in known:
                lemmas.append(known[token])
                continue
            lemma, token_forms = self.lemma_forms(token, lang)
            lemmas.append(lemma)
            forms += [(f, lemma) for f in token_forms if f not in known]
        return " ".join(lemmas), forms

    def homographs(self, form: str, lemma: str, lang: str) -> List[str]:
        """:return: other lemmas the form can be read as (uk only) — listed for the reviewer"""
        if lang != "uk" or " " in form:
            return []
        return sorted({normal_key(p.normal_form) for p in self.uk.parse(form)} - {lemma})


class Intensity:
    """NRC Emotion Intensity Lexicon (Mohammad 2018) scores of English words, fear / anger."""

    def __init__(self, path: str = NRC_EIL):
        self.scores: Dict[str, Dict[str, float]] = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) == 3 and parts[2].replace(".", "", 1).isdigit():
                        self.scores.setdefault(parts[0], {})[parts[1]] = float(parts[2])

    def __bool__(self) -> bool:
        return bool(self.scores)

    def of(self, english: str, emotion: str) -> Optional[float]:
        """:return: the score of the word (or the highest of the words of a phrase), None if NRC has none"""
        values = []
        for word in [english, *normalise(english)]:
            for candidate in [word, *self._lemmas(word)]:
                score = (self.scores.get(candidate) or {}).get(emotion)
                if score is not None:
                    values.append(score)
        return max(values) if values else None

    @staticmethod
    def _lemmas(word: str) -> List[str]:
        try:
            from lemminflect import getAllLemmas
        except ImportError:                     # the readers never need it; the builder has it
            return []
        return [lemma for values in getAllLemmas(word).values() for lemma in values if lemma != word]


class LexiconStore:
    """Read / write access to the SQLite master copy."""

    def __init__(self, path: str, schema: str = SCHEMA, seed: Optional[str] = None,
                 morphology: Optional[Morphology] = None, intensity: Optional[Intensity] = None):
        self.path, self.schema = path, schema
        self.morphology = morphology or Morphology()
        self._intensity = intensity
        fresh = not os.path.exists(path)
        if os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        with self.connect() as con, open(schema, encoding="utf-8") as f:
            con.executescript(f.read())
        if fresh and seed:
            self.import_seed(seed)

    @property
    def intensity(self) -> Intensity:
        if self._intensity is None:
            self._intensity = Intensity()
        return self._intensity

    def connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        return con

    def version(self) -> int:
        with self.connect() as con:
            row = con.execute("SELECT value FROM meta WHERE key = 'version'").fetchone()
        return int(row[0]) if row else 0

    @staticmethod
    def _bump(con: sqlite3.Connection) -> int:
        row = con.execute("SELECT value FROM meta WHERE key = 'version'").fetchone()
        version = (int(row[0]) if row else 0) + 1
        con.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('version', ?)", (str(version),))
        return version

    # --- seed -------------------------------------------------------------------------------------------------------

    def import_seed(self, directory: str, by: str = "seed") -> int:
        """Replace the content by the seed CSVs (one version). :return: number of entries"""
        with open(os.path.join(directory, SEED_ENTRIES), encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        with open(os.path.join(directory, SEED_FORMS), encoding="utf-8", newline="") as f:
            forms = list(csv.DictReader(f))
        with self.connect() as con:
            version = self._bump(con)
            con.execute("DELETE FROM entries")
            con.execute("DELETE FROM forms")
            con.executemany(f"INSERT INTO entries ({', '.join(SEED_COLUMNS)}, version) VALUES "
                            f"({', '.join('?' * len(SEED_COLUMNS))}, ?)",
                            [[r[c] for c in SEED_COLUMNS] + [version] for r in rows])
            con.executemany("INSERT OR IGNORE INTO forms (form, lemma, lang, kind) VALUES (?, ?, ?, ?)",
                            [(r["form"], r["lemma"], r["lang"], int(r["kind"])) for r in forms])
            con.execute("INSERT INTO history (version, at, action, lemma, lang, by, after) VALUES "
                        "(?, ?, 'seed', '*', '*', ?, ?)", (version, now_iso(), by, json.dumps({"entries": len(rows)})))
        return len(rows)

    def export_seed(self, directory: str) -> Tuple[int, int]:
        """Write the current content as the seed CSVs. :return: (entries, forms)"""
        with self.connect() as con:
            rows = [dict(r) for r in con.execute(f"SELECT {', '.join(SEED_COLUMNS)} FROM entries "
                                                 "ORDER BY lang, is_phrase, category, lemma")]
            forms = [dict(r) for r in con.execute("SELECT form, lemma, lang, kind FROM forms "
                                                  "ORDER BY kind, lang, lemma, form")]
        write_csv(os.path.join(directory, SEED_ENTRIES), SEED_COLUMNS, rows)
        write_csv(os.path.join(directory, SEED_FORMS), ("form", "lemma", "lang", "kind"), forms)
        return len(rows), len(forms)

    # --- queries ----------------------------------------------------------------------------------------------------

    def search(self, query: str = "", lang: Optional[str] = None, category: Optional[str] = None,
               limit: int = 100, offset: int = 0, context: Optional[str] = None) -> Dict[str, Any]:
        """:return: {total, entries} — matching lemma / written word / gloss (substring)"""
        where, args = [], []
        if query:
            where.append("(lemma LIKE ? OR written LIKE ? OR gloss LIKE ?)")
            args += [f"%{query.lower()}%"] * 3
        if lang:
            where.append("lang = ?")
            args.append(lang)
        if category:
            where.append("category = ?")
            args.append(category)
        if context:
            where.append("(', ' || contexts || ',') LIKE ?")
            args.append(f"%, {context},%")
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        with self.connect() as con:
            total = con.execute(f"SELECT COUNT(*) FROM entries {clause}", args).fetchone()[0]
            rows = [dict(r) for r in con.execute(f"SELECT * FROM entries {clause} ORDER BY lang, category, lemma "
                                                 "LIMIT ? OFFSET ?", [*args, int(limit), int(offset)])]
        return {"total": total, "entries": rows}

    def categories(self) -> List[Dict[str, Any]]:
        """:return: one row per category: axis, code, event level, rule, level, entries, mean I per emotion"""
        with self.connect() as con:
            return [dict(r) for r in con.execute(
                "SELECT category, axis, official_code, event_level, rule, level, COUNT(*) AS entries, "
                "ROUND(AVG(i), 4) AS mean_i FROM entries GROUP BY category ORDER BY category")]

    def get(self, entry_id: int) -> Optional[Dict[str, Any]]:
        with self.connect() as con:
            row = con.execute("SELECT * FROM entries WHERE id = ?", (int(entry_id),)).fetchone()
        return dict(row) if row else None

    def history(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self.connect() as con:
            return [dict(r) for r in con.execute("SELECT * FROM history ORDER BY rowid DESC LIMIT ?", (int(limit),))]

    # --- changes ----------------------------------------------------------------------------------------------------

    def _category(self, con: sqlite3.Connection, category: str) -> Dict[str, Any]:
        row = con.execute("SELECT axis, official_code, event_level, rule, contexts FROM entries WHERE category = ? "
                          "LIMIT 1",
                          (category,)).fetchone()
        if row is None:
            raise ValueError(f"unknown category {category!r} (add new categories to data/lexicon/taxonomy.yaml)")
        return dict(row)

    def _intensity_of(self, con: sqlite3.Connection, english: str, category: str) -> Tuple[float, str]:
        """:return: (I, its source): NRC score of the category's emotion (anger for threat categories — the one its
        entries were scored with), else the category mean"""
        used = Counter(r[0].split()[1] for r in con.execute(
            "SELECT i_source FROM entries WHERE category = ? AND i_source LIKE 'NRC-EIL %'", (category,)))
        emotion = used.most_common(1)[0][0] if used else "fear"
        score = self.intensity.of(english, emotion) if english else None
        if score is not None:
            return score, f"NRC-EIL {emotion}"
        row = con.execute("SELECT AVG(i) FROM entries WHERE category = ?", (category,)).fetchone()
        return round(float(row[0] or 0.5), 4), "category mean"

    def add(self, word: str, lang: str, category: str, source: str, by: str, gloss: str = "",
            level: Optional[str] = None, rule: Optional[int] = None, note: str = "",
            shout: bool = False) -> Dict[str, Any]:
        """Add a word or phrase of an existing category (its axis / code / event level; ``level`` / ``rule`` override
        with a reason in ``note``; ``shout``: a word that counts only when shouted). :return: the new entry"""
        if lang not in ("uk", "en"):
            raise ValueError("lang must be uk or en")
        if not (source or "").strip():
            raise ValueError("every entry needs a source")
        written = (word or "").strip()
        if not normalise(written):
            raise ValueError("empty word")
        phrase = len(normalise(written)) > 1
        if phrase and shout:
            raise ValueError("a shout-only entry is one word")
        if phrase:
            with self.connect() as con:
                known = {}
                for form, lem in con.execute("SELECT form, lemma FROM forms WHERE kind < 2 ORDER BY kind, rowid"):
                    known.setdefault(form, lem)
            lemma, forms = self.morphology.phrase(written, lang, known)
            kind = 1
        else:
            lemma, word_forms = self.morphology.lemma_forms(written, lang)
            forms, kind = [(f, lemma) for f in word_forms], 0
        with self.connect() as con:
            base = self._category(con, category)
            rule = int(rule if rule is not None else base["rule"])
            level = level or level_of(base["event_level"], rule)
            if level not in LEVELS:
                raise ValueError(f"level must be one of {tuple(LEVELS)}")
            if con.execute("SELECT 1 FROM entries WHERE lemma = ? AND lang = ? AND shout = ?",
                           (lemma, lang, int(shout))).fetchone():
                raise ValueError(f"{lemma!r} ({lang}) is already in the lexicon")
            i, i_source = self._intensity_of(con, written if lang == "en" else gloss, category)
            degree = round(0.5 * LEVELS[level] + 0.5 * i, 4)
            version = self._bump(con)
            row = {"lemma": lemma, "lang": lang, "category": category, "axis": base["axis"],
                   "official_code": base["official_code"], "event_level": base["event_level"], "rule": rule,
                   "level": level, "s": LEVELS[level], "i": i, "i_source": i_source, "degree": degree,
                   "is_phrase": int(phrase), "shout": int(shout), "written": written, "gloss": gloss,
                   "sources": source.strip(),
                   "note": note, "contexts": base["contexts"], "reviewed_by": by, "added_at": now_iso(),
                   "version": version}
            cur = con.execute(f"INSERT INTO entries ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
                              list(row.values()))
            con.executemany("INSERT OR IGNORE INTO forms (form, lemma, lang, kind) VALUES (?, ?, ?, ?)",
                            [(f, lem, lang, kind) for f, lem in forms])
            con.execute("INSERT INTO history (version, at, action, lemma, lang, by, after) VALUES "
                        "(?, ?, 'add', ?, ?, ?, ?)", (version, now_iso(), lemma, lang, by, json.dumps(row)))
        return {"id": cur.lastrowid, **row}

    def update(self, entry_id: int, by: str, **fields) -> Dict[str, Any]:
        """Change level / rule / gloss / sources / note / category of an entry. :return: the entry after"""
        allowed = {"level", "rule", "gloss", "sources", "note", "category", "i"}
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"cannot change {sorted(unknown)}")
        before = self.get(entry_id)
        if before is None:
            raise KeyError(entry_id)
        after = {**before, **{k: v for k, v in fields.items() if v is not None}}
        if "sources" in fields and not str(after["sources"]).strip():
            raise ValueError("every entry needs a source")
        with self.connect() as con:
            if after["category"] != before["category"]:
                after.update(self._category(con, after["category"]))
            if "level" not in fields and ("rule" in fields or after["category"] != before["category"]):
                after["level"] = level_of(after["event_level"], int(after["rule"]))
            if after["level"] not in LEVELS:
                raise ValueError(f"level must be one of {tuple(LEVELS)}")
            after["s"] = LEVELS[after["level"]]
            after["degree"] = round(0.5 * after["s"] + 0.5 * float(after["i"]), 4)
            after["version"] = self._bump(con)
            after["reviewed_by"] = by
            keys = ("category", "axis", "official_code", "event_level", "rule", "level", "s", "i", "degree", "gloss",
                    "sources", "note", "contexts", "reviewed_by", "version")
            con.execute(f"UPDATE entries SET {', '.join(f'{k} = ?' for k in keys)} WHERE id = ?",
                        [after[k] for k in keys] + [int(entry_id)])
            con.execute("INSERT INTO history (version, at, action, lemma, lang, by, before, after) VALUES "
                        "(?, ?, 'update', ?, ?, ?, ?, ?)", (after["version"], now_iso(), before["lemma"],
                                                           before["lang"], by, json.dumps(before), json.dumps(after)))
        return after

    def delete(self, entry_id: int, by: str) -> Dict[str, Any]:
        before = self.get(entry_id)
        if before is None:
            raise KeyError(entry_id)
        with self.connect() as con:
            version = self._bump(con)
            con.execute("DELETE FROM entries WHERE id = ?", (int(entry_id),))
            if not con.execute("SELECT 1 FROM entries WHERE lemma = ? AND lang = ?",
                               (before["lemma"], before["lang"])).fetchone():      # forms shared by word / shout
                con.execute("DELETE FROM forms WHERE lemma = ? AND lang = ? AND kind = 0",
                            (before["lemma"], before["lang"]))
            con.execute("INSERT INTO history (version, at, action, lemma, lang, by, before) VALUES "
                        "(?, ?, 'delete', ?, ?, ?, ?)", (version, now_iso(), before["lemma"], before["lang"], by,
                                                          json.dumps(before)))
        return before


def write_csv(path: str, columns: Sequence[str], rows: Iterable[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
