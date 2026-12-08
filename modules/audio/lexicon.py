"""
L1 (TOD-63) danger-word lexicon lookup: the threat level of a speech fragment from the graded lexicon of
``data/lexicon`` (Ukrainian + English, built by ``python -m tools.lexicon_build``, sources in
``docs/lexicon_sources.md``).

Every entry has a level L / M / H / HH (official severity S of the event it signals: 103 call category, Criminal
Code art. 12 class, ДСНС emergency) and an emotion intensity I (NRC Emotion Intensity Lexicon); its danger degree is
d = α·S + (1 − α)·I (``lexicon.alpha``, ``lexicon.levels`` map the levels to numbers — both are read at load time, so
the sensitivity runs need no rebuild).

Lookup, constant time per token whatever the size of the lexicon:

1. ``normalise`` — lower case, apostrophes / quotes unified, punctuation dropped (an exclamation mark is remembered);
2. form → lemma: every inflected form of every lexicon lemma was generated when the entry was added (pymorphy3 with
   the VESUM-based Ukrainian dictionary, lemminflect for English) and stored next to it, so no lemmatiser runs here;
   a token that is no form of the lexicon stays as it is;
3. single words: a hash table lemma → entry;
4. phrases («викличте швидку», "call the police"): an Aho–Corasick automaton over the lemma sequence (pyahocorasick)
   — one pass over the fragment;
5. shout-only words («поліція», «ніж», «кров», «швидка»: a threat only when shouted) count only in a fragment at
   least ``shout_db`` dB above the microphone's background (``loudness_db`` of the speech event);
6. optional, off by default: edit distance 1 for words of 6+ letters (SymSpell-style precomputed deletes) and
   negation («не» / "not" up to 2 tokens before → degree × ``negation_factor``).

Storage: the master copy is the SQLite file ``lexicon.db`` (``modules/audio/lexicon_store.py`` writes it, with a
version and a history); without it the committed seed CSVs are read. ``maybe_reload`` (every ``reload_sec``, called by
``scan``) rebuilds the structures when the file's version changed and swaps them in one assignment, so a word added on
the dashboard counts without a restart.
"""
import csv
import os
import re
import sqlite3
import time
import unicodedata
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from system_setup.logger_setup import init_logger

logger = init_logger()

APOSTROPHES = "ʼ’`´‘"
QUOTES = "«»„“”‟\""
TOKEN = re.compile(r"[\w'\-]+", re.UNICODE)
LEVELS = {"L": 0.25, "M": 0.5, "H": 0.75, "HH": 1.0}
V1_GRADES = {"L": 0.4, "M": 0.4, "H": 0.7, "HH": 1.0}       # A4 (TOD-44) alarming / dangerous / critical
NEGATIONS = frozenset({"не", "ні", "нема", "немає", "not", "no", "never", "don't", "isn't", "wasn't", "aren't"})
DEFAULT_DB = os.path.join("data", "lexicon", "danger_words.sqlite")
DEFAULT_SEED = os.path.join("data", "lexicon")
SEED_ENTRIES = "danger_words.csv"
SEED_FORMS = "danger_forms.csv"
FUZZY_MIN_LEN = 6


def normalise(text: str) -> List[str]:
    """:return: lower-case tokens, apostrophes unified, punctuation dropped"""
    text = unicodedata.normalize("NFC", text or "").lower()
    for mark in APOSTROPHES:
        text = text.replace(mark, "'")
    for mark in QUOTES:
        text = text.replace(mark, " ")
    return [t.strip("-'") for t in TOKEN.findall(text) if t.strip("-'")]


def normal_key(text: str) -> str:
    return " ".join(normalise(text))


def levenshtein(a: str, b: str, limit: int = 3) -> int:
    """:return: edit distance (insert / delete / substitute), early exit above ``limit``"""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        if min(current) > limit:
            return limit + 1
        previous = current
    return previous[-1]


def deletes(word: str) -> Iterable[str]:
    return (word[:i] + word[i + 1:] for i in range(len(word)))


@dataclass(frozen=True)
class Entry:
    lemma: str            # normalised lemma or lemma sequence (phrase)
    lang: str
    category: str
    level: str            # L / M / H / HH
    i: float              # emotion intensity (NRC)
    degree: float         # d = α·S + (1 − α)·I
    is_phrase: bool
    shout: bool = False   # counts only in a loud fragment (≥ lexicon.shout_db above the background)

    @property
    def grade(self) -> float:
        """the A4 (TOD-44) grade of the level (V1 keyword_danger, the audio agent)"""
        return V1_GRADES[self.level]


@dataclass
class Hit:
    start: int            # first token
    size: int             # number of tokens
    entry: Entry
    kind: str             # word | phrase | fuzzy
    heard: str
    distance: int = 0
    negated: bool = False

    def payload(self, factor: float = 1.0) -> Dict[str, Any]:
        out = {"word": self.heard, "entry": self.entry.lemma, "lang": self.entry.lang,
               "category": self.entry.category, "level": self.entry.level, "grade": self.entry.grade,
               "degree": round(self.entry.degree * factor, 4), "kind": self.kind}
        if self.kind == "fuzzy":
            out["distance"] = self.distance
        if self.negated:
            out["negated"] = True
        return out


@dataclass
class Scan:
    tokens: List[str]
    hits: List[Hit]
    exclaimed: bool


class Compiled:
    """The in-memory lookup structures of one lexicon version (immutable once built)."""

    def __init__(self, entries: Sequence[Entry], forms: Iterable[Tuple[str, str, int]], fuzzy: bool = False):
        self.words: Dict[str, Entry] = {}
        self.phrases: Dict[str, Entry] = {}
        self.shouts: Dict[str, Entry] = {}            # words that are a threat only when shouted
        for entry in entries:
            (self.shouts if entry.shout else self.phrases if entry.is_phrase else self.words)[entry.lemma] = entry
        self.forms: Dict[str, str] = {}               # form → lemma (identity forms not stored)
        self.blocked: set = set()                     # forms that are a common other word («ніж» = than)
        for form, lemma, kind in forms:
            if int(kind) == 2:
                self.blocked.add(form)
            elif form != lemma:
                self.forms.setdefault(form, lemma)    # the first registration wins (danger lemmas come first)
        self.automaton = None
        self.by_first: Dict[str, List[Tuple[str, ...]]] = {}    # fallback without pyahocorasick (TOD-66)
        if self.phrases:
            try:
                import ahocorasick
            except ImportError:
                logger.warning("pyahocorasick is not installed: phrases are matched by their first word "
                               "(same results, slower at millions of phrases) — pip install -r requirements.txt")
                for key in self.phrases:
                    words = tuple(key.split())
                    self.by_first.setdefault(words[0], []).append(words)
            else:
                automaton = ahocorasick.Automaton()
                for key in self.phrases:
                    automaton.add_word(f" {key} ", key)
                automaton.make_automaton()
                self.automaton = automaton
        self.deletes: Optional[Dict[str, List[Tuple[str, str]]]] = None     # variant → [(form, lemma)]
        if fuzzy:
            self.deletes = {}
            pairs = [(w, w) for w in self.words]
            pairs += [(f, lemma) for f, lemma in self.forms.items() if lemma in self.words]
            for form, lemma in pairs:
                if len(form) >= FUZZY_MIN_LEN and " " not in form and form not in self.blocked:
                    for variant in deletes(form):
                        self.deletes.setdefault(variant, []).append((form, lemma))

    def __len__(self) -> int:
        return len(self.words) + len(self.phrases) + len(self.shouts)

    def lemma(self, token: str) -> str:
        return self.forms.get(token, token)

    def fuzzy(self, token: str) -> Optional[Tuple[str, int]]:
        """:return: (lexicon lemma, distance 1) of a word of 6+ letters one edit away from a form, or None"""
        if self.deletes is None or len(token) < FUZZY_MIN_LEN:
            return None
        candidates = set(self.deletes.get(token, ()))                    # one letter missing in the token
        for variant in deletes(token):
            if variant in self.blocked:
                continue
            if variant in self.words:                                    # one letter too many
                candidates.add((variant, variant))
            elif self.forms.get(variant) in self.words:
                candidates.add((variant, self.forms[variant]))
            candidates.update(self.deletes.get(variant, ()))             # one letter different
        best = None
        for form, lemma in sorted(candidates):
            if levenshtein(token, form, 1) <= 1 and (best is None or len(form) > len(best[0])):
                best = (form, lemma)
        return None if best is None else (best[1], 1)


class Lexicon:
    """Danger-word lookup over the SQLite master copy (hot reload) or the seed CSVs."""

    def __init__(self, entries: Sequence[Dict[str, Any]] = (), forms: Iterable[Tuple[str, str, int]] = (),
                 alpha: float = 0.5, levels: Optional[Dict[str, float]] = None, fuzzy: bool = False,
                 negation: bool = False, negation_factor: float = 0.3, exclamation_factor: float = 1.0,
                 shout_db: float = 25.0,
                 db: Optional[str] = None, seed: Optional[str] = None, reload_sec: float = 2.0,
                 clock: Callable[[], float] = time.monotonic):
        if not 0.0 <= float(alpha) <= 1.0:
            raise ValueError(f"lexicon alpha must be in [0, 1], got {alpha}")
        self.alpha = float(alpha)
        self.levels = {**LEVELS, **(levels or {})}
        self.fuzzy, self.negation = bool(fuzzy), bool(negation)
        self.negation_factor, self.exclamation_factor = float(negation_factor), float(exclamation_factor)
        self.shout_db = float(shout_db)
        self.db, self.seed = db, seed
        self.reload_sec, self.clock = float(reload_sec), clock
        self.version: Optional[str] = None
        self._stamp: Optional[Tuple[float, int]] = None
        self._checked = clock()
        self.compiled = self._compile(entries, forms)

    # --- loading ----------------------------------------------------------------------------------------------------

    @classmethod
    def load(cls, db: Optional[str] = DEFAULT_DB, seed: Optional[str] = DEFAULT_SEED, **options) -> "Lexicon":
        """:return: the lexicon of the SQLite file ``db`` if it exists, else of the seed CSVs in ``seed``"""
        lexicon = cls(db=db, seed=seed, **options)
        lexicon.reload(force=True)
        return lexicon

    @classmethod
    def from_config(cls, config: Optional[Dict[str, Any]] = None, **overrides) -> "Lexicon":
        """:param config: the whole config (its ``lexicon`` section) or the section itself"""
        cfg = dict((config or {}).get("lexicon", config) or {}) if config else {}
        cfg.update(overrides)
        return cls.load(db=cfg.get("db", DEFAULT_DB), seed=cfg.get("seed", DEFAULT_SEED),
                        alpha=cfg.get("alpha", 0.5), levels=cfg.get("levels"), fuzzy=cfg.get("fuzzy", False),
                        negation=cfg.get("negation", False), negation_factor=cfg.get("negation_factor", 0.3),
                        exclamation_factor=cfg.get("exclamation_factor", 1.0), reload_sec=cfg.get("reload_sec", 2.0),
                        shout_db=cfg.get("shout_db", 25.0))

    def degree(self, level: str, i: float) -> float:
        return round(min(1.0, max(0.0, self.alpha * self.levels[level] + (1 - self.alpha) * float(i))), 4)

    def _compile(self, rows: Sequence[Dict[str, Any]], forms: Iterable[Tuple[str, str, int]]) -> Compiled:
        entries = [Entry(str(r["lemma"]), str(r["lang"]), str(r["category"]), str(r["level"]), float(r["i"]),
                         self.degree(str(r["level"]), float(r["i"])), bool(int(r["is_phrase"])),
                         bool(int(r.get("shout") or 0))) for r in rows]
        return Compiled(entries, forms, self.fuzzy)

    def _stat(self) -> Optional[Tuple[float, int]]:
        try:
            st = os.stat(self.db) if self.db else None
        except OSError:
            return None
        return None if st is None else (st.st_mtime, st.st_size)

    def reload(self, force: bool = False) -> bool:
        """Rebuild from the database (or the seed when there is none) if its version changed.

        :return: True when the structures were rebuilt"""
        stamp = self._stat()
        if stamp is not None:
            if not force and stamp == self._stamp:
                return False
            rows, forms, version = read_db(self.db)
            self._stamp = stamp
            if not force and version == self.version:
                return False
        elif self.seed and (force or self.version is None):
            rows, forms, version = read_seed(self.seed)
        else:
            return False
        compiled = self._compile(rows, forms)
        self.compiled, self.version = compiled, version          # one assignment: readers never see half a lexicon
        return True

    def maybe_reload(self) -> bool:
        now = self.clock()
        if self.db is None or now - self._checked < self.reload_sec:
            return False
        self._checked = now
        return self.reload()

    # --- lookup -----------------------------------------------------------------------------------------------------

    def shouted(self, loudness_db: Optional[float]) -> bool:
        """:return: the fragment is a shout: at least ``shout_db`` above the microphone's background"""
        return loudness_db is not None and float(loudness_db) >= self.shout_db

    def scan(self, text: str, loudness_db: Optional[float] = None) -> Scan:
        """
        :param loudness_db: how loud the fragment was, dB above the microphone's background (None: unknown) — the
                            shout-only words («Поліція!», «Ніж!», «Кров!») count only when it is a shout
        :return: the tokens and every danger word / phrase of the text
        """
        self.maybe_reload()
        lex = self.compiled
        tokens = normalise(text)
        hits: List[Hit] = []
        lemmas = [lex.lemma(t) for t in tokens]
        shout = self.shouted(loudness_db)
        for k, (token, lemma) in enumerate(zip(tokens, lemmas, strict=True)):
            entry = None if token in lex.blocked else lex.words.get(lemma)
            if entry is not None:
                hits.append(Hit(k, 1, entry, "word", token))
                continue
            if shout and lemma in lex.shouts:             # a blocked form counts too: «Ніж!» shouted is a knife
                hits.append(Hit(k, 1, lex.shouts[lemma], "shout", token))
                continue
            known = token in lex.blocked or token in lex.forms     # a real word of another lemma: no near miss
            near = None if known else lex.fuzzy(token)
            if near is not None:
                lemma, distance = near
                hits.append(Hit(k, 1, lex.words[lemma], "fuzzy", token, distance))
        if lex.automaton is not None and tokens:
            line = " " + " ".join(lemmas) + " "
            starts, offset = {}, 1
            for k, lemma in enumerate(lemmas):
                starts[offset] = k
                offset += len(lemma) + 1
            for end, key in lex.automaton.iter(line):
                begin = end - len(key)                     # the character after the leading space
                first = starts.get(begin)
                if first is not None:
                    size = key.count(" ") + 1
                    hits.append(Hit(first, size, lex.phrases[key], "phrase", " ".join(tokens[first:first + size])))
        elif lex.by_first and tokens:
            for first, lemma in enumerate(lemmas):
                for words in lex.by_first.get(lemma, ()):
                    if tuple(lemmas[first:first + len(words)]) == words:
                        hits.append(Hit(first, len(words), lex.phrases[" ".join(words)], "phrase",
                                        " ".join(tokens[first:first + len(words)])))
        if self.negation:
            for hit in hits:
                hit.negated = any(t in NEGATIONS for t in tokens[max(0, hit.start - 2):hit.start])
        return Scan(tokens, hits, "!" in (text or ""))

    def factor(self, hit: Hit, exclaimed: bool) -> float:
        factor = self.negation_factor if hit.negated else 1.0
        return factor * (self.exclamation_factor if exclaimed else 1.0)

    def token_weights(self, scan: Scan) -> Tuple[List[float], List[float]]:
        """:return: (count weight, degree) of every token: the strongest hit covering it (0 for a calm word; a
        negated hit counts ``negation_factor``); a phrase marks each of its tokens"""
        counts = [0.0] * len(scan.tokens)
        degrees = [0.0] * len(scan.tokens)
        for hit in scan.hits:
            factor = self.factor(hit, scan.exclaimed)
            count = self.negation_factor if hit.negated else 1.0
            for k in range(hit.start, hit.start + hit.size):
                counts[k] = max(counts[k], count)
                degrees[k] = max(degrees[k], min(1.0, hit.entry.degree * factor))
        return counts, degrees

    def score(self, text: str, loudness_db: Optional[float] = None) -> Dict[str, Any]:
        """:return: {n_total, n_danger, t_basic = N_dangerous / N_total, t_weighted = Σ degree / N_total, exclaimed,
        shouted, matches (strongest first)} — ``loudness_db``: see ``scan``"""
        scan = self.scan(text, loudness_db)
        counts, degrees = self.token_weights(scan)
        n = len(scan.tokens)
        return {"n_total": n, "n_danger": round(sum(counts), 4),
                "t_basic": round(min(1.0, sum(counts) / n), 4) if n else 0.0,
                "t_weighted": round(min(1.0, sum(degrees) / n), 4) if n else 0.0,
                "degree_sum": round(sum(degrees), 4), "exclaimed": scan.exclaimed,
                "shouted": self.shouted(loudness_db),
                "matches": self.matches(scan)}

    def matches(self, scan: Scan) -> List[Dict[str, Any]]:
        hits = sorted(scan.hits, key=lambda h: (-h.entry.degree * self.factor(h, scan.exclaimed), -h.size,
                                                h.kind == "fuzzy", h.start))
        out, seen = [], set()
        for hit in hits:
            if (hit.heard, hit.entry.lemma) not in seen:
                seen.add((hit.heard, hit.entry.lemma))
                out.append(hit.payload(self.factor(hit, scan.exclaimed)))
        return out

    def __len__(self) -> int:
        return len(self.compiled)


# --- reading the stores ---------------------------------------------------------------------------------------------

ENTRY_COLUMNS = ("lemma", "lang", "category", "level", "i", "is_phrase", "shout")


def read_db(path: str) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str, int]], Optional[str]]:
    """:return: (entries, (form, lemma, kind), version) of the SQLite master copy (read only)"""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        con.row_factory = sqlite3.Row
        rows = [dict(r) for r in con.execute(f"SELECT {', '.join(ENTRY_COLUMNS)} FROM entries ORDER BY is_phrase, id")]
        forms = [(r[0], r[1], r[2]) for r in con.execute("SELECT form, lemma, kind FROM forms ORDER BY kind, rowid")]
        version = con.execute("SELECT value FROM meta WHERE key = 'version'").fetchone()
    finally:
        con.close()
    return rows, forms, None if version is None else str(version[0])


def read_seed(directory: str) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str, int]], Optional[str]]:
    """:return: (entries, (form, lemma, kind), version) of the committed seed CSVs"""
    with open(os.path.join(directory, SEED_ENTRIES), encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["is_phrase"]))
    with open(os.path.join(directory, SEED_FORMS), encoding="utf-8", newline="") as f:
        forms = [(r["form"], r["lemma"], int(r["kind"])) for r in sorted(csv.DictReader(f),
                                                                         key=lambda r: int(r["kind"]))]
    return rows, forms, "seed"
