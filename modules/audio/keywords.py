"""
Danger words in transcripts. Since L1 (TOD-63) the words come from the graded danger-word lexicon
(``modules/audio/lexicon.py``, ``data/lexicon``; the old ``config/danger_words.yaml`` list is gone); this module keeps
the interface the A4 (TOD-44) audio subsystem, the microphone controller, the audio agent and the V2 acoustic
subsystem use:

* ``grade(text)`` → (``keyword_danger`` = the A4 grade of the strongest word: L / M → 0.4 alarming, H → 0.7
  dangerous, HH → 1.0 critical, ``lexicon.v1_grades``; matches) — the V1 term peaks stay;
* ``threat(text, mode)`` — V2-4 (TOD-60) threat level of one speech fragment: ``count`` t = N_dangerous / N_total,
  ``weighted`` t = Σ d / N_total with the lexicon's danger degree d = α·S + (1 − α)·I;
* ``find`` / ``token_grades`` — the matches and the degree of every token.
"""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from modules.audio.lexicon import V1_GRADES, Lexicon, levenshtein, normalise

THREAT_MODES = ("count", "weighted")

__all__ = ["THREAT_MODES", "DangerWords", "Match", "levenshtein", "normalise"]


@dataclass
class Match:
    word: str            # as heard
    entry: str           # lexicon lemma (or lemma sequence)
    grade: float         # A4 grade of the level
    level: str           # L / M / H / HH
    kind: str            # word | phrase | shout | fuzzy
    degree: float = 0.0  # d = α·S + (1 − α)·I
    category: str = ""
    distance: int = 0
    negated: bool = False

    def payload(self) -> Dict[str, Any]:
        out = {"word": self.word, "entry": self.entry, "grade": self.grade, "level": self.level, "kind": self.kind,
               "degree": self.degree, "category": self.category}
        if self.kind == "fuzzy":
            out["distance"] = self.distance
        if self.negated:
            out["negated"] = True
        return out


class DangerWords:
    def __init__(self, lexicon: Lexicon, v1_grades: Optional[Dict[str, float]] = None):
        self.lexicon = lexicon
        self.v1_grades = {**V1_GRADES, **(v1_grades or {})}

    @classmethod
    def load(cls, config: Optional[Dict[str, Any]] = None, **overrides) -> "DangerWords":
        """:param config: the whole config or its ``lexicon`` section (absent → the defaults: the SQLite master copy
        ``data/lexicon/danger_words.sqlite`` if it exists, else the committed seed)"""
        cfg = dict((config or {}).get("lexicon", config) or {}) if config else {}
        cfg.update(overrides)
        return cls(Lexicon.from_config(cfg), cfg.get("v1_grades"))

    def _matches(self, text: str, loudness_db: Optional[float] = None) -> List[Match]:
        out = []
        for m in self.lexicon.score(text, loudness_db)["matches"]:
            out.append(Match(m["word"], m["entry"], self.v1_grades[m["level"]], m["level"], m["kind"], m["degree"],
                             m["category"], m.get("distance", 0), bool(m.get("negated"))))
        return out

    def find(self, text: str, loudness_db: Optional[float] = None) -> List[Match]:
        """:return: every danger word / phrase in the text, strongest first (``loudness_db``: dB above the
        background — shout-only words count only in a shout)"""
        return self._matches(text, loudness_db)

    def token_grades(self, text: str, loudness_db: Optional[float] = None) -> Tuple[List[str], List[float]]:
        """:return: (tokens, danger degree of every token: the strongest match covering it, 0 for a calm word)"""
        scan = self.lexicon.scan(text, loudness_db)
        return scan.tokens, self.lexicon.token_weights(scan)[1]

    def threat(self, text: str, mode: str = "weighted", loudness_db: Optional[float] = None) -> Dict[str, Any]:
        """
        Threat level of one speech fragment (one VAD segment):

        * ``weighted`` (default) — t = Σ d_i / N_total, d_i = the danger degree of word i (0 for an ordinary word):
          «Пожежа!» → d(пожежа); one danger word among 17 → d / 17;
        * ``count`` (for comparison) — t = N_dangerous / N_total (2 dangerous of 8 words → 0.25; «Пожежа!» → 1.0).

        :return: {threat, words, dangerous, degree_sum, t_basic, t_weighted, exclaimed, matches}; empty → threat 0
        """
        if mode not in THREAT_MODES:
            raise ValueError(f"threat mode must be one of {THREAT_MODES}, got {mode!r}")
        score = self.lexicon.score(text, loudness_db)
        value = score["t_basic"] if mode == "count" else score["t_weighted"]
        return {"threat": value, "words": score["n_total"], "dangerous": score["n_danger"],
                "degree_sum": score["degree_sum"], "t_basic": score["t_basic"], "t_weighted": score["t_weighted"],
                "exclaimed": score["exclaimed"], "shouted": score["shouted"], "matches": score["matches"][:3]}

    def grade(self, text: str, loudness_db: Optional[float] = None) -> Tuple[float, List[Match]]:
        """:return: (keyword_danger 0..1 = the A4 grade of the strongest match, matches)"""
        matches = self.find(text, loudness_db)
        return max((m.grade for m in matches if not m.negated), default=0.0), matches
