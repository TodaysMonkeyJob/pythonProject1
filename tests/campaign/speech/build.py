"""
T4 (TOD-76) speech data set: labelled fragments → ``data/campaign/audio/`` (git-ignored WAV, 16 kHz mono) +
``tests/campaign/speech/manifest.csv`` (committed: file, source, licence, reference text, language, condition,
loudness, expected danger words, expected R3)::

    python -m tests.campaign.speech.build [--seed 42]

Sources (only own or openly licensed material):

* **FLEURS** (Conneau et al. 2022, CC BY 4.0) — natural read speech, Ukrainian and English dev splits: calm
  fragments (negatives, speaker variety) and the carrier sentences of the mixed fragments. Mozilla Common Voice is no
  longer downloadable without an account (Mozilla Data Collective since October 2025), so FLEURS takes its place.
* **Danger phrases, synthetic** — macOS text-to-speech (uk: Lesya; en: several voices) at three speaking rates,
  spoken normally, "shouted" (+14 dB, soft-clipped — a loud raised voice at the microphone) and from afar (−18 dB +
  a room reverberation). Synthetic speech is easier than real people; these fragments stand in until real recordings
  exist.
* **Own recordings** — every WAV in ``data/campaign/audio/own/<speaker>/`` listed in its ``manifest.csv`` (see
  ``RECORDING.md``) is added as it is (real room, real microphone).
* **Mixed** — a danger phrase appended to a calm FLEURS sentence ("one danger word in a long sentence").
* **Noise** (applied at run time by ``t4.py``) — babble of three other FLEURS speakers and white noise at SNR 20, 10,
  5, 0 dB.

Expected danger words = the lexicon's matches in the *reference* text at the fragment's loudness; expected R3 = the
R3 table at the crisp terms of the reference threat and the loudness (``oracle.r3``).
"""
import argparse
import csv
import os
import subprocess
import tempfile
from typing import Any, Dict, List

import numpy as np
import soundfile as sf

from tests.campaign import oracle
from tests.campaign.common import REPO, RAW

AUDIO = os.path.join(REPO, "data", "campaign", "audio")
OWN = os.path.join(AUDIO, "own")
MANIFEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "manifest.csv")
FLEURS = os.path.join(RAW, "fleurs")
RATE = 16000
FLEURS_LICENCE = "CC BY 4.0 (Conneau et al. 2022, FLEURS, google/fleurs @70bb2e84)"
TTS_LICENCE = "synthetic: macOS text-to-speech, generated for this test (not redistributed)"
LOUD = {"normal": 10.0, "shout": 30.0, "far": 4.0}         # dB above the room's background (loudness_db)

DANGER_UK = [
    ("fire", "Пожежа!"), ("fire", "Горить! Рятуйте!"), ("fire", "Пожежа на складі, всі на вихід!"),
    ("fire", "Дим у коридорі, викликайте пожежних!"), ("help", "Допоможіть!"), ("help", "Допоможіть, будь ласка!"),
    ("help", "Рятуйте!"), ("medical", "Викличте швидку, людині погано!"), ("medical", "Він не дихає!"),
    ("medical", "Людина впала і не рухається"), ("medical", "У нього серцевий напад"),
    ("crime", "Поліція!"), ("crime", "Викличте поліцію!"), ("crime", "Він з ножем!"), ("crime", "У нього пістолет!"),
    ("crime", "Не підходь, вб'ю!"), ("crime", "Віддай гроші, бо вб'ю!"), ("crime", "Мене б'ють, допоможіть!"),
    ("crime", "Відпусти мене!"), ("crime", "Грабіжник у магазині!"), ("civil", "Тут газ, усі на вихід!"),
    ("civil", "Вибух у цеху!"), ("civil", "Стріляють!"), ("civil", "Повітряна тривога, всі в укриття!"),
    ("civil", "Обвал, тут люди під завалом!"), ("help", "Мені погано, допоможіть"),
    ("crime", "Він погрожує мені ножем"), ("fire", "Загоряння в серверній!"), ("medical", "Кровотеча, потрібен лікар!"),
    ("crime", "Напад на охоронця!"),
]
DANGER_EN = [("fire", "Fire! Fire!"), ("help", "Help me!"), ("medical", "Call an ambulance, he is not breathing!"),
             ("crime", "He has a knife!"), ("crime", "Call the police!"), ("civil", "Gas leak, everybody out!"),
             ("crime", "Help, he is attacking me!"), ("civil", "There was an explosion!"),
             ("medical", "Someone collapsed, get a doctor!"), ("crime", "Drop the gun!")]
EN_VOICES = ["Samantha", "Alex", "Daniel", "Karen", "Moira", "Fred", "Albert"]


def _voices() -> List[str]:
    out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
    return [line.split()[0] for line in out.splitlines() if line.split()]


def tts(text: str, voice: str, rate: int) -> np.ndarray:
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "x.aiff")
        subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", path, text], check=True)
        audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return resample(audio, sr)


def resample(audio: np.ndarray, sr: int) -> np.ndarray:
    if sr == RATE:
        return audio.astype(np.float32)
    n = int(round(len(audio) * RATE / sr))
    return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)


def level(audio: np.ndarray, dbfs: float) -> np.ndarray:
    rms = float(np.sqrt(np.mean(audio ** 2))) or 1e-9
    return (audio * 10 ** (dbfs / 20) / rms).astype(np.float32)


def condition(audio: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    x = level(audio, -26.0)
    if kind == "shout":
        x = np.tanh(level(x, -12.0) * 1.8) / 1.2                       # louder, soft-clipped
    elif kind == "far":
        rir = np.exp(-np.arange(int(0.35 * RATE)) / (0.08 * RATE)) * rng.normal(0, 1, int(0.35 * RATE))
        rir[0] = 1.0
        x = np.convolve(x, rir / np.abs(rir).sum() * 6)[:len(x) + int(0.2 * RATE)]
        x = level(x, -44.0)
    return x.astype(np.float32)


def fleurs(lang: str) -> List[Dict[str, Any]]:
    path = os.path.join(FLEURS, lang, "dev.tsv")
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                rows.append({"file": os.path.join(FLEURS, lang, "dev", parts[1]), "text": parts[2]})
    return [r for r in rows if os.path.exists(r["file"])]


def load(path: str) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return resample(audio, sr)


def expected(text: str, loud: float) -> Dict[str, Any]:
    words = oracle._words()
    matches = words.find(text, loud)
    threat = oracle.threat_of(text, loud)
    return {"expected_words": "|".join(sorted({m.entry for m in matches})),
            "expected_categories": "|".join(sorted({m.category for m in matches})),
            "expected_threat": round(threat, 4), "expected_r3": oracle.r3(threat, loud)}


def write(audio: np.ndarray, rel: str) -> str:
    path = os.path.join(AUDIO, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, np.clip(audio, -1, 1), RATE, subtype="PCM_16")
    return rel


def build(seed: int) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, Any]] = []
    for lang, code, n in (("uk_ua", "uk", 150), ("en_us", "en", 75)):
        items = fleurs(lang)
        for k, i in enumerate(sorted(rng.choice(len(items), size=min(n, len(items)), replace=False))):
            item = items[i]
            audio = condition(load(item["file"]), "normal", rng)
            rel = write(audio, f"fleurs/{code}_{k:03d}.wav")
            rows.append({"id": f"fl_{code}_{k:03d}", "file": rel, "source": "fleurs", "licence": FLEURS_LICENCE,
                         "language": code, "kind": "calm", "condition": "normal", "category": "", "speaker": "fleurs",
                         "text": item["text"], "loudness_db": LOUD["normal"], **expected(item["text"], LOUD["normal"])})
    voices = set(_voices())
    en_voices = [v for v in EN_VOICES if v in voices] or ["Samantha"]
    k = 0
    for category, text in DANGER_UK:
        for cond, rate in (("normal", 180), ("shout", 210), ("far", 160)):
            audio = condition(tts(text, "Lesya", rate), cond, rng)
            rel = write(audio, f"tts/uk_{k:03d}_{cond}.wav")
            rows.append({"id": f"tts_uk_{k:03d}_{cond}", "file": rel, "source": "tts", "licence": TTS_LICENCE,
                         "language": "uk", "kind": "danger", "condition": cond, "category": category,
                         "speaker": "Lesya", "text": text, "loudness_db": LOUD[cond], **expected(text, LOUD[cond])})
        k += 1
    for j, (category, text) in enumerate(DANGER_EN):
        voice = en_voices[j % len(en_voices)]
        for cond, rate in (("normal", 180), ("shout", 210)):
            audio = condition(tts(text, voice, rate), cond, rng)
            rel = write(audio, f"tts/en_{j:03d}_{cond}.wav")
            rows.append({"id": f"tts_en_{j:03d}_{cond}", "file": rel, "source": "tts", "licence": TTS_LICENCE,
                         "language": "en", "kind": "danger", "condition": cond, "category": category, "speaker": voice,
                         "text": text, "loudness_db": LOUD[cond], **expected(text, LOUD[cond])})
    calm = fleurs("uk_ua")
    for m in range(30):
        carrier = calm[int(rng.integers(len(calm)))]
        category, phrase = DANGER_UK[int(rng.integers(len(DANGER_UK)))]
        speech = condition(load(carrier["file"]), "normal", rng)
        danger = condition(tts(phrase, "Lesya", 180), "normal", rng)
        audio = np.concatenate([speech, np.zeros(int(0.3 * RATE), np.float32), danger])
        text = f"{carrier['text']} {phrase}"
        rel = write(audio, f"mixed/uk_{m:03d}.wav")
        rows.append({"id": f"mix_uk_{m:03d}", "file": rel, "source": "fleurs+tts", "licence": f"{FLEURS_LICENCE}; "
                     f"{TTS_LICENCE}", "language": "uk", "kind": "mixed", "condition": "normal", "category": category,
                     "speaker": "fleurs+Lesya", "text": text, "loudness_db": LOUD["normal"],
                     **expected(text, LOUD["normal"])})
    rows += own()
    return rows


def own() -> List[Dict[str, Any]]:
    """Own recordings listed in data/campaign/audio/own/<speaker>/manifest.csv (RECORDING.md)"""
    rows = []
    if not os.path.isdir(OWN):
        return rows
    for speaker in sorted(os.listdir(OWN)):
        path = os.path.join(OWN, speaker, "manifest.csv")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                loud = LOUD.get(r.get("condition", "normal"), LOUD["normal"])
                rel = os.path.join("own", speaker, r["file"])
                if not os.path.exists(os.path.join(AUDIO, rel)):
                    continue
                rows.append({"id": f"own_{speaker}_{os.path.splitext(r['file'])[0]}", "file": rel, "source": "own",
                             "licence": "own recording (consent in RECORDING.md), not redistributed",
                             "language": r.get("language", "uk"), "kind": r.get("kind", "danger"),
                             "condition": r.get("condition", "normal"), "category": r.get("category", ""),
                             "speaker": speaker, "text": r["text"], "loudness_db": loud, **expected(r["text"], loud)})
    return rows


COLUMNS = ["id", "file", "source", "licence", "language", "kind", "condition", "category", "speaker", "text",
           "loudness_db", "expected_words", "expected_categories", "expected_threat", "expected_r3"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    rows = build(args.seed)
    with open(MANIFEST, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    danger = sum(bool(r["expected_words"]) for r in rows)
    print(f"{len(rows)} fragments ({danger} with expected danger words) → {os.path.relpath(MANIFEST, REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
