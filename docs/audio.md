# Audio subsystem (A4 / TOD-44)

Risk 3 of the autonomous hierarchical fuzzy system: `intensity × sound_type_danger × keyword_danger ×
speaker_unknown` → `config/fuzzy/audio.yaml` (108-rule table of `modules/hfs/policy.py` `audio()`, exactly
monotonic: `reports/surfaces/`).

| Input | Source | Notes |
| -- | -- | -- |
| `intensity` | `modules/audio/intensity.py` → `audio_level` events | dB above **this microphone's** background: the 20th percentile of per-second levels over 5 min, or a calibrated `audio.mic.background_db`; smoothed 2 s |
| `sound_type_danger` | `modules/audio/noise_stage.py` + `sound_type.py` → `sound_type` events | the background around every speech segment and every non-speech burst (+10 dB, 0.3–3 s) classified; danger from `config/audio_types.yaml` |
| `keyword_danger` | `modules/audio/keywords.py` over the L1 lexicon (`modules/audio/lexicon.py`, `data/lexicon`, `docs/lexicon_sources.md`) | graded words and phrases UA + EN (levels L, M → alarming 0.4, H → dangerous 0.7, HH → critical 1.0, `lexicon.v1_grades`); every inflected form, phrases on lemmas, optional edit distance; `danger_words` in every `speech` event |
| `speaker_unknown` | speaker identification (F10) | known 0, uncertain 0.5, unknown 1 |

## Troubleshooting: no speech, no R3 (B1 / TOD-66)

The order of the pipeline: microphone frames (30 ms, 16 kHz) → loudness above this microphone's background
(`audio_level`) → WebRTC VAD → speech segment → **gain to `audio.mic.asr_target_dbfs` (−20 dBFS, at most
`asr_max_gain_db` 40 dB)** → Whisper → lexicon (`danger_words`, `loudness_db` of the segment) → `speech` event → HFS.

* **Whisper hears nothing** («Whisper не почув мови» in `trust_evidence`, no `speech` events, `sound` events do
  arrive): a laptop microphone records speech at −50 … −65 dBFS; local Whisper then returns nothing or invents an
  English sentence. Since TOD-66 every segment is raised before Whisper (measured on synthetic Ukrainian speech:
  −50 … −65 dBFS raw → empty / English; raised → recognised). The log says how loud a dropped segment was.
* **R3 never rises although speech is recognised**: check that the `hfs` module runs (`module_restarted` /
  `module_error` alerts). `main.py` names the packages of `requirements.txt` the interpreter lacks at start; a module
  that crashes publishes `module_error` with the exception and a hint (e.g. `pyahocorasick` missing in another
  virtual environment — run `<that python> -m pip install -r requirements.txt`).
* **A microphone sends nothing**: no frame for `audio.mic.no_signal_sec` (10 s) → `device_health` `no_signal`
  («звук: немає сигналу»), a microphone that cannot be opened → `open_failed` with the error; both in the log, on the
  Devices page and excluded by the HFS (`hfs.health.exclude`) until the sound is back.
* **Text comes a minute late**: every `speech` event carries `timing_sec` {queue, asr, speaker, total} and the log
  prints one line per segment. Local Whisper base transcribes 3 s of speech in ≈ 1.1 s on the dev Mac (speaker
  identification ≈ 0.03 s). A location in multiagent mode uses Azure Whisper; it used the LLM's 30 s timeout × 2 tries
  (+ a second request when the language is not uk / en), so a slow Azure held phrases 60–95 s. Since TOD-66 Azure
  gets `audio.mic.azure_timeout_sec` (10 s, no retry) and the segment is then transcribed locally.
* **One microphone never gives text while another one in the room does**: set `audio.mic.debug_dir` (e.g.
  `data/audio_debug`, git-ignored) — segments Whisper heard no speech in are kept as WAV, as recorded and as sent, to
  listen to what the microphone delivers.
* **The «Розмова» tab shows a location**: speech of a microphone in another location (e.g. a phone in `unassigned`)
  appears there, not here — assign the microphone on the Devices page.
* The Devices page shows for every microphone its live loudness above the background and the last recognised phrase.
* End-to-end test: `tests/test_audio_e2e.py` (frames → controller → Whisper → lexicon → R3); with real Whisper on
  macOS: `AUDIO_E2E_WHISPER=1 python -m pytest tests/test_audio_e2e.py`.

## Sound types: no trained model yet

The recorded noise set of the previous paper (keyboard, walking, fan) and scream samples are not in the repository
or on this machine. Until they are, **no model ships**: every `sound_type` event says `unknown` with
`danger: null`, and the fuzzy system ignores it (sound_type_danger = 0). Train once the recordings are available:

```bash
# <dir>/keyboard/*.wav, <dir>/walking/*.wav, <dir>/fan/*.wav, <dir>/scream/*.wav (+ impact / glass_breaking / alarm)
python -m tools.train_sound_types --data <dir>      # → models/sound_types.joblib (git-ignored)
                                                     #   reports/sound_types/{metrics.json,README.md}: per-type
                                                     #   accuracy, precision, confusion, share below min_confidence
```

The split is by file, so 2-second clips of one recording never land on both sides. The model is a scaler plus a
single-threaded random forest (~3 ms per clip). Gradient boosting took 50 ms and spun every core, which is too much
next to Whisper on the Pi. The classifier's pipeline is tested end to end on synthetic sounds (hum, clicks, thumps,
a pitched scream) in `tests/test_audio_a4.py`; those numbers are no measure of real accuracy.

## Danger words

Matching order:
1. Exact form, or a listed form.
2. Stem plus a Ukrainian ending («пожеж·ею»).
3. Levenshtein distance ≤ 1 (5–7 letters) or ≤ 2 (8+) for Whisper's near misses («допаможіть»).

Words of up to 4 letters match exactly only, and a fuzzy hit that is a common word (`common_words`: «газета», «раз»,
"fine" …) is rejected. This is not a real lemmatiser: Ukrainian morphology would need a dictionary (pymorphy),
which we don't ship, so irregular forms are listed per entry.

## Noise stage and denoising

`NoiseProfile` averages the power spectrum of the non-speech frames and keeps their last 3 s for classification.
`wiener_denoise` (soft Wiener mask, √Hann overlap-add) can clean speech before Whisper with `audio.mic.denoise: true`.
It is off by default: Whisper is trained on noisy speech and a mask can remove consonants. Measure the word error
rate before switching it on.

## Latency

`python -m tools.audio_bench` → `reports/audio_bench/`. Measured on the dev Mac only: a microphone frame costs
0.03 ms of the 30 ms budget, a sound type 6–9 ms per segment (own thread), danger words 2 ms, Whisper tiny 0.21×
real time. **The Raspberry Pi has not been measured**: run the same command there.
