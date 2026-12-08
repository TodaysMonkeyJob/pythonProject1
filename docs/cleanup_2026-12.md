# Repository cleanup, December 2026 (C2 / TOD-64)

Everything listed here is recoverable from the git tag **`pre-cleanup-2026-12`** (the state before the cleanup):
`git checkout pre-cleanup-2026-12 -- <path>`.

How the candidates were found: an import graph from the entry points (`main.py`, the dashboard, the module targets
of the orchestrator and of the agent manifests, every `tools/*`, `experiments/*` and `tests/*`), plus a search of
the whole repository (code, configs, docs, deploy files) for every file name and config key before it was removed.
Only files tracked by git were touched: nothing in `data/` that holds user data, `logs/`, `models/`, `.env`, the
calibration store, the danger-word lexicon, the article datasets or `reports/v2/`.

## The original speech-to-text recorder (first project scaffold)

The system started as a standalone recorder. The microphone now runs through `modules/audio/mic_controller.py`
(both modes); the recorder could only be switched on by a manual override of the orchestrator target.

| Removed | Reason |
| -- | -- |
| `speech_to_text_whisper/__init__.py`, `__main__.py`, `audio_recorder.py`, `transcription_worker.py`, `vad_webrtc.py`, `vad_silero.py`, `recognize_speaker.py`, `speech_config.py`, `records.py` | the old `AudioToTextRecorder` (PyAudio, halo, its own Whisper process and speaker recogniser) — replaced by the microphone controller, Whisper client and SpeechBrain speaker analyser |
| `speech_to_text_whisper/audio_recorder_testing.py` | experimental recorder with wake words (porcupine), never imported |
| `speech_to_text_whisper/parameters_explanation.txt` | parameter notes of the old recorder |
| `modules/audio/adapter.py`, `modules.audio:run` | wrapper that ran the old recorder as an orchestrator module; no mode uses it |
| `tests/test_audio_module.py` | tests of that wrapper |
| `config.yaml` `audio.recorder` | settings of the old recorder |

Kept from that folder: `speech_to_text_whisper/warmup_audio.wav` (speech sample of `tools/audio_bench.py`) and the
git-ignored reference voices `speech_to_text_whisper/voices/` (`tools/enroll.py --voice`).

## First scaffold scripts

| Removed | Reason |
| -- | -- |
| `analyzing_whisper_models.py` | plots of a Whisper model comparison from numbers typed into the script; nothing calls it |
| `results.py` | one-off pandas / seaborn analysis of `multi_model_sentence_data.xlsx` writing `test.xlsx` |

Kept: `multi_model_sentence_data.xlsx` — read by `tools/trust_priors.py --asr-xlsx` (measured ASR priors).

## Old versions of modules

| Removed | Reason |
| -- | -- |
| `modules/gas/legacy/gas_model.py` | the original gas research script, "reference only"; replaced by `modules/gas/` (data, train, inference, worker) |
| `modules/envelope/suggestions.py` | compatibility shim after `RuleSuggestionStore` moved to `modules/rules/suggestions.py` (F27); the last import (a test) now uses the new module |
| `modules/vision/legacy_faces.py`, `tools/migrate_faces_npz.py`, `config.yaml` `identity.legacy_db_path`, the import branch of `modules/vision/identity.py` `open_registry`, its test | one-time import of the pre-registry `faces.npz` into the identity registry (F9); done long ago, the registry is the only face store |
| `tools/fuzzy_docs/` (`__main__`, `content`, `explain`, `figures`, `labels`) | the first fuzzy-logic document (October 2026), replaced by the human documentation `tools/logic_docs` → `docs/logic/` (D1 / TOD-55); its renderer and Word styles moved to `tools/logic_docs/render.py` / `styles.xml`, which the new documentation uses |

## Stale generated outputs (`reports/`)

Older runs of reports that have a newer run in the repository; nothing (code, configs, docs) refers to them.

| Removed | Kept (current) |
| -- | -- |
| `reports/article1_2026-11-07/` | `reports/article1_2026-11-08/` (cited by `docs/logic`) |
| `reports/article2_2026-11-07/` | `reports/article2_2026-11-08/` (cited by `docs/logic`) |
| `reports/calibration_2026-10-22/` | `reports/calibration_2026-10-23/` |
| `reports/experiment_2026-10-19/`, `experiment_2026-10-19b/`, `experiment_2026-10-19c/`, `experiment_2026-10-23/` | `reports/experiment_2026-11-08/` |
| `reports/experiment_v2_2026-10-24/` | `reports/experiment_v2_2026-11-08/` |
| `reports/fuzzy_docs_2026-10-24/` | `docs/logic/` (the current documentation, with its export) |
| `reports/identity_eval_lfw10.json` | `reports/identity_eval_lfw.json` (used by the HFS camera subsystem and device trust) |
| `reports/actions_eval_human_behaviour_baseline_320.json` | `reports/actions_eval_human_behaviour_320.json`, `_640.json` (trust priors) |

## Dependencies (`requirements.txt`)

| Removed | Reason |
| -- | -- |
| `PyAudio` | audio capture of the old recorder; microphones use `sounddevice` |
| `pvporcupine`, `openwakeword` | wake words of the experimental recorder |
| `halo` | terminal spinner of the old recorder |
| `websocket-client` | not imported (the uplink uses `websockets`) |
| `transformers` | not imported; SpeechBrain ECAPA and faster-whisper do not need it |
| `seaborn` | only `results.py` used it |

Kept although not imported directly: `xlrd` (pandas reads the graphene dataset `data/gas/data.xls`), `openpyxl`
(pandas writes `data_clean.xlsx`), `torchvision`, `lap`, `ncnn` (pinned for ultralytics, see CLAUDE.md).

## Checked after the cleanup

* the full test suite;
* the system starts in autonomous and in multiagent mode (HFS + dashboard, isolated scratch config), the dashboard
  answers;
* one Article 1 scenario runs end to end through the V2 hierarchy;
* `python -m tools.logic_docs --check` and `python -m tools.params_doc --check`.
