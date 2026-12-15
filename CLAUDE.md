# CLAUDE.md

## Purpose
IoT security system for Article 1 (autonomous hierarchical fuzzy system) and Article 2 (multi-agent): cameras,
microphones and gas sensors per location → fuzzy risk, dashboard, optional GPT analysis. It grew out of a local
speech-to-text recorder; that recorder and the first scaffold scripts were removed in TOD-64
(`docs/cleanup_2026-12.md`, tag `pre-cleanup-2026-12`).

## Architecture
- `main.py` — orchestrator entry point (F4 / TOD-15): `python main.py [--only gas,vision]` runs every enabled module
  in its own process (`core/orchestrator.py`).
- `core/orchestrator.py` — `Orchestrator`: `DEFAULT_MODULES` (name → `pkg.mod:run`, config section, forwarded event
  types), spawn processes, router (every event → `logs/<date>/events.jsonl` + fan-out to subscribers' control
  queues), watchdog (dead process or 3 missed heartbeats → restart with backoff, `system` `alert`), graceful
  SIGINT/SIGTERM, creates/unlinks the vision shared buffer. Modules whose model files are missing are skipped with
  a hint; F5–F7 are picked up automatically once `modules.aggregator` / `modules.llm` / `modules.dashboard` have `run`.
  With `network.discovery` (default) vision / audio are not static modules but per-device pipelines
  (`add_module` / `remove_module` at runtime); `device_*` events go to every module. `--only` limits discovery too.
  Module names must equal the `BaseModule.name` (heartbeats are matched by it). `deploy/iot-guard.service` — systemd.
- `core/` — IoT security framework (Linear project fixit-mobile, Step 0 / TOD-11):
  - `events.py` — pydantic `Event` (unified schema v2: schema_version, event_id, timestamp UTC ms `Z`, source, type,
    severity, payload, confidence + required `device_id`, `node_id`, `location_id`), `make_event()` (device / node /
    location from `set_context()` unless given), `to_json()`/`from_json()` (v1 log lines still readable).
    New event types go into `EVENT_TYPES`.
  - `bus.py` — `multiprocessing.Queue` carrying events as JSON strings (`publish`/`receive`, `CONTROL_STOP`).
  - `logger.py` — `JsonlLogger`: `logs/YYYY-MM-DD/<module>.jsonl`, UTC daily rotation, total size cap
    (oldest days deleted first, current day never).
  - `config.py` — `load_config()`: `config.yaml` + secrets from env/`.env` via `ENV_MAP`; fails fast on
    missing sections or `required_env`.
  - `module.py` — `BaseModule`: `setup/step/teardown` loop, heartbeat every 5 s, stops on `"stop"`. Per-device
    instances get `config["_device"]` / `config["_module"]` (`vision@camera-…`); `emit()` stamps device + location;
    a forwarded `device_updated` for its device changes `self.location_id`.
  - `devices.py` — F11 (TOD-22) `DeviceRegistry`: SQLite `data/devices.db` (devices: stable `device_id` = kind +
    hash(node, hw key), kind camera/mic/gas, transport, location (new → `unassigned`), enabled, status; locations).
    Publishes `device_online` / `device_offline` / `device_updated`.
  - `discovery.py` — local cameras (macOS `system_profiler` = AVFoundation / OpenCV order, Continuity iPhone →
    `continuity`; Linux `/sys/class/video4linux` + picamera2) and mics (sounddevice, virtual ones ignored); `diff()`.
  - `device_manager.py` — in the orchestrator: scans every `network.discovery_interval_sec`, starts / stops /
    restarts one `vision@<id>` (own shared buffer `iotv_<hash>`) or `audio@<id>` process per enabled device; also for
    remote `browser` / `rtsp` devices (on their device_online / offline). Child processes get small OMP / BLAS
    thread pools via env (`orchestrator.child_threads`, `<section>.threads`) — without them 4 cameras were 14× slower.
  - `tls.py` (self-signed HTTPS cert via the system openssl), `onvif.py` (WS-Discovery probe, stdlib).
  - `locations.py` — F12 (TOD-23) `LocationRegistry`: the `locations` table of `devices.db` (order, icon, rules:
    `unknown_person_after`, `attention_window_min`, `cooldown_min`; TOD-53 removed `gas_thresholds`); delete moves devices to
    `unassigned`; seed `config/locations.yaml` (example: `config/locations.example.yaml`).
  - Remote nodes (see `deploy/NETWORK.md`, no MQTT / extra programs): `dashboard/node.py` on the HTTPS port 8443 —
    pairing codes → tokens (hashes in `devices.db`), phone page `static/node.html` (JPEG `0x01` + PCM `0x02` over WSS →
    `IngestSource` shared buffer / `SocketSource` unix socket), Pi agents (`node_agent/agent.py` + `modules/uplink.py`:
    events + previews over WSS, hub found by UDP announce, cert pinned), RTSP / ONVIF endpoints.
- `modules/<name>/__init__.py` exposes `run(event_queue, control_queue, config)`.
  - `modules/gas` — gas classifier (TOD-19). `data.py` loads `data/gas/data.xls` (4 sheets = gases, row = R at
    16 gate voltages Ug 0.0..1.5 V, col 0 = C %; C = 0 rows → class `clean_air`) and writes `data_clean.xlsx` /
    `replay_demo.csv`. `train.py` splits ORIGINAL rows first, augments the train part only, grid-searches
    scaled models → `models/*.joblib` (git-ignored) + `reports/gas_metrics.json`. `inference.py` →
    `GasPredictor` (no matplotlib). `worker.py` → `run()`, replay or sensor mode
    (`gas.reader: "pkg.module:function"` returning 16 values), publishes `gas_reading` + `alert`.
  - `modules/vision` — camera module (TOD-12), see `modules/vision/README.md`. `detector.py` →
    `VisionDetector`: MOG2 motion every frame, YOLO + ByteTrack (`yolo.py`) only on motion or every
    `yolo_interval_sec`; publishes `motion`, `object_detected` (appeared/disappeared), `scene_active` on
    changes only; writes annotated JPEG + raw frame + person boxes to `SharedFrameBuffer` (shared memory).
    `export.py` → NCNN model, `bench.py` → FPS/RAM report.
    `actions.py` (F2, TOD-13) → `ActionRecognizer`: pose (`pose.py`, yolo11n-pose) on shared frames with persons,
    rule-based standing/sitting/walking/lying + `possible_smoking` (never confirmed by gas: the sensor measures
    solvent / ammonia gases, not smoke — `gas_confirmed`, the trust confirmation and rule R9 were removed on
    2026-10-24, rule base `dedd67a8cd46`; `actions.smoking_requires_cigarette` (default true): only a cigarette the
    detector saw produces it; the aggregator never carries it into the next window, `aggregator.EPISODIC_ACTIONS`);
    `action` events only on change. `eval_actions.py` → labelled-video accuracy.
    `identity.py` (F3, TOD-14) → `IdentityRecognizer`: YuNet + SFace on person boxes matched in the F9 registry,
    `person_identified` (`person_id` + `identity` = display name, `unknown_N` / `not_visible`) on change. F2 and F3
    share `consumer.SharedFrameConsumer`, which with discovery serves EVERY camera buffer in one process
    (`scheduler.FairScheduler`: active cameras at the module fps, idle ones at `idle_fps`, round-robin; per-camera
    engines because track ids are per camera). `tools/eval_faces.py` → accuracy / false accepts on a face folder.
    Identified tracks are re-verified every `verify_sec` (a new person can inherit a track id); `identity_*` events
    (or `sync_sec` polling) relabel live tracks. F2/F3 events go to `logs/<date>/actions.jsonl` / `identity.jsonl`.
  - Learned action layer (`modules/vision/action_features.py` window features, `action_classifier.py`): an sklearn
    classifier on COCO-17 pose windows (2.5 s at 5 fps) trained by `tools/train_actions.py` on public skeletons
    (HMDB51 + NTU RGB+D 60 from OpenMMLab, git-ignored `data/action_datasets/`, research licences) → 18 actions
    (falling, staggering, fighting, distress, running, climbing, throwing, picking_up, sitting_down, standing_up,
    drinking, eating, phone_call, waving, hugging, smoking, walking, other); `action` events with `source:
    classifier`, once per second per track, 2 agreeing windows, fighting / hugging need a second participant, lying
    keeps priority. Smoking evidence: hand-to-mouth rule, classifier, and a yolo11n cigarette detector
    (`tools/train_cigarette.py` on CigDet, CC BY 4.0, trained on CPU — MPS did not converge) run on a head / hands
    crop once per second per person, counting only sightings at the mouth / in a hand (`cigarette_min_hits` in
    10 s, one at the mouth); a confident drinking / eating / phone call vetoes the rule. Models in git-ignored
    `models/` (absent → rules only); metrics in `reports/action_classifier/`, `reports/cigarette_detector/`;
    `eval_actions --classifier --cigarette` compares with the rules.
  - F14 (TOD-25) duplicates: `face_quality.assess` (good / usable / reject before embedding), `track_identity`
    (`TrackIdentityResolver`: strong match or voting per track, inherited; unknown only after 3 good faces over 1 s,
    else `unidentified`), `core/gallery.py` (≤ 30 prototypes, top-3 matching, admission: good + non-redundant +
    bucket quotas), `dedup.DedupJob` (every 10 min in the identity process / dashboard "Перевірити зараз": auto-merge
    ≥ 0.62, review queue 0.42–0.62, cannot-link blocks, average linkage, junk cleanup) and
    `identity_metrics` → `reports/identity_metrics.json`. Registry: `cannot_link` + `merge_candidates` tables, merges
    archive instead of delete (`archived_by`) → `unmerge()` within `undo_days`.
  - `core/identity.py` — F9 (TOD-20) `IdentityRegistry`: SQLite `data/identity.db` (WAL; persons, face / voice
    embeddings as float32 BLOBs, top-K per person, identity_events audit, global `unknown_N` counter). Every process
    opens its own connection and cache; `poll()` reloads on `PRAGMA data_version`. Mutations (create / rename / merge /
    link / delete) publish `identity_*` events (source system). `person_id` is the key in events; names are resolved
    at render time. `core/cooccurrence.py`: `PresenceTracker` + `VoiceFaceLinker` (new voice heard 3× while one
    identified person is alone in view → merged into that face; 2+ people → no link; known never reassigned).
    Rename / merge / delete: dashboard People page, `tools/identity.py`; enrollment `tools/enroll.py` (faces, voice).
  - `modules/aggregator/` — F5 (TOD-16): `Aggregator` keeps the window's scene state (people + identity + actions,
    objects, transcripts, sounds, gas, alerts, mic state) and builds a JSON snapshot every `snapshot_interval_sec`
    (if the scene is active / something changed) or at once on a critical event (`severity: critical`,
    `immediate_actions`, unknown person in `unknown_alert_hours`). Validated by `schemas/snapshot.schema.json`,
    shrunk to `max_snapshot_bytes` (2 KB), written to `exports/snapshots/` and queued in the SQLite
    `exports/outbox.db` (`outbox.Outbox`: pending / sent / failed — F6 reads it). Every event also goes to
    `exports/events_YYYY-MM-DD.csv` (gas concentration in ppm = % × 10 000).
    GPT gets only text: `digest.snapshot_digest()` (one line per section, local time, ~100 tokens vs ~260 for the
    JSON) stored in `outbox.digest`. No images or audio are ever sent. A critical snapshot opens a local incident
    (`incidents.IncidentRecorder`): `exports/incidents/<id>.zip` with summary.txt (digests + timeline),
    incident.json, events.jsonl (2 min before … 15 s after) and annotated camera frames sampled from the vision
    shared buffer; repeated critical events extend the open incident; size-capped. Only `incident_id` reaches GPT.
  - `modules/llm/` — F6 (TOD-17): `worker.LLMWorker` reads the SQLite outbox and sends only `digest` (text, ~100
    tokens) with `prompts/security_analyst.md` (~290 tokens) to `gpt_client.GPTClient` (`llm.gpt_deployment`,
    JSON mode with fallback, one clarification retry, token + cost accounting) → `llm_decision` event
    (risk_level, summary in Ukrainian, recommended_action, reasons, follow_up). Critical snapshots immediately,
    regular ones once per `min_llm_interval_sec` (older ones skipped). Offline / 429 / 5xx → backoff, rows stay
    pending; no keys → idles. `azure_client.create_client` is shared with Whisper (AzureOpenAI when
    AZURE_OPENAI_API_VERSION is set, else the v1 `OpenAI(base_url=…)`). `tools/test_llm.py` (`--dry-run`) — 10 cases.
- `core/fuzzy/` — F15 (TOD-26) Mamdani fuzzy inference core (numpy only, no network, ≈ 0.25 ms per `infer()` on the
  dev Mac; target ≤ 5 ms on the Pi), shared by the fuzzy trust layer (TOD-27) and the risk corridor (TOD-28):
  `membership.py` (tri / trap / gauss, list = max for wrap-around terms), `variables.py` (`LinguisticVariable`,
  per-gas `variants`, `default` for missing inputs), `rules.py` (`IF … AND / OR / NOT (…) THEN risk IS x [WITH w]`),
  `engine.py` (`FuzzyEngine.from_config(path, location_id)` → `infer()` = crisp + output-term activations + readable
  `fired_rules`; `fuzzify()`), `validate.py` (unknown variables / terms, universe gaps, duplicate / conflicting rules
  → `FuzzyConfigError`). Config `config/fuzzy.yaml` (variables, rules R1–R22, `maps.action_risk`, `locations:`
  overrides: terms / shift / rules / remove_rules / weights; also `fuzzy:` blocks in `config/locations.yaml`).
  `python -m core.fuzzy --check` / `python -m core.fuzzy gas_concentration=4.2 gas=acetone --location warehouse`.
- `modules/trust/` — F16 (TOD-27) fuzzy trust in evidence, run by the orchestrator router on every evidence event
  before it is logged / forwarded (`trust.enabled`): `channels.py` (`channel_of`: physical / identity / speech /
  scene_text; `EvidenceState`: presence per location, cameras + health, gas readings, recent alarms — learned from
  the stream), `claims.py` (UA + EN pattern detector: instruction_to_system > deescalation > escalation > none),
  `scorer.py` (`TrustScorer`: τ = min(μ_source, μ_asr, μ_consistency) with the `trust.source` / `asr` / `identity`
  rule bases in `config/fuzzy.yaml`; adds trust, trust_terms, provenance, claim_type, claim_spans,
  playback_suspected, trust_reasons, trust_components). Speech events now carry `asr_confidence` (Whisper
  avg_logprob / no_speech_prob) and `speaker_overlap`. New event type `scene_text`. See `modules/trust/README.md`.
- `modules/envelope/` — F17 (TOD-28) fuzzy risk corridor in the LLM worker: the orchestrator forwards trust-scored
  evidence (`ENVELOPE_EVENTS`) to the llm module; `state.TrustedState` (τ ≥ θ only, low-trust lowering claims kept as
  "ignored", operator acks), `corridor.py` (risk FIS → r_floor = crisp, r_ceil = α-cut top; `FuzzyEngine.infer` now
  returns `cut`), `confirmation.py` (`envelope.confirmation` rules; ack → c = 1), `projection.py`
  (r_final = max(r_LLM, (1 − c)·r_floor), level maps). `llm_decision` gets risk_llm / risk_floor / risk_ceil /
  confirmation / risk_final / risk_level_final / envelope_applied / envelope_reason; raised → `deescalation_rejected`;
  both → `logs/<date>/envelope.jsonl`. Location state uses `risk_level_final`; the location page shows the corridor.
- F18 (TOD-29) what GPT sees and how its risk is read: `modules/aggregator/llm_view.py` builds snapshot v2's
  `llm_view` (fuzzified terms via `FuzzyEngine.fuzzify`, words for durations / loudness, `trusted_evidence` /
  `untrusted_evidence` split at θ, no raw sensor numbers; the v1 sections stay as the local debug record; also the
  v1 → v2 adapter); the outbox `digest` column holds its compact JSON (`aggregator.llm_format: digest` = old text);
  the LLM worker adds `risk_floor {term, mu}` from the corridor. Prompt: spotlighting + `risk_distribution`
  (`LLMDecision`, renormalised, optional). `modules/llm/calibration.py` (`RiskCalibrator`: r_LLM = centroid of
  Σ p·μ; Brier / ECE / reliability), `tools/calibrate_llm_risk.py` → `config/calibration.yaml` (used by the envelope
  only once it exists), `tools/snapshot_tokens.py` (v1 JSON / v1 digest / v2 tokens), `tools/test_llm.py --repeat`.
- F19 (TOD-30) `modules/llm/gating.py` `LLMGate` in the LLM worker (`llm.gating`): novelty vs the location's last
  30 min (`snapshot_features`), corridor uncertainty, untrusted claims, minutes since the last GPT call, severity →
  `gating` rules in `config/fuzzy.yaml` → call / fuzzy-only. Hard: critical_event and (F28) a critical floor no
  GPT answer within the interval saw → GPT at once; everything else (also untrusted claims) `min_llm_interval_sec`. Fuzzy-only
  → `llm_decision` `source: fuzzy_only`, risk = r_floor, `fuzzy_summary` (Ukrainian template), outbox row
  `mark_handled`; works without Azure keys. `gating.jsonl` (inputs, tokens saved). Dashboard badge LLM / без GPT.
  `tools/gating_replay.py` (synthetic routine hour or a real events.jsonl, read only): calls vs every snapshot.
- `experiments/` — F20 (TOD-31) evaluation harness: `python -m experiments.run --all --seed 42 [--scripted --llm sim]`
  replays every scenario of `data/eval/recorded` (or the generated `data/eval/scripted`) through 4 configurations +
  4 ablations (`configs.py`, `pipeline.py`), GPT cached by payload hash (`experiments/cache/llm_<backend>.sqlite`),
  metrics + bootstrap CIs + McNemar (`metrics.py`) → `reports/experiment_<date>/` (`report.py`, `RESULTS.md`).
  `record.py` cuts / labels the recorded set (raw media in git-ignored `data/eval/raw/`). See `experiments/README.md`.
- F22 (TOD-33) measured trust inputs (`core/calibration.py`): `config/fuzzy.yaml` has no hand-picked trust degree /
  threshold — strings `"@trust_priors:…"` / `"@thresholds:…"` are resolved by `core.fuzzy.load_yaml` (always load
  fuzzy.yaml through it) from `config/trust_priors.yaml` (`tools/trust_priors.py`: one entry per TOD-34 device ×
  channel, r0 / s0 on held-out data → τ0, u0, Wilson LB; no data → `prior_status: unmeasured`, r0 = s0 = 0, never a
  typed value; counts from `tools/measure_channels.py` → `reports/channel_eval/`; `policy.*` = rules + interim
  values, `measured: false`), `config/thresholds.yaml` (`tools/fit_thresholds.py`: min C_miss·P_miss +
  C_fa·P_fa on the calibration split, `calibration.cost_ratio` in config.yaml; TOD-53: no GPT by default — θ, κ, λ
  fitted, levels / h_min / gating kept from the current file; `--recorded-gpt` = recorded answers only (`RecordedGPT`,
  never simulated); log `reports/thresholds_log.jsonl`) and
  `trust.calibration` maps `config/calibration/{asr,speaker,face,gas}.yaml` (`tools/calibrate_channels.py`: isotonic /
  logistic / Bayes bins; the scorer falls back to the `trust.asr` / `trust.identity` rule bases without them).
  Data: `tools/synth_speech.py` (macOS `say` voices + noise → git-ignored `data/calibration/speech/`), committed
  `data/calibration/asr_phrases.csv` / `speaker_pairs.csv`. `tools/calibration_report.py` → `reports/calibration_<date>/`.
  Changing trust values changes the GPT payloads: re-run `experiments.run --llm azure` (new calls) before refitting levels.
- F23 (TOD-34) trust registry (`modules/trust/registry.py`, `config/trust_registry.yaml`): trust per device × channel
  (camera objects / motion / pose_action / smoking / face_identity / scene_text; mic vad / asr / speaker_identity /
  face_voice_link; gas gas_class / gas_concentration / gas_trend; identity person_registry), τ = (r+1)/(r+s+2)·h with
  measured priors (unmeasured → r0 = s0 = 0), γ per channel kind, health h from `device_health` events of the workers'
  self-diagnostics (`modules/trust/health.py`, `trust.health`), confirmations / refutations from the stream
  (`evidence.py`) and operator `trust_feedback`; SQLite `trust.registry_db` (`data/trust_registry.db`, never commit;
  replays / tests use `:memory:`, the conftest guard covers it) with `history`; Ukrainian explanations. `trust.base`
  is gone: μ_source = registry τ. Dashboard page `#/trust` «Довіра» (`views/trust.js`, `/api/trust`,
  `/api/trust/history`, POST `/api/trust/feedback`), trust dot on camera tiles, feedback buttons in event dialogs.
  `experiments.run` stores the registry setup in `manifest.json`. Pose / smoking priors come from the 640 px action
  evaluation (`tools/measure_channels.py --actions-report`; deployed `actions.imgsz` is recorded next to it).
- F24 (TOD-35) interval type-2 engine: `core/fuzzy/it2.py` (UMF / LMF = type-1 edges moved ±δ, shoulders on the
  universe edges fixed; Karnik–Mendel centre-of-sets `cos_interval`, `brute_force_cos` for tests) and
  `core/fuzzy/engine2.py` `FuzzyEngine2.infer(inputs, uncertainty={var: u})` → interval [y_l, y_r], type1 COS,
  firing [lo, hi], fou, `widened_by` (inputs ranked by width contribution); δ_var = k_var · u, `it2.k` =
  `@thresholds:values.k_var` (κ · span_var, κ fitted by `tools/fit_thresholds.py` on the interval score with the cost
  ratio as non-coverage penalty). The corridor (`modules/envelope/corridor.py`, `envelope.floor`: it2_mom default |
  it2 | mom ablation) and the confirmation (c = lower end) use it; NO θ cut for physical evidence any more — events
  carry `trust_u` (registry u discounted by health) and `TrustedState.features` returns `facts["uncertainty"]`;
  only speech / scene-text claims use `trust.claim_threshold` (`@thresholds:values.claim_theta`). `llm_decision` has
  `risk_width`, `risk_type1`, `envelope_reason.widened_by`; the location page prints what widened the corridor.
- F25 (TOD-36) two-sided fuzzy corridor (`modules/envelope/fuzzy_corridor.py`): K = plateau on [L, U] with slopes
  of the risk terms' mean edge width, L = (1 − c)·(y_l + λ(y_r − y_l)), U = y_r; μ_GPT = max_t p_t·μ_t (calibrated
  level sets), μ_D = min, h = sup μ_D, r_D = centroid (kept in [L, U]); policy agree (h ≥ h_min → r_D) /
  deescalation_rejected (L) / escalation_review (U, event + dashboard Accept / Reject → POST /api/escalation/{id} →
  `escalation_resolved` → trust registry `llm/risk_assessment`, `RuleSuggestionStore` (F27, now
  `modules/rules/suggestions.py`; `rules.suggestions_db` = data/rule_suggestions.db, guarded) and the location takes GPT's
  level) / clamp / fuzzy_only (no GPT → L, `RiskEnvelope.fallback`). λ, h_min fitted by `tools/fit_thresholds.py`
  (λ: cost of L vs expert level on adversarial / normal scenarios; h_min: end-to-end level cost, Youden J tie-break).
  `llm_decision` carries y_l, y_r, width, L, U, r_llm, r_D, h, policy_branch, c; `envelope_applied` = level raised.
- F26 (TOD-37) rule governance: every rule entry of `config/fuzzy.yaml` has `meta: {source, author, rationale,
  added}` (`core.fuzzy.governance.metadata_errors`; `python -m core.fuzzy --check` fails without it and prints the
  version); `validate.py` catches duplicates / conflicts in any clause order and reports subsumed rules. Version =
  sha256 of the normalised rule set (metadata excluded) → `llm_decision.rules_version`, experiment manifests,
  dashboard page `#/rules` «Правила» (`/api/rules`: rules + metadata + firing stats + changelog, read-only).
  Changes only via `python -m tools.rules propose <file>` (checks + `tools/rules_gate.py`: proposed pipeline on the
  120 scenarios with the cached GPT read-only, blocks ASR > `rules.gate.max_asr` (failing scenario ids) or macro-F1 /
  ECE worse than the tolerances; per-scenario diff, never-fired rules) → `approve <id> --by --role --comment` →
  `data/rules/versions/<sha>.yaml` + append-only `data/rules/changelog.jsonl`; `rollback <version>`.
  `modules/llm/rule_stats.py` (`rules.stats_db`): fired rules per version + operator outcomes of escalation reviews.
  Never edit `config/fuzzy.yaml` rules by hand (the conftest guard also watches it and `data/rules/*`).
- F27 (TOD-38) GPT rule suggestions, a separate review store (never on the bus, in logs/ or the live feed):
  `modules/rules/suggestions.py` (`RuleSuggestionStore`, SQLite `rules.suggestions_db`: outcomes = cases, jobs,
  suggestions with validator / gate report, status new / rejected / edited / sent_to_approval / approved, dedup by
  canonical rule + location → `support_count`), `suggester.py` (`SuggestionTriggers` in the router via
  `modules.trust.evidence`: accepted escalation review, ≥ `repeat_n` escalation_reviews per location in
  `repeat_window_h`, operator-confirmed physical alarm while the latest decision fired no non-low risk rule;
  `RuleSuggester`: `prompts/rule_suggester.md` + DSL grammar + risk variables → one GPT call per job, JSON mode,
  pydantic `Suggestion`, `validate_rule` — invalid DSL stored as is), run by the LLM worker when the outbox is empty
  (at most every `rules.suggestions.every_sec`) or `python -m tools.suggest_rules --since 7d` (Azure keys).
  `review.py`: reject / edit (re-validated) / `send_to_approval` = candidate copy with rule `GS<id>` inserted as text
  (comments kept) + meta → `tools.rules` `RuleStore.propose`; `config/fuzzy.yaml` only changes on `tools.rules
  approve`. CLI `python -m tools.suggestions list|show|reject|edit|send|export`; dashboard `#/suggestions`
  «Пропозиції правил» (`/api/suggestions…`, send runs the gate in a thread).
- F28 (TOD-39) fixes of C and E after the ablation. C: snapshot v2.1 (`llm.snapshot_version` v1 | v2 | v2.1, wins
  over `aggregator.llm_format`; `llm_view(version=)`): gas item `range_pct` / `trend_range_pct_per_min` (core range
  of the strongest term) + view `gas_scale_pct` (the location's gas terms) — term definitions, never readings;
  `prompts/security_analyst.md` medium / high rubric with `{risk_scale}` filled from the risk output terms
  (`gpt_client.risk_scale`); calibration (`modules/llm/calibration.py`) constrained (centres inside their risk term's
  support, ≥ 0.05 apart, supports ≥ `MIN_WIDTH`, Huber loss), `loo_cv`, `check_constraints`; experiments fit on the
  whole calibration split minus answers the corridor rejected (`deescalation_rejected`) and use the fit only when its
  LOO Brier beats the fixed mapping; `tools/calibrate_llm_risk.py --harness` (cache read-only, ≥ 10 recorded answers).
  E: `LLMGate` inputs `width` (corridor y_r − y_l) and `agreement` (h of GPT's last answer, `gate.record()` from the
  worker / replay; absent = never asked), novelty of a first snapshot = what it shows; bypass of the interval only
  for critical_event and a critical floor no answer within the interval saw (claims / disagreement are fuzzy inputs);
  `reasons` in `gating.jsonl`; `gating.threshold` fitted with `calibration.call_cost` per sent snapshot
  (`fit_cost_threshold(flag_cost=)`). Gating rules G1–G15 went through `tools.rules` propose / approve.
- F29 (TOD-40) experiment v2: `python -m experiments.run --suite v2 --seed 42 [--scripted] [--llm azure]
  [--offline]` → `reports/experiment_v2_<date>/`. `configs.V2`: baselines + `proposed_v2` (= proposed flags) and
  `_type1` (`envelope.floor: mom`, u ignored), `_static_trust` (`experiments/variants.StaticTrustRegistry`: TOD-27
  constants 0.95 / 0.1 / 0.8, no health, u = 0; `TrustScorer.from_config(registry_factory=)`), `_floor_only`
  (`envelope.policy: floor_only` = F17 max-projection, branches floor_raised / floor_kept), `_no_B/C/E`, `_local`
  (no GPT, every snapshot = corridor L). Sensor-failure block (`configs.FAILURE`, `variants.with_gas_failure`: gas
  +1.5 % drift + `baseline_drift` health 0.3) on every evaluation scenario. `Decision` carries width / u / h /
  branch / truth; `metrics.corridor_stats` (mean w, corr(w, u), h quartiles + histogram, branch shares, escalation
  reviews / h and share right = GPT level ≤ expert level) and `failure_stats`; `report.write_v2`: questions.md
  (department questions answered by numbers + McNemar verdict), corridor.md, failure.md, ablation / McNemar vs
  proposed_v2, figures width_vs_u / h_hist / branches / failure; manifest hashes thresholds / trust files.
  `--offline` (TOD-53): GPT takes no part — no call, cache or simulator; only `configs.OFFLINE` (rules_only + the
  corridor without GPT: `proposed_local`, `proposed_v2_local[_type1|_static_trust]`), GPT configs listed as `not_run`,
  McNemar vs the corridor. `run_scenario(llm=None)`: a snapshot for GPT is decided by the corridor (`fuzzy_only`). The
  rules gate (`tools.rules_gate`) always runs without GPT.
- A1 (TOD-41) autonomous mode (Article 1): `config.yaml` `mode: autonomous | hybrid` (`core/mode.py` `apply_mode`:
  autonomous → no LLM worker / envelope / GPT rule suggestions, aggregator `queue_for_llm: false`, local Whisper; the
  orchestrator never imports `LLM_PACKAGES`). `modules/hfs/` hierarchical fuzzy system: level-1 subsystems gas /
  camera / audio (`config/fuzzy/{gas,camera,audio}.yaml` → risk 1–3, own `update_sec`) + top level (`top.yaml`) →
  `hfs_risk` per location (risk1..3, overall, level, interval, partial, missing, fired_rules_by_level), on change +
  `keepalive_sec`. Every rule base = complete table of a policy in `modules/hfs/policy.py` on Ruspini tri / trap
  terms with prod / sum inference → exactly monotonic (tests compare every cell; `python -m tools.plot_surfaces` →
  `reports/surfaces/`). Missing subsystem → input 0 + `partial`. Location state follows `hfs_risk` only in
  autonomous mode (`hfs_decides`); dashboard territory view shows the risk strip (click → fired rules).
  `python -m modules.hfs --check`. Location rule `activity_hours`. `whisper_client` moved to `modules/audio/`.
  A2 (TOD-42) gas: substances as c / c_crit (`config/gases.yaml`: NIOSH IDLH, EPA AQI Hazardous for PM2.5, molar
  masses; `modules/hfs/gas_normalize.py` units vol_pct / ppm / mg_m3 / ug_m3) → `max_norm`, `dynamics` (slope / min
  over `hfs.gas.window_sec`); A8 (TOD-50) `second_norm` / `third_norm` / `group_index` (see below). `gas_reading` = the sensor's current state (`concentration` +
  `unit`, `readings: [...]`, or legacy `concentration_pct`). Sensor survey + periods: `docs/sensors.md`.
  A3 (TOD-43) camera: inputs `unknown_share` (+ `input_intervals` from the LFW accuracy), `motion_intensity`
  (`motion_level` events, unlogged, from the adaptive `MotionDetector`: fps-tied learning rate, per-cell illumination
  jump → re-learn + hold-off, per-cell noise levels for foliage, persistence, masks; `vision.motion_*`),
  `activity_time` (`core/schedule.py`; location rules `activity_hours` / `activity_days` / `object_type` →
  `hfs.camera.schedules`). Actions: `actions.mode` per_location (default; location rule `actions_enabled`, dashboard
  Locations page) | on | off — light mode loads no pose / action models; turning off exits the process with
  `core.module.PLANNED_RESTART_EXIT` (the orchestrator restarts it at once, no alert) because unloading in place keeps
  the memory. `python -m tools.camera_bench` → `reports/camera_bench/` (light vs actions RAM, false motion, min fps).
  A4 (TOD-44) audio (`docs/audio.md`): mic controller → `audio_level` (dB above the mic's background,
  `modules/audio/intensity.py`, unlogged), `sound_type` per speech segment's background / non-speech burst
  (`noise_stage.py` noise profile + optional Wiener `denoise`; `sound_type.py` features + `models/sound_types.joblib`
  — none trained yet: `unknown`, `danger: null`; `python -m tools.train_sound_types --data <dir>/<type>/*.wav`),
  `speech.danger_words` (`keywords.py` over the L1 lexicon, `config/audio_types.yaml`). HFS audio inputs
  intensity / sound_type_danger / keyword_danger / speaker_unknown, 108-rule table. `python -m tools.audio_bench`.
  A5 (TOD-45) corridor (`docs/uncertainty.md`): `config/uncertainty.yaml` (`python -m tools.fit_uncertainty`: δ per
  input with source / date / status; unmeasured = 0) → `modules/hfs/uncertainty.py` → subsystem `features()` return
  `_deltas` → `FuzzyEngine2(area_weighted=True).infer(deltas=…)` (δ = 0 ≡ type-1; `sigma_k` = Gaussian uncertain σ)
  → `interval` = [y_l, y_r], `corridor_width`, `widened_by`; the top level takes subsystem corridors as IT2 inputs.
  `device_health` excluding checks / offline → device excluded (`hfs_risk.excluded`, `hfs.health.exclude`). Autonomous
  mode creates no TrustScorer (no Beta registry import).
  A6 (TOD-46) Article 1 evaluation: every fuzzy variable of `config/fuzzy/*.yaml` has `source: {universe, terms}`
  ({kind: normative|datasheet|measured|fitted|requirement|design|expert, text}); other thresholds in
  `config/parameter_sources.yaml` (every key of config.yaml `hfs` must be listed) → `python -m tools.params_doc`
  (→ `docs/parameters.md`, answers slides 25 / 26 / 8; `--check` fails on a missing source).
  `python -m experiments.hfs.run --seed 42` → `reports/article1_<date>/`: `experiments/hfs/scenarios.yaml` (50
  scenarios, draft expert labels) through `HierarchicalFuzzySystem` × configs tri_type1 / tri_it2 / gauss_in_type1 /
  gauss_in_it2 / gauss_all_type1 / tri_it2_no_escalation (`variants.py`), macro-F1 / Brier / ECE / corridor coverage, δ
  sweep (`hfs.uncertainty_scale`), monotonicity + surfaces triangular vs Gaussian, latency (not the Pi).
- `agents/` — B2 (TOD-49) agent plug-in framework (Article 2), see `docs/agents.md`. An agent = folder
  `agents/<name>/` with `agent.yaml` (`framework/manifest.py`: role, version, entry, subscribes, publishes, backend,
  resources, `data_scope` {events, claims}, timeout_s, enabled_default, required, eval_file, config) + code (subclass
  of `framework/base.Agent`: load / unload / on_message / tick / health); also entry points `iot_guard.agents`. Code is
  imported only when enabled; disable → stop() + object dropped. `framework/registry.py` (switches: manifest <
  `agents.enabled_agents` < dashboard, persisted in `agents.state_path` = data/agents_state.json, guarded; required
  agents stay on, cloud_model never in autonomous, one fuzzy / validation agent), `bus_adapter.py` (`Claim` →
  `agent_claim` event, logged only to `logs/<date>/agents.jsonl` — router `AGENT_LOG_EVENTS`, explicit subscribers only; scope filter: subscriptions ∩ data_scope always; per-location situation board),
  `orchestrator.py` `AgentHost` (thread per agent or inline; a fuzzy `risk` claim opens a decision round, deadlines per
  agent → late / missing / superseded, validation agent decides, no validator → corridor = `fuzzy_only`;
  `agent_decision` + `agent_operator_request`; claims outside `publishes` dropped). Shipped: `fuzzy` (hfs_risk →
  corridor claim, required), `validation` (risk_opinion weighted by measured accuracy, unmeasured = 0; below the
  corridor only video / gas may lower, above → operator; no modules.envelope import), `echo` (template). Module
  `agents:run` (subscribe "*"; `agent_status` unlogged), dashboard `#/agents` «Агенти» (`/api/agents`, POST switch →
  `agent_control`); `agents.decides: true` → location state follows `agent_decision`. All agents but fuzzy off =
  Article 1 decisions (test on the 50 scenarios).
  TOD-47 Article 2 agents (`docs/article2_architecture.md`): `video` (action / person_identified / object_detected →
  `action` claims with confidence, `persons`, `risk_opinion` at_least from `maps.action_risk` of config/fuzzy.yaml;
  actions never reach the HFS), `audio` (speech / sound_type → `speech` claims with intent from
  `modules/trust/claims.py` loaded by file — never the `modules.trust` package — danger words, `sound`; danger /
  escalation → at_least, "все гаразд" / instructions → estimate the validator rejects; `interpreter: llm` =
  `agents/audio/interpret.py` + `prompts/speech_interpreter.md`, hybrid only). Validation 1.1: `value.kind`
  at_least (only raises: `raised` / review) | estimate; `require_physical: false` = ablation only. Weights:
  `python -m tools.agent_eval [--check]` → `agents/<name>/eval.yaml` (Wilson LB). Comparison:
  `python -m experiments.agents.run --seed 42` → `reports/article2_<date>/` (60 scenarios = Article 1 +
  `experiments/agents/scenarios.yaml`; article1 / multi_agent / no_video / no_audio / no_physical_guard; macro-F1,
  attack success, operator load, latency; `trace_m01.jsonl` end to end).
- A7 (TOD-48) gas sensor drivers (`docs/sensors.md` "Drivers and discovery"): `drivers/gas/` — `base.py` (`Driver`
  probe / read, `Descriptor`, `Quantity` with unit / kind / range / resolution / accuracy), `buses.py` (`I2CBus` /
  `SerialPort` interfaces; smbus2 / pyserial imported lazily), drivers `graphene_fet` (serial JSON handshake, curve →
  GasPredictor, vol %), `electrochemical` (DFRobot Gravity frames, ppm), `particle` (PMS5003 / SDS011 frames, SPS30
  I2C with CRC-8, µg/m³), `mos_analog` (MQ via ADS1115 — cannot identify, declared / chosen), `index_only` (ENS160);
  `discovery.py` (`Discovery`: I2C ACK scan + identification per address, serial listen-then-ask, unknown devices,
  `config/sensors.yaml` devices + `choices` via `save_choice`; `python -m drivers.gas.discovery`). `gas.mode: drivers`
  → `modules/gas/drivers_mode.DriverPoller` (state `gas.sensors_state`, one `gas_reading` per sensor with
  `readings: [{gas, concentration, unit, range, resolution, accuracy, saturated}]`, `air_quality_index` events,
  `gas_sensor_choice` → rediscovery). `modules/hfs/gas_model_builder.py` → `config/fuzzy/gas_generated.yaml`
  (git-ignored; native-unit inputs, terms = gas.yaml max_norm fractions × C_crit, δ from the descriptor, saturation
  flag); `GasSubsystem` uses a reading's own accuracy / range (full scale below C_crit → open upper bound,
  `saturated`). Dashboard Devices → «Газові сенсори» (`/api/gas_sensors`, POST `/api/gas_sensors/choice`). Not run on
  real hardware yet.
- A8 (TOD-50) multi-gas escalation: `config/gases.yaml` `activity.calm_norm` (0.05), effect `groups` (asphyxiant /
  irritant / solvents / particles), `group` + `name_uk` per gas, CO₂ / Cl₂ / SO₂ / NO₂ / H₂S (NIOSH IDLH), `benign`
  (`{gases, when: people_present | always}`; location rule `gas_benign` replaces it). `modules/hfs/gas_escalation.py`
  (`analyse`: active = lower bound of c / c_crit above the calm band; `second_norm` / `third_norm` of the counted
  active gases; `group_index` = max Σ inside a group; all-cross-sensitive readings → not counted; `explain` →
  Ukrainian text). Gas rule base v3 = complete table of `policy.gas(max, second, group, third, dynamics)` (256 rules,
  G<m><s><g><t><d>; regenerate the YAML from the policy, never edit cells by hand): second active gas → +1, cap at
  high without evidence (gas critical, group reached, third high), sharp rise +1. `GasSubsystem` result carries
  `escalation` + `explanation` (logged on change, also in `hfs_risk.subsystems.gas`). Readings carry the driver's
  `selectivity` (selective: electrochemical / particle; cross_sensitive: MOS / graphene). Monotonicity of 5-input
  tables: `tools.plot_surfaces.monotonicity(nodes=True)` (breakpoint grid, exact for piecewise-linear terms).
- A9 (TOD-51) cross-subsystem escalation: top rule base v2 = complete table of `policy.top(max, second, third)` (32
  rules, T<m><s><t>; regenerate from the policy) over `max_risk` / `second_risk` / `third_risk`;
  `modules/hfs/top_escalation.py` `TopEscalation` (active = subsystem interval lower bound > `hfs.top.calm_risk`
  0.15; held signals within `co_window_sec` 60 s per location; benign `hfs.top.benign` {object_type | default: [{subsystems,
  max_level}]} inside activity hours (camera `activity_time` < 0) counts once; `hfs.top.correlated` [{node} | {devices}]
  → one device's channels count once; `explain` → Ukrainian). `TopLevel.combine(results, analysis=None)` (None =
  stateless); `HierarchicalFuzzySystem.combine(location, results, now)` builds the context (names, object_type,
  `FuzzySubsystem.devices_of`); result `escalation` + `explanation`; `policy_level` takes `calm` for inactive
  subsystems. A strong but uncertain signal (e.g. a danger word, δ 0.465) is not "active" and does not escalate.
- M1 (TOD-52) modes (`docs/modes.md`): `autonomous` (Article 1, HFS decides) | `multiagent` (Article 2, validation
  agent decides within the corridor; GPT pipeline runs but only logs — `llm_decision` no longer drives the location
  state); `hybrid` = alias of multiagent; a config without `mode` = multiagent, `config.yaml` ships `autonomous`.
  `core/mode.py`: `normalise`, `location_mode(config, loc)` (`mode_locations` overrides), `any_multiagent`,
  `ModeStore` (`mode_store.state_path` data/mode.json + `audit_path` data/mode_audit.jsonl, guarded), `start_mode` /
  `resolve` (main.py `--mode` → env `IOT_MODE` → saved → config; only main.py resolves, so tests never read the saved
  file). Orchestrator: `mode_control` event (dashboard) → `switch_mode` (save, audit, LLM worker start / stop,
  `mode_changed` to every module; hfs and audio subscribe explicitly). TOD-81: the mic controller picks the Whisper
  backend per segment from its location's mode (`location_mode`): a location in autonomous mode is transcribed
  locally even when another location is multiagent (`apply_mode` keeps the cloud backend then) or after a runtime
  switch (`MicController.cloud_allowed`, `mode_changed` updates `config["mode"]` / `mode_locations`). Agents host: `mode` callable (no rounds / events for
  autonomous locations), `suspend()` (contributors stopped while no location is multiagent), `fallback_reasons`
  (validator off / unhealthy, `network_ok` False via `core/network.NetworkProbe` `agents.network_probe`,
  `agents.required` missing, agents starting) → `branch: fallback`, `mode_effective` autonomous; decisions carry
  `mode_requested`, `mode_effective`, `fallback_reason`, `contributing_agents`, `rules_version`. Locations:
  `cfg["mode"]` callable → `decision()` (agents silent > `agents_fallback_sec` → HFS, «агенти не відповідають»),
  summary `mode`. Aggregator `follow_mode` (outbox only while multiagent). Dashboard: roles admin (DASHBOARD_USER) /
  viewer (`DASHBOARD_VIEWERS`), `/api/mode` GET / POST (admin, `confirm: true`), header chip + dialog
  (`views/mode.js`), fallback banner, card badge. Article 2 harness: `article1` = mode autonomous; summary
  `by_mode_effective`.
- G1 (TOD-53) the stored rule versions `data/rules/versions/*.yaml` use the same C_crit gas variables (changelog
  action `rescale`; rule hashes unchanged), so a rollback cannot bring back the % terms.
- G1 (TOD-53) one gas scale (`reports/gas_scale_audit.md`): no percentage thresholds anywhere — `config/gases.yaml`
  (C_crit = NIOSH IDLH + `lel_pct`, NIOSH) is the only scale. `modules/hfs/gas_safety.py`: a gas whose lower bound
  (reading − sensor error) is ≥ C_crit makes the final level critical in every mode — `hfs_risk` (gas + top level),
  `agent_decision` (agents host, after the validator), the location state (before every decider; acknowledge cannot
  clear it); ≥ LEL → `explosive` + «вибухонебезпечно»; overruled records → error log + `gas_safety.VIOLATIONS`
  (`tests/conftest.py` fails a test on an unexpected one; `@pytest.mark.safety_violation_expected`). ±δ is applied
  before clipping c / C_crit at 1.2. Gas worker alerts: `gas_threshold` (≥ C_crit), `gas_explosive` (≥ LEL),
  `gas_rising` (warning, > `rise_alert_norm_per_min` C_crit/min). `config/fuzzy.yaml` `gas_concentration` /
  `gas_trend` are c / C_crit and C_crit/min (`gas_normalize.fuzzy_gas`); `flat_reading` / `reading_text` /
  `pct_of_crit`: every format → vol % + «% від критичного рівня» (dashboard, logs). The graphene model's training
  range starts at or above C_crit (`modules.gas.data.MODEL_RANGE_VOL_PCT`, `modules/gas/MODEL_CARD.md`): a non-zero
  graphene reading counts as at least that floor (`detection_floor` / range start, `below_model_range`,
  `model_note`). Scripted scenarios: labels v3, shares of C_crit from a low-range ppm sensor (never graphene).
- C1 (TOD-54) persistent sensor calibration (`docs/calibration.md`): `core/sensor_calibration.py` (`device_uid`,
  `CalibrationStore` = one JSON per device in `sensor_calibration.dir` data/calibration/devices — git-ignored, guarded;
  history + restore, corrupt → moved aside; `DeviceCalibration` states ready / factory / warming_up / checking /
  needs_check / calibrating, policy `sensor_calibration.kinds`) + `modules/calibration/` (Mic / Camera / Graphene / Mos
  calibrators in the mic controller, vision detector, gas worker and `DriverPoller`; off without a
  `sensor_calibration` section). Events `calibration_status` (→ HFS: δ × `uncertainty_factor` per device) and
  `calibration_control` (dashboard → gas / vision / audio). Dashboard Devices → «Калібрування» (`views/calibration.js`,
  `/api/calibration…`, admin). `python -m tools.calibration_restart` → `reports/calibration_restart/` (ready times).
- D1 (TOD-55) human-readable logic documentation (Ukrainian, plain language, no code): `python -m tools.logic_docs
  [--check] [--export]` → `docs/logic/` (README, part1_autonomous, part2_multiagent, references + figures/, export/
  DOCX / HTML / PDF via `tools/logic_docs/render.py` + headless Chrome). Text = `tools/logic_docs/text/*.md` templates
  with placeholders `{{v:…}}` / `{{t:…}}` / `{{f:…|caption}}` / `{{F:id}}` filled from the live config
  (`tools/logic_docs/data.py` `Facts`: gases, rule bases, uncertainty, drivers + `config/sensor_catalog.yaml`, agents,
  calibration, latest article1 / article2 reports, worked examples through the real HFS); `FORMULAS` = formula index
  with sources. `--check` (and tests/test_logic_docs.py): no code / hand-typed tables in the parts, every placeholder,
  formula and citation resolves. Edit the templates, never docs/logic/*.md; rebuild after config changes.
- V2 (TOD-56, spec of 1 Dec 2026) is built step by step (TOD-57 … TOD-62) next to V1. V2-1 (TOD-57):
  `core/fuzzy/table.py` `TableFIS` = a fuzzy system declared as a rule table (rows × cols → output term) in
  `config/fuzzy/v2/<name>.yaml` (+ `common.yaml` term sets: risk L / M / H / HH on [0, 1], evenly spaced, read from the
  spec figure), OR input = crisp max of its variables (the per-term max diluted a critical gas with a clean one),
  crisp `switch` between two tables, Mamdani min / min / max + centroid; `infer` → value, dominant term, fired rules,
  partial. `modules/hfs/v2/hierarchy.py` wires nodes from `config/fuzzy/v2/hierarchy.yaml` (`node:` / `input:`,
  missing → partial, `corridor: off` until V2-6, `pass_up: centroid | rescaled` — centroid never reaches 1, so HH
  reads as H one level up). `python -m tools.print_rules [--if-then]` prints every system for the article. Golden:
  R_AS 0.1, R_IR 0.05, R_PM2.5 0.25 → R1 0.4344 (spec ≈ 0.4).
  V2-2 (TOD-58) air pollution: `config/gases.yaml` groups carry `v2: as | ir | pm25` (solvents → ir, to confirm) and
  `critical_set: niosh_idlh | spec` (`critical_sets`, every value with a source; `GasTable.load(path, critical_set)`,
  used by every gas component incl. the safety invariant). `modules/hfs/v2/air.py`: `AirInputs` (mixture index x_g =
  Σ c / c_crit per system, clipped 1.2; dynamics d_g = x_g(t) − x_g(t − Δt) of the index itself; a sensor covers the
  systems of the gases it ever reported, so its clean air = 0; uncovered → unknown → R1 partial) + `AirPollution`
  (hierarchy + TOD-53 safety after R1 → HH, `safety_applied`, not a violation; TOD-50 escalation not used).
  `air_lower.yaml` = one 12-rule table instantiated as nodes r_as / r_ir / r_pm25 (`TableFIS.instance`); `air:`
  window_sec / sample_sec / stale_sec in `hierarchy.yaml`. `python -m tools.plot_surfaces_v2` → `reports/surfaces/v2/`
  (min / max Mamdani dips ≈ 0.03 where equal rows cross — documented). Not wired into the running HFS yet.
  V2-3 (TOD-59) video R2 (`video.yaml`): share of unidentified persons × motion intensity, two tables chosen by the
  crisp `activ`; `TableFIS.rules()` lists equal cells once as common rules without the switch condition (8 + 8 + 8 =
  24), `rules(value)` = one whole table. `modules/hfs/v2/video.py` `VideoInputs` reuses the V1 `CameraSubsystem`
  evidence (p_unknown, m_motion = motion_level after background removal); ACTIV = location rule `activ` (true / false)
  else the activity schedule; `activ_meaning: people_expected | armed` in video.yaml flips the assignment. No camera
  data or no switch → R2 None. Surfaces `video_activ_true.png` / `video_activ_false.png`.
  V2-4 (TOD-60) acoustic R3 (`acoustic.yaml`, 9 rules, terms = proposal): loudness (dB above the microphone's
  background, `audio_level`, seeded from the TOD-54 calibration) × threat of the riskiest speech fragment of
  `window_sec` (`DangerWords.threat`: `threat_mode` count = N_dangerous / N_total | weighted = Σ degree / N_total;
  entries may carry `degree`). `modules/hfs/v2/acoustic.py`. `config.yaml` `hfs.version: v1 | v2`; v2 + autonomous →
  `apply_mode` sets `audio.mic.sound_type_classifier` and `speaker_id` false (kept for multiagent).
  V2-5 (TOD-61) top level in `modules/hfs/v2/top.py` (TOD-53 safety → HH, `chain_text` Ukrainian decision
  record); since TOD-69 one 3-input system (see V2-7). `pass_up: peaks` (shipped; `Hierarchy.pass_value`): each term's centroid →
  its point (L 0, M ⅓, H ⅔, HH 1), so a level stays that level upward. `modules/hfs/v2/system.py`
  `HierarchicalFuzzySystemV2` (V1 interface + device exclusion / publication policy) makes `hfs_risk` in the V1 shape
  + `hfs_version: v2`, `v2` chain, `explanation` when `hfs.version: v2` (`HFSModule.setup`); no TOD-50 / TOD-51. `config.yaml` ships `hfs.version: v2` (the V2 hierarchy decides by default; v1 still selectable).
  V2-6 (TOD-62): `pass_up: activations` (shipped) = Σ term activation · term point / Σ activation (`TableFIS.infer`
  returns `activations`): no defuzzify-and-reread drift (centroid of L 0.8 + M 0.2 = 0.22 = M); scenarios 0.86 vs
  0.76 (peaks) / 0.46 (centroid). `corridor: it2` works: `core.fuzzy.table.infer_interval` (TOD-45 FOU ±δ, KM spread
  around the type-1 COS point placed on the Mamdani value; δ = 0 → the value), `Hierarchy.evaluate(deltas=)`, chain
  top. `python -m tools.v2_report` → `reports/v2/` (rules, surfaces, monotonicity, golden, it2_example, V1 vs V2
  metrics: `experiments/hfs/v2.py` runs the Article 1 scenarios through `HierarchicalFuzzySystemV2` + variants,
  `experiments/hfs/relabel_v2.yaml` = labels that rested on noise type / speaker identity). Docs: template
  `tools/logic_docs/text/part1_v2.md` (Частина 1б) + `Facts._v2`, figures `v2_*`; rebuild without `--export` keeps the
  hand-edited PDF.
- L1 (TOD-63) danger-word lexicon UK + EN (`docs/lexicon_sources.md`; replaces `config/danger_words.yaml`):
  `data/lexicon/taxonomy.yaml` (hand-written categories: axis medical / crime / civil / help / none, official code or
  КК article, event level, rule 1–6 → level L / M / H / HH, never 0; items "word=english gloss" or {w, gloss, exclude:
  [forms that are common other words, «ніж» = than]}) → `python -m tools.lexicon_build build` (pymorphy3 + VESUM uk
  dictionary / lemminflect: lemma + every form; sources NRC-EIL, EmoLex, CrisisLex, Grievance, HurtLex only as a flag,
  raw files in git-ignored `data/lexicon/raw/`; I = NRC fear / anger of the word or its gloss, else category mean;
  d = (S + I) / 2) → committed seed `data/lexicon/danger_words.csv` + `danger_forms.csv` (kind 0 entry forms, 1 phrase
  words, 2 blocked forms) + `reports/lexicon/build.md`. Master copy at run time `lexicon.db` =
  `data/lexicon/danger_words.sqlite` (git-ignored, guarded; `modules/audio/lexicon_store.py` `LexiconStore`: add /
  update / delete with version + history; `tools.lexicon_build load` re-seeds). `modules/audio/lexicon.py` `Lexicon`:
  no lemmatiser at run time (stored forms → lemma, dict for words, pyahocorasick over the lemma sequence for phrases),
  `lexicon.alpha` / `levels` applied at load, optional `fuzzy` / `negation`, hot reload by the file's version every
  `reload_sec`; without the DB the seed (tests: `conftest.lexicon_from_seed`). `keywords.DangerWords` keeps the old
  interface: `grade` = A4 grade of the level (`lexicon.v1_grades` L, M 0.4 / H 0.7 / HH 1.0, V1 terms unchanged),
  `threat` count / weighted (d). Dashboard `#/lexicon` «Словник» (`/api/lexicon…`, admin changes). `python -m
  tools.lexicon_eval [--fetch]` (own sentences `data/lexicon/eval_own.csv`, ThreatCore, EmoBench-UA, Ukrainian
  toxicity; α / spacing sensitivity) and `python -m tools.lexicon_bench` (1 M entries) → `reports/lexicon/`.
  Every entry = a threat to life or health (no theft without violence, bullying, drugs, minor pain, interjections,
  bare profession words «поліція» / «кров»; phrases make them threats). Categories carry `contexts` (warehouse,
  school, hospital, police, fire_station, street, home; object categories road_accident, workplace_accident,
  life_support, firefighter_distress, attack_on_staff, missing_person, domestic_violence, animal_attack,
  public_hazard) — metadata + dashboard filter, every word counts everywhere; `data/lexicon/eval_objects.csv` =
  10 threats per object.
  Shout-only words (`uk_shout` / `en_shout`, column `shout`; picked from `tools.lexicon_build shout-candidates`):
  «поліція», «ніж», «кров», «швидка», «лікар», "police" … count only when the fragment is ≥ `lexicon.shout_db`
  (25) dB above the background: the mic controller adds `loudness_db` to every `speech` event (90th percentile of
  30 ms frames), `DangerWords.grade / threat(text, …, loudness_db)`; V2 acoustic falls back to `audio_level`.
- B1 (TOD-66) sound module fixes (`docs/audio.md` "Troubleshooting"): every speech segment is raised to
  `audio.mic.asr_target_dbfs` (−20, ≤ `asr_max_gain_db` 40) before Whisper (`mic_controller.normalise_gain`; a laptop
  mic gave −50 … −65 dBFS speech → empty / English text); `no_signal_sec` without frames → `device_health`
  `no_signal`, open failure → `open_failed` (log + Devices page + `hfs.health.exclude`); mic heartbeat carries
  `signal`, `loudness_db`, `last_text` (Devices page). `BaseModule.run` publishes a `module_error` alert (exception,
  where, hint for a missing package) before the process exits; `core/requirements_check.py` (called by `main.py`)
  names the requirements the interpreter lacks; the lexicon matches phrases without pyahocorasick (slower fallback).
  `tests/test_audio_e2e.py` (real Whisper: `AUDIO_E2E_WHISPER=1`).
  Latency: `speech.timing_sec` {queue, asr, speaker, total} + one log line per segment; Azure Whisper for speech has
  its own `audio.mic.azure_timeout_sec` (10, no retry → local). `audio.mic.debug_dir` (off) keeps segments Whisper
  heard nothing in as WAV. The vision consumer handles only device_online / offline / updated (a camera's
  device_health crashed actions / identity with KeyError).
- B2 (TOD-67) device management (`core/devices.py`, schema `core/sql/devices.sql`, migration adds `archived` to an old
  file): `archive` (kept, `enabled` off, hidden — `list_devices()` skips archived unless `include_archived=True`, so
  every subsystem ignores them), `delete` (refused while online; row → `removed_devices` so history keeps the name;
  `device_removed` event → device manager stops the pipeline, vision consumer / HFS forget it), `replace(new, old)`
  (location + enabled; old archived or deleted; the dashboard copies the calibration record), `replacement_candidates`
  (same node / kind / name, silent since before the new one appeared — the dashboard offers «замінити старий»).
  One physical device = one record: `identity_key` (serial / MAC in info, else stream URL without credentials /
  default port) is looked up before inserting; `merge_duplicates()` at hub start. Dashboard Devices page: sections
  devices / Нерозподілені / Архів / Видалені, rename, assign, archive, delete, replace (`DELETE /api/devices/{id}`,
  `POST /api/devices/{id}/archive`, `POST /api/devices/{id}/replace` — admin); trust and calibration lists show only
  active devices.
- B3 (TOD-68) device trust + calibration status independent of the mode (`core/device_trust.py`, no modules.trust
  import): calibration status = the stored record only (calibrated / expired after `max_age_days` / invalid / missing /
  factory; the worker's live `calibration_status` shown next to it); τ = measured accuracy (camera: LFW Wilson LB +
  1 − δ motion; mic: keyword accuracy_lower of config/uncertainty.yaml; gas: classifier test accuracy, Wilson LB; not
  measured 0.5) × calibration (1; 1 / uncertainty_factor while checked; 0.5 expired / missing / calibrating) × health
  (0 on an excluding device_health check). `trust.enabled` (default true) switches it off, not the mode. Dashboard
  `/api/devices` items carry `calibration` + `trust` (Devices page, tile dot, «Довіра» → «Довіра пристроїв»);
  `/api/calibration` lists the stored state of devices that have not reported yet (restart). The Beta channel
  registry (F23) stays the multiagent "Репутація каналів".
- D2 (TOD-65) short Ukrainian document of the autonomous system `docs/system_part1_uk.md` (+ `.pdf`; writing rules:
  only the current logic, no task numbers / versions / "was changed", terms explained, every number with a source
  or "вибір проєктування") and `python -m tools.make_docs_figures [--pdf]` → `docs/figures/`: hierarchy, membership
  functions (+ type-1 vs interval type-2), coloured rule matrices, surfaces (copied from reports/v2/surfaces), the
  threat cube computed by `TopLevelV2.combine` for all 64 level combinations (`threat_cube.png` 300 dpi, `_slices.png`,
  self-contained `threat_cube.html` with own canvas JS, no plotly), `example.json` = the worked example through the
  running V2 systems (`tests/test_docs_figures.py` checks the document's numbers against it). Colours L / M / H / HH
  `#7fcdbb #ffeda0 #e6550d #8b0000` (colour-blind safe, L* ≥ 10 apart). PDF via `tools/logic_docs/render.py`
  (sections run on, figures 78 %).
- V2-7 (TOD-69) review of the Part 1 document: `common.yaml` concentration «dangerous» peak 0.5;
  acoustic `threat_mode: weighted` default (t = Σ d_i / N_total; `DangerWords.threat` default too; `count` kept for
  comparison); top level = ONE Mamdani system R(R1, R2, R3), 64 rules, firing = min of three memberships — no R12
  anywhere. `core/fuzzy/table.py` 3-D tables (`layers: r3`, `cells: {term: 2-D table}`, `Table.axes` / `cell` /
  `layer`) and `switch.alternatives: true` (the switch is a setting, not a rule condition; `rules()` = the active
  table). `top.yaml` `top_table: non_overestimating` (default, «підхід без завищення небезпеки»;
  `non_overestimating_cell`: the highest level, ≥ 2 inputs at H+ → HH, all M → H, any HH → HH; symmetric, checked
  against the issue's slices) | `additive` («адитивний підхід», sum capped at HH); both written out cell by cell. `python -m tools.top_compare` → `reports/v2/top_compare/` (R(R1, R2) at R3 = 0 … 1,
  51 × 51, difference maps, cubes + slices, symmetry, 3-D monotonicity grid, scenarios: 13 of 64 cells differ,
  additive ≥ non-overestimating everywhere, mean +0.07, max +0.32; 50 scenarios disagree only on x08). Experiment
  variant `v2_additive` (no `v2_conservative` / `v2_joint`). `docs/figures`: `threat_cube_slices_additive.png`,
  `top_difference.png`; `example.json` carries `up` (passed-up values) and `r_additive`.
- V2-8 (TOD-70) rules page: `python -m tools.make_rules_page` → `docs/rules.html` (self-contained, no external
  CSS / JS; also written by `tools/make_docs_figures.py`), generated only from `config/fuzzy/v2/*.yaml` +
  `config/gases.yaml`: sections air lower (3 × 12, `TableFIS.instance`), R1 16, video 24 (8 common + 8 + 8, common
  cells dashed), R3 9, top 64 + 64 (active table first, badge; 4 slices by R3), safety rules 2 (+ C_crit / LEL table);
  per system coloured matrices, numbered Ukrainian rules (conditions in input order), membership mini-plots (inline
  SVG), inference line; search + subsystem / level filters (vanilla JS). Each rule carries `match` = the English text
  `TableFIS.infer` reports when it fires. Dashboard `GET /rules[?location=<id>]` (auth, read-only) renders it from the
  live configs and highlights the rules of the location's latest `hfs_risk` (`DashboardState.hfs_last`;
  `fired_rules_by_level` = R1 / R2 / R3 / top, first 5 each — the air lower nodes are not in it). Link from `#/rules`.
  `tests/test_rules_page.py`: counts, list = matrix per system, a changed config cell changes the page, committed copy
  fresh.
- V2-9 (TOD-71): `core/fuzzy/it2.py` was already the textbook triangle with an uncertain centre (UMF = trapezoid with a
  flat top on [c − δ, c + δ], LMF = min of the ±δ-shifted triangles, apex at c below 1) — only the hand-made Fig. 17
  of `make_docs_figures.type2` was wrong; it now plots `term_interval` itself (`tests/test_it2.py`: shape, UMF ≥
  type 1 ≥ LMF, KM corridor contains the type-1 value and collapses at δ = 0). No rule table changes at run time;
  "adaptive" in the code is only the motion detector's background model; the docs test forbids «адаптивн».
- T0 (TOD-72 … TOD-79) test campaign of the autonomous system: `python -m tests.campaign [--only T1,T2] [--quick]`
  → `reports/tests/<task>/` (CSV + figures + summary.md, seed / git / config hash in every file) and
  `reports/tests/REPORT_uk.md` + PDF (`tests/campaign/t6.py`, Jinja2 template `report_uk.md.j2`, numbers only from
  the result files). T1a (`public_data/`): `download.py` (registry `datasets.yaml`: UCI 270 / 322 / 309 / 360 / 357
  CC BY 4.0, SensEURCity CC BY 4.0 — two files by HTTP range from the 5.7 GB zip, iSCAPE CC0, EPA PurpleAir public
  domain; sha256 recorded; raw files in git-ignored `data/campaign/raw/`) and `convert.py` (reference concentration as
  the reading, slow data in real time, sensor error → δ_x, `reports/tests/T1a/datasets.md`). T1: `scenario.py` (one
  YAML per scenario in `tests/campaign/scenarios/{clean,semi,public,edge}/`, gas `preroll_s` 60 s of history),
  `streams.py` (worker-shaped events, faults), `emulators.py` (graphene curves through the real `GasWorker`),
  `runner.Harness` (one `HierarchicalFuzzySystemV2`, a location per scenario, both tables or `variants`),
  `oracle.py` (expected level from the requirements: dominant terms + tables, no inference), `metrics.py`
  (highest and sustained ≥ 3 steps), `montecarlo.py`, `sets/{clean,semi,edge}.py`. T2 `t2.py` (101 × 101, reuses
  `tools/plot_surfaces_v2` / `tools/top_compare`). T3 `t3.py` + `detectors.py` (CameraHealth / MicHealth /
  ReadingHealth on the faulty raw signal). T4 `speech/build.py` (FLEURS CC BY 4.0 instead of Common Voice — account
  only since 10/2025; synthetic danger phrases via macOS `say`; own recordings from git-ignored
  `data/campaign/audio/own/` per `speech/RECORDING.md`) + `t4.py` (local Whisper with the deployed options). T5
  `bench/run_all.py`. Runtime changes made for it: `top.yaml` `missing_policy` {not_installed: absent_L |
  two_input_table, failed: absent_L | unknown_corridor} (`TopLevelV2.combine(..., failed=)`, `HierarchicalFuzzySystemV2
  .failed_inputs`: a registered device without data = failed; `hfs_risk` `failed` / `sensor_fault`; defaults keep the
  old behaviour until the choice is confirmed), `modules/trust/health.ReadingHealth` in `DriverPoller` (driver-mode
  gas: sensor_error after `error_polls`, flat non-zero readings, spikes, noisy → `device_health`), malformed gas
  readings (`"abc"`, NaN) skipped instead of crashing the HFS (`gas_normalize._value`).
- T6 report (TOD-78, TOD-81): `REPORT_uk.md` + PDF + DOCX, sections 1–7 follow TOD-78 (set-up with platform +
  package versions and data sizes, surfaces, data results + both approaches, configurations / failures + the way of
  working without a sensor, speech, performance, conclusions with data / hardware limits), an appendix with the other
  figures and «Список джерел». Written for readers who never saw the code: `t6.check_text` fails the build on stage
  names (T1…), file names, «Джерело:», code identifiers / backticks, brands (Apple / macOS), Azure, «політика» (link
  targets and `$…$` formulas excluded). Setting numbers come from `t6.constants()` (configs + `runner.SUSTAIN` /
  `WARMUP`, `t3.FAULT_LEAD_S`), never typed. References: `t6.REFERENCES` (order = first citation, DOIs checked at
  doi.org / Crossref / DataCite), `DATASET_REFS` → «[n]» in the data set table. Labels: `STAGE_UK`, `GROUP_UK`,
  `SENSOR_UK`, `T4_UK`, `CHECK_UK` (self-diagnostic checks), `WAY_UK` (missing_policy values as «спосіб роботи без
  сенсора»). Platform: a Pi by model / RAM / OS, any other computer as «настільний комп'ютер, N ядер, M ГБ RAM»
  (`t6.platform`); the Pi run of the benchmark is still open. Formulas: LaTeX in `$…$` / a `$$…$$` line →
  `tools/logic_docs/texmath.py` (subset: \frac, _ ^, \sum, Greek, \nabla, \text; multi-letter indices upright;
  unsupported → `MathError`) → MathML in the HTML printed by Chrome, OMML (native Word equations) in the DOCX
  (`render.py`; `build.markdown_blocks` also joins wrapped list items). No pandoc / LaTeX needed. T2 no longer draws
  |∇R| maps (piecewise constant on these surfaces); gradients stay in the numbers. Axis labels use mathtext.
- T2-fix (TOD-80): one name for the top-level approaches everywhere — `non_overestimating` «підхід без завищення
  небезпеки» (default) | `additive` «адитивний підхід»; describe them by what they do, never by who proposed them.
  `modules/hfs/v2/top.py` `LEGACY_TABLES` reads the old config value silently (the only allowed occurrence; checked by
  `tests/test_naming.py` over code, configs, templates, docs and reports). Surface figures (`tools/plotting.py`, used
  by T2, `tools.top_compare`, `tools.plot_surfaces_v2`, the docs figures): output on a 401 × 401 grid (rows over
  processes with `fork`), `imshow` bilinear (drawing only — values never smoothed), one viridis scale [0, 1] with a
  continuous colour bar, level boundaries only as thin dashed contours, one shared scale for all gradient maps, 3-D
  meshes up to 201² with no mesh lines; axis labels with units (`plotting.AXIS_UK`). Rule tables / cube slices stay
  tables. `tools.top_compare --points` (statistics, 51) is separate from `--figure-points` (401).
- `modules/locations/` — F12: `state.LocationStateEngine` (safe / attention / danger / offline per location from its
  events + the latest `llm_decision` of that location; danger cools down after `cooldown_min`, Acknowledge clears it;
  per-location rules) and `module.LocationsModule` (emits `location_state_changed`, pushes `location_summary` —
  not logged, dashboard only — every 1.5 s on change; notifies). `modules/notify/service.py`: `data/notifications.db`,
  rate limit per (location, reason), Telegram via plain HTTPS for `danger` (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID).
  The aggregator keeps one scene per location (immediate snapshot of the critical location only, location name +
  rules in the digest, `global` site snapshot every `global_snapshot_min`); the LLM worker throttles per location
  and `llm_decision` carries `location_id`.
- `dashboard/static/` — F13 (TOD-24), single-screen redesign F21 (TOD-32: top-bar territory tabs + ◀ ▶ / ← → / Home / 1–9, Overview = cameras + cards + newest-first log, territory = camera + tabbed panel Події · Розмова · Газ · Рішення GPT, `ui.LiveList` keeps the scroll position; no page scroll, no scroll-snap) control room, plain ES modules (no build step, no CDN, nothing vendored):
  `app/main.js` (hash router `#/overview` `#/loc/<id>[/details]` `#/people` `#/devices` `#/locations`, carousel ← →,
  swipe, dots, ↓/↑ summary ⇄ details), `store.js` (REST + /ws state, names via person_id), `video.js` (one /ws/video
  socket, subscribes to visible tiles only), `charts.js` (canvas), `views/` (overview, grid, location, admin),
  `app.css` (no page scroll ≥ 1280×720, light/dark). Backend: `dashboard/video.py` (`FrameCache`: one 320 px frame per
  camera frame shared by all pages; `[4-byte len][header JSON][JPEG]`), `/static/{path}` (behind auth),
  `/api/history` (events of a location, read backwards from logs). See `dashboard/README.md`.
- `dashboard/` — F7 (TOD-18): `server.DashboardModule` runs uvicorn (FastAPI) in a background thread on
  `dashboard.port` (8000); the orchestrator forwards all events + heartbeats (`subscribe: ["*", "heartbeat"]`).
  `/api/persons` (F9: list, PATCH rename, POST merge, DELETE, thumbnail) is the single rename point.
  `/ws` pushes events (last 200 from `logs/<date>/events.jsonl` on connect), `/video` MJPEG from the vision shared
  buffer (`dashboard_fps`), `/api/status` (heartbeats incl. `heartbeat_payload()` extras: vision FPS, mic state;
  CPU temp, RAM), `/api/snapshot/{id}` (digest sent to GPT + JSON), `/api/incident/{id}` (zip). HTTP Basic auth from
  DASHBOARD_USER / DASHBOARD_PASS; without them it binds 127.0.0.1 only. `static/index.html`: single page, vanilla
  JS + Chart.js (CDN), all event text inserted via textContent.
  - `modules/audio/mic_controller.py` — F4 microphone: STANDBY (RMS + webrtcvad on 30 ms frames, nothing recorded)
    / ACTIVE (scene_active, loud sound or speech; speech segments → `modules/audio/whisper_client.py` → `speech`
    with `backend`). `whisper_backend: azure` falls back to local faster-whisper when keys are missing or a request
    fails (Azure retried after `azure_retry_sec`); `azure_only` = cloud only, no fallback; `local` = local only;
    `WhisperOptions` (both backends): fixed `language` or detection restricted to `languages` (Azure re-asks in the
    first one), beam 5, no `condition_on_previous_text`, hallucination filter (silence / compression ratio / known
    phrases); `whisper_max_backlog` skips stale segments on a slow Pi. Target device is the Pi: no GPU-only paths.
    `mic_state` events (source system). F10 (TOD-21) `speaker_id: true`: `modules/audio/speaker.py`
    `SpeakerAnalyzer` (16 kHz + 80 Hz high-pass + loudness norm, 1.5 s / 0.75 s windows, ECAPA in mini-batches,
    agglomerative cosine clustering + split pass → speaker turns; per cluster `registry.rank()` → known / unknown_N /
    uncertain; clean single-speaker chunks enrich the profile) and `modules/audio/attribution.py` (Whisper segments
    aligned / split to turns; `TranscriptLog` → `logs/<date>/transcripts.jsonl` + `.txt`). One `speech` event per
    segment: `person_id`, `speaker_name`, `speaker_score`, `speaker_status`, `text`, `start`/`end`, `location_id`,
    `device_id`. Voice ↔ face linking from forwarded `object_detected` / `person_identified`.
    `tools/calibrate_voice.py` → EER + suggested `identity.voice_threshold`.
- `config.yaml` — non-secret settings per module; `.env.example` — required secret names.
- `system_setup/logger_setup.py` — shared logger: `init_logger()` + `set_logger_params(logger, log_file,
  log_level, no_log_file)`. Re-created after the original was lost; keep this signature stable.
- `multi_model_sentence_data.xlsx` — Whisper models' transcripts of test sentences (read by `tools/trust_priors.py`
  `--asr-xlsx`); `speech_to_text_whisper/warmup_audio.wav` — a speech sample (`tools/audio_bench.py`); the folder
  also holds the git-ignored reference voices `voices/*.wav` (`tools/enroll.py --voice`).

## Environment
- Python 3.12, pip + `requirements.txt` (no lock file, no pyproject).
- System dependency: PortAudio (`brew install portaudio`) for sounddevice (microphones).

## Commands
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
```bash
pip install -r requirements-dev.txt     # pytest, ruff
python -m pytest                        # tests/ (no microphone, models or network needed)
ruff check core modules tests           # lint new code only
python -m modules.gas.data              # regenerate data/gas/data_clean.xlsx + replay_demo.csv
python -m modules.gas.train             # train gas models (~10 s) → models/, reports/
python -m modules.vision.export         # yolo11n.pt → models/yolo11n_ncnn_model
python -m modules.vision.bench --source synthetic   # vision FPS/RAM (on the Pi: camera)
YOLO_TEST_MODEL=yolo11n.pt python -m pytest -k real_yolo   # optional test with a real model
python main.py                          # whole system (Ctrl+C to stop); events → logs/<date>/events.jsonl
python -m tools.test_llm --dry-run      # GPT example cases: tokens / cost; without --dry-run needs .env keys
python -m modules.vision.demo 0 --pose-model yolo11n-pose.pt   # webcam: objects + actions
python -m tools.identity list                 # F9 registry: rename unknown_3 Oleh / merge / delete / history
python -m tools.enroll --name Oleh --faces data/faces/Oleh/ --voice speech_to_text_whisper/voices/oleh.wav
python -m tools.calibrate_voice --audio <dir>/<name>/*.wav   # voice_threshold from EER (≥ 2 people)
YOLO_POSE_TEST_MODEL=yolo11n-pose.pt python -m pytest -k real_pose
```
- No CI yet.

## Gotchas
- First run downloads models from Hugging Face (local Whisper, SpeechBrain ECAPA into `model/`).
- `numpy<2.0.0` and `torch~=2.3.0` are pinned on purpose (torch 2.3 is built against numpy 1.x).
  `pandas~=2.3` keeps it that way — pandas 3 pulls numpy 2 and breaks scipy/torch. Run `pip check` after changes.
- Installing ultralytics without constraints upgrades numpy to 2.x and torch: keep `torchvision~=0.18.0`
  in requirements. Ultralytics auto-installs missing extras at runtime (`lap`, `ncnn`) — pin them instead.
- Shared memory (`SharedFrameBuffer`) is not cleaned up by process exit; stale blocks live until reboot
  or `unlink()`. On macOS the name must be ≤ 30 chars.
- Gas models are pickles tied to the scikit-learn version: retrain after upgrading sklearn
  (`GasPredictor` logs a warning on mismatch). `SVC(probability=True)` is deprecated in sklearn 1.9.

## Secrets & config
- Azure OpenAI: env vars `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`.
- Never read, print or commit `.env` or any file containing keys.

## Code conventions
- PEP 8, 4 spaces, snake_case; classes PascalCase; module constants UPPER_CASE.
- New tunable values go into `config.yaml` (with a source in `config/parameter_sources.yaml` for `hfs.*`), not as
  literals in code.
- Log via `logger` from `system_setup.logger_setup`, not `print`.
- Docstrings in `:param x:` / `:return:` style.
- Existing comments may be Ukrainian; don't translate them. New docs/comments in English.
- No mass reformatting or refactoring outside the task scope.

## Git workflow
- Remote `origin` → github.com/TodaysMonkeyJob/pythonProject1, main branch `master`.
- Tasks are tracked in Linear. One branch per task from up-to-date `origin/master`: `feature/tod-<N>`.
- Never commit or push directly to `master`.
- Commit message: `TOD-<N>: <imperative summary>` (subject ≤72 chars; body optional).
- Before committing: `pytest` and `ruff` (on new/changed code) must pass; show the diff.
- `git commit` only after confirmation; `git push` and PRs only on explicit request.

## Do not touch
- `.env` and any secret/credential files.
- `.idea/` (local IDE settings, git-ignored).
- `multi_model_sentence_data.xlsx`, `speech_to_text_whisper/warmup_audio.wav` — data/binaries.
- `speech_to_text_whisper/voices/`, `model/` — reference voices and model cache (never commit).
- Data / lexicon / calibration / models / article data are never removed by a cleanup (TOD-64 kept them).
- `data/devices.db*` — the user's device registry (locations, enabled, node tokens), never delete.
- `data/notifications.db*`, `exports/` — the user's notifications / snapshots / outbox (live runs: redirect them).
- `data/tls/` (hub HTTPS key), `data/node_agent/` (edge token) — secrets, git-ignored, never commit.
- `reports/identity_metrics.json` — written by the live identity process (tests: tmp paths, guarded).
- `data/faces/`, `data/identity.db*` — face photos, face / voice embeddings (biometric data, git-ignored, never
  commit). Tests must use `tmp_path` registries and log dirs: `tests/conftest.py` fails the run if real
  `data/identity.db*` or `logs/*/*` change. Never delete them without checking — they hold the user's live data.
