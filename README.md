# IoT Guard — fuzzy security system for cameras, microphones and gas sensors

A local security system for a Raspberry Pi hub (a Mac works for development). Cameras, microphones and gas sensors
of every location feed one event bus. It runs in two modes, switched on the dashboard (whole system or per
location):

* **Autonomous** (Article 1) — a hierarchical fuzzy system decides on the device: air pollution R1, video R2 and
  sound R3 → the overall threat R. No cloud, no agents.
* **Multi-agent** (Article 2) — agents (video, audio, fuzzy, validation) and GPT analysis work inside a fuzzy risk
  corridor over trusted physical evidence; the hierarchical fuzzy system stays the fallback.

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python main.py                          # whole system → http://127.0.0.1:8000 (main.py --mode autonomous|multiagent)
python -m pytest && ruff check core modules tests tools experiments agents dashboard drivers
python -m tools.make_docs_figures --pdf # figures + PDF of the short documentation (docs/system_part1_uk.md)
python -m tools.make_rules_page         # every rule table on one page → docs/rules.html (dashboard: /rules)
python -m tools.v2_report               # rule printouts, surfaces, golden examples, metrics → reports/v2/
python -m tools.top_compare             # non-overestimating vs additive top level: surfaces, differences, scenarios
python -m experiments.hfs.run --seed 42 # Article 1 scenarios → reports/article1_<date>/
python -m experiments.agents.run --seed 42   # Article 2 comparison → reports/article2_<date>/
```

## Documentation

| Document | What |
| -- | -- |
| [`docs/system_part1_uk.md`](docs/system_part1_uk.md) (+ PDF) | short description of the autonomous system in Ukrainian: structure, rule matrices, threat cube, worked example |
| [`docs/rules.html`](docs/rules.html) | every rule of the autonomous system on one page (tables, numbered Ukrainian rules, terms, safety rules), generated from the configs; live on the dashboard at `/rules` (`?location=<id>` marks the rules of the last decision) |
| [`docs/logic/`](docs/logic/README.md) | full human documentation (Ukrainian): autonomous and multi-agent parts, formulas, sources |
| [`docs/modes.md`](docs/modes.md), [`docs/agents.md`](docs/agents.md), [`docs/article2_architecture.md`](docs/article2_architecture.md) | modes and the multi-agent system |
| [`docs/sensors.md`](docs/sensors.md), [`docs/calibration.md`](docs/calibration.md), [`docs/uncertainty.md`](docs/uncertainty.md) | gas sensors and drivers, persistent calibration, measured sensor uncertainty |
| [`docs/audio.md`](docs/audio.md), [`docs/lexicon_sources.md`](docs/lexicon_sources.md) | sound pipeline and troubleshooting, the danger-word lexicon and its sources |
| [`docs/parameters.md`](docs/parameters.md) | every fuzzy variable and threshold with its source |
| [`docs/cleanup_2026-12.md`](docs/cleanup_2026-12.md) | what the December 2026 cleanup removed (tag `pre-cleanup-2026-12`) |
| `CLAUDE.md`, module READMEs, `deploy/NETWORK.md` | developer reference |

## Autonomous mode (Article 1)

```mermaid
flowchart BT
  AS["asphyxiant gases<br/>CO, CO₂, H₂S"] --> RAS["R_AS · 12 rules"]
  IR["irritant gases, solvents<br/>NH₃, NO₂, SO₂, Cl₂ …"] --> RIR["R_IR · 12 rules"]
  PM["particles PM2.5"] --> RPM["R_PM2.5 · 12 rules"]
  RAS & RIR & RPM --> R1["R1 air · 16 rules"]
  CAMS["camera: unknown share, motion,<br/>ACTIV switch"] --> R2["R2 video · 24 rules"]
  MICS["microphone: loudness above background,<br/>threat of the words"] --> R3["R3 sound · 9 rules"]
  R1 & R2 & R3 --> R["R(R1, R2, R3) · 64 rules"]
```

* The hierarchy above is the default (`hfs.version: v2` in `config.yaml`); `v1` selects the earlier
  three-subsystem rule bases of `config/fuzzy/{gas,camera,audio,top}.yaml`.
* Every subsystem is a Mamdani fuzzy system written as a rule table (`config/fuzzy/v2/*.yaml`); every output uses the
  terms L, M, H, HH on [0, 1].
* Air: each substance as a share of its critical concentration (NIOSH IDLH, EPA AQI for PM2.5), summed within a
  group (mixture index), plus its change over 60 s. A gas whose lower bound reaches the critical level makes R
  critical whatever the tables say; ≥ LEL adds an explosion flag.
* Sound: the threat of a speech fragment t = Σ danger degree / number of words, from a graded UK + EN lexicon of
  threats to life (`data/lexicon`, sources in `docs/lexicon_sources.md`); some words count only when shouted.
* Top level: one system with three inputs and 64 rules (firing strength = min of the three conditions); the
  non-overestimating approach by default (the highest level; two inputs at H or above → HH; all three M → H), the additive
  table for comparison: `python -m tools.top_compare` → `reports/v2/top_compare/`.
* Calibration is stored per device and survives restarts; device trust = measured accuracy × calibration × health,
  in both modes.

![Threat cube: overall threat R for all 64 level combinations of R1, R2, R3](docs/figures/threat_cube.png)

The cube (the non-overestimating approach) is computed by the running top level (`python -m tools.make_docs_figures`); slices:
`docs/figures/threat_cube_slices.png`, interactive: `docs/figures/threat_cube.html`.

## Multi-agent mode (Article 2)

### Module dependencies

```mermaid
flowchart LR
  subgraph Devices
    CAM["Cameras / phone / RTSP"]
    MIC["Microphones"]
    GAS["Gas sensor"]
  end
  subgraph Perception["Perception, one process per device"]
    VIS["vision@cam<br/>YOLO + ByteTrack, motion"]
    ACT["actions<br/>pose rules"]
    IDN["identity<br/>YuNet + SFace, quality gate, dedup"]
    AUD["audio@mic<br/>VAD, Whisper, ECAPA speakers"]
    GASM["gas<br/>classifier + trend"]
  end
  REG[("identity registry<br/>data/identity.db")]
  DEV[("device / location registry<br/>data/devices.db")]
  ORCH{{"orchestrator router<br/>+ F16 trust scoring"}}
  AGG["aggregator<br/>snapshots v2, CSV, incidents"]
  OUT[("outbox.db")]
  LLM["LLM worker<br/>F19 gate · GPT · F17 corridor"]
  LOC["locations<br/>state + notifications"]
  DASH["dashboard<br/>control room"]
  FUZ[["core/fuzzy<br/>config/fuzzy.yaml"]]

  CAM --> VIS --> ACT & IDN
  MIC --> AUD
  GAS --> GASM
  IDN <--> REG
  AUD <--> REG
  VIS & ACT & IDN & AUD & GASM -->|"events"| ORCH
  ORCH -->|"logs/date/events.jsonl"| ORCH
  ORCH --> AGG --> OUT --> LLM
  ORCH -->|"trusted evidence"| LLM
  LLM -->|"llm_decision"| ORCH
  ORCH --> LOC & DASH
  DEV --- ORCH & LOC & DASH
  FUZ -.-> ORCH & AGG & LLM
```

| Package | Depends on | Provides |
| -- | -- | -- |
| `core/` (events, bus, logger, config, module, orchestrator, devices, identity, fuzzy) | — | event schema v2, processes, registries, fuzzy engine |
| `modules/vision`, `modules/audio`, `modules/gas` | `core` | perception events |
| `modules/trust` | `core/fuzzy` | trust degree τ, provenance, claim type (F16) |
| `modules/aggregator` | `core`, `core/fuzzy` | snapshots, LLM view v2 (F18), outbox |
| `modules/envelope` | `core/fuzzy`, `modules/llm/calibration` | risk corridor + confirmation (F17) |
| `modules/llm` | `envelope`, `aggregator/outbox` | gating (F19), GPT client, calibration (F18) |
| `modules/locations`, `dashboard` | `core` registries | per-location state, notifications, UI |
| `experiments` | all of the above | evaluation harness (F20) |

### How a decision is made

```mermaid
flowchart TD
  E["Event from a device"] --> T{"F16 trust scoring<br/>τ = min(source, ASR, consistency)"}
  T -->|"claim lowers risk?"| C["claim_type deescalation /<br/>instruction_to_system"]
  T --> S["Aggregator snapshot<br/>fuzzified, trusted / untrusted evidence"]
  C --> S
  S --> G{"F19 gate"}
  G -->|"critical event · critical floor ·<br/>untrusted lowering claim"| CALL["GPT call"]
  G -->|"novel / uncertain / refresh<br/>and interval allows"| CALL
  G -->|"routine"| FZ["fuzzy-only decision<br/>risk = r_floor, rule summary"]
  G -->|"needed but interval not over"| WAIT["wait — newer snapshot supersedes"]
  CALL --> R["GPT: risk_level + risk_distribution"]
  R --> K["F18 calibration<br/>r_LLM = centroid Σ p·μ"]
  K --> P{"F25 two-sided corridor<br/>h = sup min(μ_GPT, μ_K)"}
  P -->|"GPT below, h < h_min → L"| REJ["deescalation_rejected"]
  P -->|"GPT above, h < h_min → U"| REV["escalation_review<br/>operator accepts / rejects"]
  REV --> D
  P --> D["llm_decision → location state,<br/>notifications, dashboard"]
  FZ --> D
  REJ --> D

  subgraph Corridor["F17 / F24 inputs: all physical evidence, uncertainty u widens the FOU"]
    F1["r_floor = max(KM y_l, centroid of the strongest lower firing)"]
    F2["r_ceil = KM y_r — the interval type-2 corridor"]
    F3["c = safety confirmation:<br/>clean gas, normal motion, known person,<br/>no stranger, no risky action · operator ack = 1"]
  end
  Corridor -.-> P
```

F25: the corridor has two active bounds L = (1 − c)·(y_l + λ(y_r − y_l)) and U = y_r. GPT's risk distribution is a
fuzzy set; where it meets the corridor (agreement h ≥ h_min) GPT refines the risk inside [L, U], otherwise the bound
holds — below it the lowering is rejected, above it the operator decides on the dashboard. Lowering below L needs
confirmation (the lower end of an IT2
confirmation interval, so uncertain sensors cannot confirm safety). Speech and scene text never confirm safety —
claims below the cost-fitted `trust.claim_threshold` are quoted to GPT as untrusted evidence and listed as ignored.

## Privacy

Images, audio and embeddings stay on the device (`data/`, `logs/`, `exports/` are local); GPT receives only the
compact text / fuzzified JSON view, never media or raw sensor values. Secrets live in `.env` (never committed).
