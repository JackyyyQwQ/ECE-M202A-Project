# Deadline-Aware Collaborative Audio Inference

[Project website](https://jackyyyqwq.github.io/ECE-M202A-Project/) · [Architecture](docs/architecture.md) · [Proposal](docs/proposal.md) · [Reproduce](docs/REPRODUCE.md) · [References](docs/references.md)

**UCLA ECE M202A / CS M213A · Fall 2026 · Junchi Chen and Wei Zhang**

An Arduino Nano 33 BLE Sense replays prerecorded audio, computes compact INT8 CNN
features and sends them over USB to a Mac. The Mac runs a frozen BiGRU detector and
chooses **REPORT**, **WAIT** or **REFINE**. REFINE retrieves buffered PCM and replaces
one compact feature with a large-CNN feature before recomputing the detector.
The project studies the accuracy, reporting-delay and communication trade-off.

**Final scope: finite prerecorded audio replay on physical hardware.** The selected
controller is **V1.3 Round 1, seed 2026, full-training epoch 1**. Original V1-2000 is
the learned no-retrieval comparator. Controller development is closed; live
microphone acquisition and indefinite continuous operation are future work.

## Architecture

```text
Nano: prerecorded 16 kHz PCM → log-mel + causal normalization → compact INT8 CNN
      ↘ 32,000-sample PCM ring         ↓ five 128D features / 320 ms over USB
Mac:                         frozen BiGRU → event detector → V1.3 controller
      PCM request ← REFINE ←──────────┘           ├─ REPORT: commit in order
      large CNN → replace one feature → recompute └─ WAIT: await received context
```

The controller is a **61→128→128→3 MLP**, using frozen scaling and legal masked
argmax. The per-frame deadline is **2,000 ms**. One optional **4,096-sample / 256 ms**
PCM request must fit the **9,000-byte session cap**. The receiver uses actual packet
arrival and elapsed time; committed reports are chronological and immutable.
[Final design and identities](docs/reports/FINAL_DESIGN_FREEZE.md).

## Final results

**Physical Nano–Mac replay:** 15 completed runs and one preserved no-data failure.
On the adaptive development fixture, V1.3 autonomously selected one REFINE request
(**8,536 protocol bytes**); its disabled comparison selected none. Both wire audits
found zero INT8 errors, and all 4,096 retrieved PCM samples matched. Enabled mean/p95
delay was **861.06/1,080.73 ms**, with no 2,000 ms deadline misses. Its mean exceeded
the proposed 850 ms reference limit. This demonstrates adaptive execution, not an
accuracy gain. [Physical results](docs/reports/PHYSICAL_TEST_RESULTS_FINAL.md).

**Frozen internal evaluation:** hardware-calibrated desktop replay on 138 recordings;
these are not direct hardware measurements.

| Policy | Timely boundary F1 | Mean / p95 delay | PCM requests |
|---|---:|---:|---:|
| Immediate REPORT | 38.404% | 700.42 / 828.00 ms | 0 |
| Original V1-2000 | 39.839% | 790.41 / 1,020.00 ms | 0 |
| **V1.3 R1, seed 2026** | **40.287%** | **821.99 / 1,081.70 ms** | **65** |
| Same V1.3, REFINE disabled | 40.306% | 803.37 / 1,084.00 ms | 0 |

V1.3 minus V1: **+0.448 percentage points, paired 95% CI [−0.245, +1.179]**.
REFINE on minus off: **−0.019 points [−0.483, +0.473]**. Neither establishes
statistically significant superiority or aggregate refinement benefit. All three
frozen fine-tuning seeds and comparators are retained in the
[full evaluation](docs/reports/Controller_V1_3_Final_Internal_Evaluation.md) and
[comparison CSV](results/internal/comparison.csv). The original recommendation to
retain V1 remains in the [V1.3 research report](docs/reports/Controller_V1_3_Results.md).

**Public controller evaluation was not completed** because of download/DNS access.
No public controller scores are claimed. The frozen protocol is retained for later
execution without tuning. [Status](docs/reports/Controller_V1_3_Public_Evaluation_Status.md).

## Repository structure

| Directory | Contents |
|---|---|
| `configs/` | Frozen protocols, splits, calibration, environment and relocation/artifact manifests |
| `data/` | Data helpers and acquisition/provenance instructions; no raw recordings |
| `docs/` | Original proposal, final design, reproduction guide and essential reports |
| `firmware/` | Final Nano Zephyr/DSP/TFLM/PCM source |
| `models/` | Final compact CNN and exact frozen controller checkpoints |
| `receiver/` | Mac streaming receiver, V1/V1.3 implementations and required comparator utilities |
| `results/` | Final internal/physical summaries, figures and verification evidence |
| `scripts/` | Deployment, firmware build, evaluation, training reference and packaging entrypoints |
| `tests/` | Receiver, model/scoring, native-ring and relocation checks |

## Project milestones

| Stage | What was tested | Evidence |
|---|---|---|
| Feasibility | Sound-event detection and boundary refinement | [Initial prototype](docs/feasibility.md) |
| Reference model | Pretrained detector accuracy and bounded lookahead | [Detector comparison](docs/dcase2019_model_comparison.md) · [Lookahead sweep](docs/lookahead_sweep.md) |
| MCU encoder | Distillation, rolling normalization, quantization and Nano timing | [Encoder study](docs/distillation_refine.md) · [Nano benchmarks](docs/nano_encoder_benchmark.md) |
| Early controller | REPORT, WAIT and selective PCM retrieval on development recordings | [Controller simulation](docs/controller.md) · [USB-calibrated replay](docs/controller_usb_replay.md) |
| Final controller | Frozen V1.3, physical runs and internal evaluation | [Physical measurements](docs/reports/PHYSICAL_TEST_RESULTS_FINAL.md) · [Internal comparison](docs/reports/Controller_V1_3_Final_Internal_Evaluation.md) |
| Additional board pilot | Paired REPORT and V1.3 on longer excerpts after one flash | [Pilot results](docs/reports/Batch_replay_pilot.md) · [Batch firmware and runner](firmware/batch/README.md) |

The final model and protocol identities live in `configs/`. The frozen evaluator
imports older comparators from `receiver/controllers/_compat/`. Historical student
weights, benchmarks and scripts retain their checkpoint paths for reproduction.

## Reproduce

Use the existing compatible Python 3.11 environment. For a new environment only:

```bash
conda env create --prefix ./.conda --file environment.yml
conda activate "$PWD/.conda"
```

Install the separately supplied, hash-verified deployment bundle; it contains the
external DCASE checkpoint/source and exact PCM fixtures/firmware exports:

```bash
python scripts/setup_assets.py --bundle /absolute/path/p13-deployment-2026-12-05.tar.gz
python scripts/project.py verify
python scripts/project.py test
python scripts/project.py smoke
python scripts/project.py receive --help
```

The launcher assembles original frozen paths **only inside ignored
`results/runtime/`**. Source, model and protocol bytes are unchanged. Use the launcher
rather than directly executing relocated modules. No raw dataset, training buffer,
inference cache, Conda environment or Docker image is committed.

See [reproduction and Nano operation](docs/REPRODUCE.md),
[layout exceptions and retained dependencies](docs/REORGANIZATION.md), and
[verification results](results/verification/summary.json). Microphone capture,
full-prefix BiGRU growth, indefinite session boundaries, budget resets and counter
rollover remain future work.
