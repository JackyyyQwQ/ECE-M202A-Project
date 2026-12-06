# Deadline-Aware Collaborative Audio Inference

**UCLA ECE M202A / CS M213A · Fall 2026 · Junchi Chen and Wei Zhang**

An Arduino Nano 33 BLE Sense sends compact audio features to a Mac. A frozen
laptop controller decides when to **REPORT**, **WAIT**, or **REFINE** by retrieving
buffered PCM and replacing one compact feature with a large-CNN feature.
The research question is whether selective waiting and retrieval improve sound-event
boundary detection under reporting deadlines, limited memory and communication.

**Final implementation: finite prerecorded audio replay on the physical Nano.**
Controller development is closed. The selected research controller is **V1.3
Round 1, seed 2026, full-training epoch 1**. Seeds 2027 and 2028, original V1-2000,
V6-3 and rule-based comparators are retained. Live microphone acquisition and
indefinite continuous operation are future work.

[Handoff and reproduction](handoff/README.md) ·
[Final design](handoff/reports/FINAL_DESIGN_FREEZE.md) ·
[Final physical results](handoff/reports/PHYSICAL_TEST_RESULTS_FINAL.md) ·
[Final internal evaluation](handoff/reports/Controller_V1_3_Final_Internal_Evaluation.md) ·
[Public evaluation status](handoff/reports/Controller_V1_3_Public_Evaluation_Status.md) ·
[Original proposal](docs/proposal.md)

## Frozen system

```mermaid
flowchart LR
    PCM[Prerecorded PCM on Nano] --> DSP[Log-mel DSP and causal normalization]
    DSP --> CNN[INT8 compact CNN]
    CNN --> USB[Five-frame feature batches over USB]
    USB --> GRU[Mac BiGRU and hysteresis detector]
    GRU --> CTRL[V1.3 controller]
    CTRL -->|REPORT| Events[Chronological immutable reports]
    CTRL -->|WAIT| USB
    CTRL -->|REFINE| Ring[Nano PCM ring buffer]
    Ring --> Large[Mac large CNN]
    Large -->|Replace one feature and recompute| GRU
```

| Component | Final configuration |
|---|---|
| Device | Nano 33 BLE Sense, nRF52840; Zephyr; USB CDC |
| Audio / feature cadence | 16 kHz PCM; 64 ms feature step; five 128-dimensional INT8 features per batch (320 ms) |
| Frontend | Frozen log-mel DSP, causal 2 s normalization, distilled compact CNN and its existing quantization |
| Host detector | Frozen official DCASE 2023 large CNN/BiGRU; existing event hysteresis and scoring |
| Controller | One 61 → 128 → 128 → 3 MLP, ReLU; frozen observation scaling and legal masked argmax, REPORT/WAIT/REFINE tie order |
| Training history | Initialized from original V1 DDQN; Round-1 supervised complete-rollout advantage fine-tuning with conservative preservation; no deployment training |
| Deadline / PCM cap | 2,000 ms per frame; 9,000 additional PCM protocol bytes per finite session |
| REFINE | At most one attempted 4,096-sample (256 ms) retrieval; large-CNN replacement; chronological reports are never revised |
| Selected checkpoint | `output/controller_v1_3/round1/full/2026/best_constrained.pt` |

Selected checkpoint SHA-256:
`d8f0624ae62f6079e4a318aae37bbf342844a6dd59ba6d015f18ee4e67c4929f`.
[The original freeze](handoff/reports/FINAL_DESIGN_FREEZE.json) and
[separate final evaluation seal](output/final_frozen_v13_evaluation/protocol.json)
retain all model, configuration and source identities. Packaging does not replace
these manifests or modify frozen inference code.

## Completed physical operation

Sixteen saved hardware attempts were independently audited: **15 completed and
one preserved no-data failure**. The additional adaptive fixture demonstrated an
autonomous learned REFINE decision; its REFINE-disabled control made no request.
This fixture was selected for action coverage on development audio, not accuracy.

| Adaptive hardware run | REFINE on | REFINE off |
|---|---:|---:|
| REPORT / WAIT / REFINE actions | 21 / 3 / 1 | 23 / 2 / 0 |
| Additional PCM protocol bytes | 8,536 | 0 |
| Total captured application bytes | 12,096 | 3,560 |
| Mean / p95 reporting delay, ms | 861.059 / 1,080.726 | 792.890 / 1,022.475 |
| Maximum reporting delay, ms | 1,133.333 | 1,086.492 |
| Deadline misses / dropped feature batches | 0 / 0 | 0 / 0 |
| INT8 feature error | 0 LSB | 0 LSB |

Retrieved PCM matched all 4,096 reference samples. The enabled run exceeded the
**proposed** 850 ms mean-delay reference by 11.059 ms; both runs met the actual
2,000 ms deadline. These are separate physical sessions, not repeated paired
accuracy trials. Firmware used 31.54% FLASH and 78.12% RAM. See the
[final audit summary](output/physical_final_review/audit/summary.json) and the
[preserved fourteen-attempt report](handoff/reports/PHYSICAL_TEST_RESULTS.md).

## Quantitative controller evaluation

The following are **hardware-calibrated desktop replay**, not direct board
measurements, on the frozen 138-recording internal partition. No configuration
was changed using these results. F1 below is pooled **timely boundary F1**;
event F1 requires both onset and offset matching and is reported separately in
the full evaluation. Ordinary boundary F1, all seeds, confidence intervals,
REFINE-disabled and controller-overhead results are retained in the
[machine-readable comparison](output/final_frozen_v13_evaluation/internal/analysis/all138/comparison.csv).

| Frozen policy | Timely boundary F1, % | Mean / p95 delay, ms | Requests / 138 | Additional PCM bytes |
|---|---:|---:|---:|---:|
| Immediate REPORT | 38.404 | 700.42 / 828.00 | 0 | 0 |
| Fixed WAIT | 37.608 | 1,008.90 / 1,148.00 | 0 | 0 |
| Guarded no-PCM | 37.633 | 839.56 / 1,404.00 | 0 | 0 |
| Uncertainty REFINE | 39.286 | 819.16 / 1,017.70 | 134 | 1,145,253 |
| Original V1-2000 | 39.839 | 790.41 / 1,020.00 | 0 | 0 |
| V5 accuracy-only, seed 2026 | 39.348 | 817.28 / 1,017.70 | 130 | 1,110,653 |
| V6-3, seed 2026 | 39.880 | 794.01 / 1,020.00 | 26 | 222,298 |
| **V1.3 R1, seed 2026, selected** | **40.287** | **821.99 / 1,081.70** | **65** | **555,525** |
| Same V1.3, REFINE disabled | 40.306 | 803.37 / 1,084.00 | 0 | 0 |

V1.3's paired difference from original V1 is **+0.448 percentage points,
95% CI [−0.245, +1.179]**. Its REFINE-on/off difference is **−0.019 points,
95% CI [−0.483, +0.473]**. These do not establish statistically significant
superiority or an aggregate refinement accuracy benefit. The three enabled
fine-tuning seeds average 40.225% ± 0.107 percentage points (sample SD).
All meet the proposed 850/1,400 ms mean/p95 limits in this simulation.

V1.3 is selected to demonstrate a unified deadline-aware collaborative controller
that actually uses all three actions. This project decision does not reverse the
[V1.3 experiment's recommendation](handoff/reports/Controller_V1_3_Results.md)
to retain original V1 based on its accuracy/latency/communication evidence.
The internal partition was used in earlier evaluations and is not a historically
untouched confirmatory benchmark.

![Frozen internal accuracy/latency/communication comparison](output/final_frozen_v13_evaluation/internal/analysis/all138/tradeoffs.png)

**Public controller evaluation was not completed.** Download/DNS access prevented
the reserved 692-recording evaluation and its 688-recording overlap-exclusion
sensitivity analysis. The separate frozen protocol and adapter are ready; no
public controller scores are claimed. Earlier reports of offline reference
DCASE audio models on public audio are a different experiment and remain in
[the historical detector report](docs/dcase2019_model_comparison.md).

## Get a runnable checkout

Clone into a directory named `ECE-M202A-Project`. Run the following from its root.
Use an existing compatible environment if available; do not reinstall it merely
for this handoff. The tested environment is Python 3.11 on macOS ARM64.

```bash
# Only if an environment is needed:
conda create --prefix ./.conda python=3.11 pip -c conda-forge
.conda/bin/python -m pip install -r handoff/environment/requirements-frozen.txt

# Restore original parent-directory report/seal layout (safe, no overwrite):
.conda/bin/python handoff/restore.py

# After receiving the separately supplied deployment bundle:
.conda/bin/python handoff/restore.py --bundle /absolute/path/p13-deployment-2026-12-05.tar.gz
.conda/bin/python handoff/verify.py --models
```

The small project checkpoints/configurations are versioned at their frozen
paths. The external deployment bundle supplies the exact DCASE checkpoint,
clean pinned upstream source, PCM fixtures and existing firmware binaries.
It is **not a public release asset**: checkpoint/audio redistribution rights
need checking before wider distribution. Direct upstream acquisition and hashes
are documented in [the handoff guide](handoff/README.md). Raw datasets,
training buffers, inference caches, Conda environments and Docker images are
excluded from Git and from the deployment bundle.

```bash
# Hardware-free receiver and dependency-provenance tests:
.conda/bin/python -m unittest streaming_integration.tests streaming_integration.test_frozen streaming_integration.test_provenance -v
.conda/bin/python -m unittest discover -s tests -p 'test_*.py' -v
clang -Wall -Wextra -Werror -std=c11 -Ifirmware/app/src \
  streaming_integration/ring_test.c firmware/app/src/pcm_ring.c -o /tmp/p13-ring-test
/tmp/p13-ring-test

# Real audio models with simulated packet delivery; use a fresh output path:
.conda/bin/python -m streaming_integration.fixture_smoke --output "output/handoff-smoke-$(date +%Y%m%d-%H%M%S)"
.conda/bin/python -m streaming_integration.run --help
```

These checks do not require a Nano or evaluation audio. Physical operation,
verified-port flashing, finite-session reset, REFINE-disabled comparisons and
the optional evaluation workflow are described step by step in
[handoff/README.md](handoff/README.md).

## Repository map

| Path | Responsibility |
|---|---|
| `firmware/` | Frozen Zephyr replay/DSP/TFLM/PCM firmware and project Docker extension |
| `receiver/` | USB protocol, PCM utilities, original receiver and calibrated desktop replay |
| `streaming_integration/` | Actual-arrival receiver, frozen policies, diagnostics, fixture build/export and tests |
| `models/` | Existing compact models, quantization metadata and historical audio models |
| `learned_controller_v1/`, `learned_controller_v1_3/` | Original controller/environment and selected conservative fine-tuning implementation |
| Other `learned_controller_*`, `controller_overlooked/`, `refinement_verification/` | Preserved research implementations; no new development intended |
| `frozen_v13_evaluation/` | Separate sealed final V1.3 evaluation, three seeds and REFINE on/off |
| `final_evaluation/`, `public_controller_evaluation/`, `physical_results/` | Historical frozen comparisons, public adapter and physical audit tools |
| `scripts/`, `tests/`, `configs/` | Data acquisition, model loaders, evaluation, tests and settings |
| Selected `output/` files | Exact deployment checkpoints, seals, small configurations, audited summaries and plots only |
| `handoff/` | Installation helpers, dependency manifests, environment lock and verbatim final/historical reports |
| `docs/`, `results/`, `index.html` | Original project documentation, detector results and historical website |

Original reports are preserved verbatim, including historical status statements,
paths and conclusions. Start with the final reports above; the old website and
lower-level READMEs are historical snapshots. The previous root README is retained
in [handoff/history](handoff/history/README_before_final.md).

## Remaining limits

The physical scope ends at finite prerecorded sessions. Live microphone capture,
sustained/indefinite operation, full-prefix BiGRU growth, session boundaries,
budget resets and counter rollover remain future work. No frozen detector or
controller was changed to resolve these issues. Public evaluation and broader
hardware repetitions remain outstanding; physical action coverage alone does
not establish a detection-accuracy improvement.
