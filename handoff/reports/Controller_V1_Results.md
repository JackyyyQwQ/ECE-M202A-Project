# Controller V1 results

December 4, 2026 · `feasibility-checkpoint` · frozen baseline commit `1cf5eaecb47aed4e5705b3ee1d4396b6c5926417`

**Implemented and executed both deadline experiments:** acceptance tests, deadline-aware headroom diagnostics, offline experiences, smoke/full Double DQN training, validation checkpoint selection, and frozen internal-test evaluation. The prepared environment, datasets, and audio models were reused. Only the new controller weights were trained.

**Main finding**

- **1200 ms:** learned timely F1 37.40%, REPORT 38.03%; difference -0.63 percentage points, 95% interval [-2.15, +0.69]. V1 did not establish an improvement over REPORT.
- **1000 ms:** learned timely F1 35.48%, REPORT 35.68%; difference -0.20 percentage points, 95% interval [-0.69, +0.20]. V1 did not establish an improvement over REPORT.

**Specification and implementation**

The primary specification is [Controller_V1_Design.md](Controller_V1_Design.md). New code is isolated in [learned_controller_v1](ECE-M202A-Project/learned_controller_v1/README.md): `core.py` (environment, 61-vector, masks, reward), `data.py` (splits/provenance/frozen caches), `experience.py` (branching and headroom), `train.py` (Double DQN), `evaluate.py` (rollouts/metrics/bootstrap), `tests.py`, and `run.py`. Existing controller, replay, scorer, DSP, firmware, Model 1 and Model 2 files remain unchanged.

The observation uses the specified 50 prediction features, six timing/queue features, and five resource/availability features, in float32 with no fitted scaler. Masks are separate: REPORT always, WAIT with >=335 ms slack and no observed EOF, REFINE with >=125 ms slack plus valid PCM and the 9,000-byte eligibility/accounting checks. Each action finalizes one frame; snapshots preserve reports, hysteresis, timing, budget and refined history.

Reward uses fixed full-recording eligible references and the original timely matching: incremental U = 2TP − rho(2TP+FP+FN), minus 0.02 × additional frame delay/320 and 0.05 × newly charged PCM bytes/9000. Each deadline’s rho is pooled immediate-REPORT timely F1 on training data only. Raw count changes and cost components are saved. Complete behavior rollouts assert telescoping to the final scorer result.

The network is 61→128→128→3 with ReLU and unconstrained Q outputs (24,835 parameters). Training follows the agreed Adam 1e−4, batch 256, Huber beta=1, gamma=1, Polyak tau=0.003, maximum 30 epochs, five stale primary-metric evaluations, and seed 2026. Nonterminal targets select legal actions with the online network and evaluate them with the target network; terminal targets equal reward. Validation timely F1 selects checkpoints, with delay and bytes as tie-breakers.

**Data and leakage controls**

The existing 915 real recordings yielded 639 training, 137 validation and 138 internal-test recordings after source-video grouping and public-source exclusion. The excluded source is `L3SIlxdLGxI`. Seed 2026, names, source IDs, audio/annotation hashes and exclusions are saved in [the split manifest](ECE-M202A-Project/output/controller_v1/splits.json). Both deadlines use exactly these partitions. Neither synthetic audio nor public evaluation audio was used.

All frames, PCM crops, counterfactual branches and trajectories stay with their source group. Test settings/checkpoint hashes were frozen before the test rollouts. Historical use of the real validation corpus for project decisions remains a limitation: this is an internal held-out evaluation, not an untouched external benchmark. Pretrained-model exposure is a separate caveat.

**Correctness and implementation reconciliations**

- [Acceptance checks](ECE-M202A-Project/output/controller_v1/acceptance_checks.json) passed: legacy equivalence on three recordings × six policies × two deadlines, observations/masks, first/last states, future-data/label perturbations, expiry/budget, snapshot restoration, refined histories, reward telescoping, masked DDQN targets and source separation.
- [Additional checks](ECE-M202A-Project/output/controller_v1/additional_checks.json) compared 159 complete prefix probability arrays with the original runner, with zero maximum difference, and tested the intended V1/legacy arrival-draining difference.
- [The original 25-recording baseline rerun](ECE-M202A-Project/output/controller_v1/legacy_preservation.json) preserved counts, F1, timing, actions, bytes and intervals exactly. MAE-only floating summation differences were <=2.85e−14 ms.
- V1 drains already-arrived packets at decision boundaries and after optional work; legacy baseline runs still call the original runner. Head computation is charged once per received batch, and original retrieval/contention costs remain intact.
- EOF is modeled as the ordered STREAM_END marker immediately following the final feature packet. Only receipt exposes it to the policy. Exact marker transport timing is not calibrated; no clip-length input or free terminal offset is supplied.
- PCM-lifetime feature 57 uses a conservative continuous-capture expiry estimate with the existing 100 ms cushion. Availability/masking still use the exact original finite-buffer check. Application-budget and reported wire bytes are identical here (payload plus protocol framing).
- The initial seven-behavior smoke audit showed sparse REFINE successor support. Before full training or any test evaluation, generation was expanded to thirteen behaviors: REPORT, adaptive, guarded adaptive, random, and targeted REFINE at/after frames 0, 10, 30, 50, 70, 90, 100, 120, 140. [The adjustment](ECE-M202A-Project/output/controller_v1/coverage_adjustment.json) and initial artifacts are retained. Network, rewards and training hyperparameters were not changed.
- An initial acceptance assertion used exact equality for a float32 queue fraction; it was corrected to a numerical tolerance. This was a test precision fix, not a controller change.

**Headroom, experiences and training**

The privileged diagnostic uses eight training recordings and searches one legal WAIT or REFINE at every tenth frame of a REPORT trajectory, followed by REPORT; it includes skipping the action. It charges actual modeled deadlines, retrieval time, contention and bytes. Per-recording labeled outcomes choose candidates; this is a restricted diagnostic, not an optimal policy or a deployable controller.

| Deadline | Training rho | Diagnostic REPORT F1 | Diagnostic oracle F1 | Full transitions | Epochs / selected epoch | Best validation F1 |
|---|---:|---:|---:|---:|---:|---:|
| 1200 ms | 0.347577 | 34.78% | 38.81% | 2,713,404 | 6 / 1 | 36.82% |
| 1000 ms | 0.326795 | 31.88% | 33.80% | 2,046,730 | 12 / 7 | 33.00% |

Each smoke experiment used 12 training and four validation recordings for two epochs and passed before full training. Full training used all 639 training recordings and evaluated all 137 validation recordings after every epoch. Losses and Q/target magnitudes were checked for finiteness; full logs and optimizer/target-network checkpoints are retained.

| Deadline | REPORT / WAIT / REFINE transitions | Exact nonterminal successor support: REPORT / WAIT / REFINE | Optimizer + validation loop | Max observed absolute Q |
|---|---:|---:|---:|---:|
| 1200 ms | 1,192,035 / 978,939 / 542,430 | 98.41% / 22.91% / 8.01% | 55.7 s | 5.493 |
| 1000 ms | 1,192,035 / 326,650 / 528,045 | 99.87% / 61.73% / 9.49% | 82.3 s | 10.629 |

Loop runtimes exclude loading the offline buffer and generating experiences; frozen-inference caching makes the second deadline substantially faster to prepare. Exact-history coverage is still incomplete. All legal alternatives were sampled at visited states, but many counterfactual successors are not themselves visited decision states. Targeted continuations improve diversity without proving exhaustive support. Offline value extrapolation and the partially observed 61-vector remain limitations.

Training reward diagnostics are available in the per-recording experience JSON sidecars and each `training_reward_summary.json`. Training losses, Q/target ranges and full validation summaries are in each `training/training.jsonl`. No reward or test metric was used to override the specified validation selection.

| Deadline | First → last epoch TD loss | Mean training episode return: REPORT / adaptive / random |
|---|---:|---:|
| 1200 ms | 0.02571 → 0.04963 | 1.969 / 0.704 / -0.712 |
| 1000 ms | 0.02101 → 0.04379 | 1.851 / 0.602 / 0.305 |

Finite Q-values alone do not demonstrate convergence. Rising TD loss or an early validation peak can reflect moving bootstrap targets, incomplete support and objective/observation limitations; these runs do not isolate the cause. The configured early stopping and validation checkpoint selection were retained without a test-driven hyperparameter change. Returns include the policy-independent initial-utility subtraction and should not be equated with F1 or compared directly across different rho values.

![Validation learning curves](ECE-M202A-Project/output/controller_v1/validation_curves.png)

**Held-out results (138 recordings)**

F1 values below are pooled boundary metrics. TP/FP/FN refers to timely matching. Delay statistics pool all frame reports. Bytes are total additional PCM application/wire traffic across the test recordings, not all system traffic. `Lost TP` means ordinary-boundary TP minus timely-boundary TP; it is distinct from nominal late-frame count.

**Deadline: 1200 ms**

| Policy | Timely F1 | Boundary F1 | Timely TP/FP/FN | Mean / p95 delay (ms) | PCM bytes | Late frames | Lost TP |
|---|---:|---:|---:|---:|---:|---:|---:|
| report | 38.03% | 38.40% | 405/838/482 | 700.4 / 828.0 | 0 | 0 | 4 |
| lookahead-one-batch | 30.06% | 37.61% | 279/690/608 | 1008.9 / 1148.0 | 0 | 0 | 70 |
| uncertainty-refine | 37.99% | 38.65% | 401/823/486 | 755.2 / 889.7 | 1,162,268 | 0 | 7 |
| adaptive-no-pcm | 31.98% | 37.90% | 292/647/595 | 764.6 / 1084.0 | 0 | 0 | 54 |
| adaptive | 31.19% | 38.32% | 293/699/594 | 787.1 / 1081.7 | 966,607 | 0 | 67 |
| guarded-no-pcm | 37.45% | 37.94% | 379/758/508 | 718.5 / 892.0 | 0 | 0 | 5 |
| learned | 37.40% | 38.08% | 386/791/501 | 821.5 / 1020.0 | 341,820 | 0 | 7 |
| learned-overhead | 37.40% | 38.08% | 386/791/501 | 821.5 / 1020.0 | 341,820 | 0 | 7 |

**Deadline: 1000 ms**

| Policy | Timely F1 | Boundary F1 | Timely TP/FP/FN | Mean / p95 delay (ms) | PCM bytes | Late frames | Lost TP |
|---|---:|---:|---:|---:|---:|---:|---:|
| report | 35.68% | 38.40% | 380/863/507 | 700.4 / 828.0 | 0 | 0 | 29 |
| lookahead-one-batch | 10.67% | 37.61% | 99/870/788 | 1008.9 / 1148.0 | 0 | 11,523 | 250 |
| uncertainty-refine | 32.02% | 38.65% | 338/886/549 | 755.2 / 889.7 | 1,162,268 | 0 | 70 |
| adaptive-no-pcm | 31.52% | 37.94% | 319/818/568 | 718.5 / 892.0 | 0 | 0 | 65 |
| adaptive | 29.33% | 38.66% | 302/870/585 | 761.7 / 889.7 | 1,136,846 | 0 | 96 |
| guarded-no-pcm | 35.68% | 38.40% | 380/863/507 | 700.4 / 828.0 | 0 | 0 | 29 |
| learned | 35.48% | 38.32% | 375/852/512 | 717.5 / 892.0 | 0 | 0 | 30 |
| learned-overhead | 35.48% | 38.32% | 375/852/512 | 717.6 / 892.0 | 0 | 0 | 30 |

Paired bootstrap intervals use 2,000 source-group resamples, seed 2026, pooling counts within each resample. Differences are percentage points; the complete files also include ordinary-boundary intervals.

| Deadline | Learned − REPORT, 95% interval | Learned − guarded no-PCM, 95% interval | Learned actions REPORT / WAIT / REFINE | Invalid requests | NN selection mean / p95 (ms) |
|---|---:|---:|---:|---:|---:|
| 1200 ms | -0.63 [-2.15, +0.69] | -0.05 [-1.33, +1.27] | 16799 / 3056 / 40 | 0 | 0.0238 / 0.0283 |
| 1000 ms | -0.20 [-0.69, +0.20] | -0.20 [-0.69, +0.20] | 19103 / 792 / 0 | 0 | 0.0227 / 0.0262 |

The `learned` rows use unchanged modeled timing without charging NN selection. `learned-overhead` charges a fixed per-frame selection cost calibrated from the selected checkpoint’s **validation p95**, frozen before test. It does not alter legacy baselines. These measured CPU selection times exclude observation assembly and frozen inference. All invalid-request counts and nominal late rates, ordinary TP/FP/FN, action counts and per-recording outputs are saved in evaluation JSONs.

**Artifacts and reproducibility**

- [Frozen configuration](ECE-M202A-Project/output/controller_v1/config.json), [split manifest](ECE-M202A-Project/output/controller_v1/splits.json), [model/DSP/timing provenance](ECE-M202A-Project/output/controller_v1/provenance.json), [code hashes](ECE-M202A-Project/output/controller_v1/implementation_hashes.json), and [runtime versions](ECE-M202A-Project/output/controller_v1/environment.json).
- [Execution log](ECE-M202A-Project/output/controller_v1/pipeline_full.log); [acceptance results](ECE-M202A-Project/output/controller_v1/acceptance_checks.json); [baseline preservation](ECE-M202A-Project/output/controller_v1/legacy_preservation.json); [final artifact/reward audit](ECE-M202A-Project/output/controller_v1/final_artifact_audit.json).
- **1200 ms:** [headroom](ECE-M202A-Project/output/controller_v1/1200/headroom.json), [experience metadata](ECE-M202A-Project/output/controller_v1/1200/experiences/metadata.json), [coverage](ECE-M202A-Project/output/controller_v1/1200/experiences/summary.json), [training log](ECE-M202A-Project/output/controller_v1/1200/training/training.jsonl), [selected checkpoint](ECE-M202A-Project/output/controller_v1/1200/training/best.pt), [last checkpoint](ECE-M202A-Project/output/controller_v1/1200/training/last.pt), [pre-test freeze](ECE-M202A-Project/output/controller_v1/1200/test_freeze.json), [comparison/intervals](ECE-M202A-Project/output/controller_v1/1200/comparison.json), [CSV](ECE-M202A-Project/output/controller_v1/1200/comparison.csv).
- **1000 ms:** [headroom](ECE-M202A-Project/output/controller_v1/1000/headroom.json), [experience metadata](ECE-M202A-Project/output/controller_v1/1000/experiences/metadata.json), [coverage](ECE-M202A-Project/output/controller_v1/1000/experiences/summary.json), [training log](ECE-M202A-Project/output/controller_v1/1000/training/training.jsonl), [selected checkpoint](ECE-M202A-Project/output/controller_v1/1000/training/best.pt), [last checkpoint](ECE-M202A-Project/output/controller_v1/1000/training/last.pt), [pre-test freeze](ECE-M202A-Project/output/controller_v1/1000/test_freeze.json), [comparison/intervals](ECE-M202A-Project/output/controller_v1/1000/comparison.json), [CSV](ECE-M202A-Project/output/controller_v1/1000/comparison.csv).

Per-recording compressed transition shards and behavior-return sidecars are in `output/controller_v1/{1200,1000}/experiences/`. Separate test baseline, learned and overhead JSONs contain complete recording lists, emitted boundaries, requests and frame delays. Frozen inference caches are in `cache/controller_v1/`; their trusted-local pickle format is documented in the package README. No validation/test experiences entered the training buffer.

```bash
cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project
export MPLCONFIGDIR="$PWD/cache/matplotlib"
./.conda/bin/python -u -m learned_controller_v1.run --stage all --deadlines 1200 1000
./.conda/bin/python output/controller_v1/create_results_report.py
```

Completed stages are reused. To rerun an experiment from scratch, use a separate artifact destination/checkouts or preserve the existing run before clearing its generated artifacts; do not silently mix configurations. The initial seven-behavior smoke and partial pre-expansion generation remain under `initial_coverage_run`.

**Remaining limitations**

- This is one random seed and an internal split of historically reused development audio, not external validation or evidence across training seeds.
- The restricted oracle shows local opportunities, not that this observation/reward/MLP or offline buffer can reliably exploit them. Neither the F1 surrogate nor gamma=1 guarantees stable or optimal value learning.
- Exact successor support remains sparse, especially after REFINE; generated-data volume is not independent audio diversity. This is a primary concern for offline DDQN optimism and generalization.
- Timing is deterministic and calibrated from short hardware fixtures. The persistent contention penalty, per-recording resets, finite PCM/coverage and ordered EOF approximation limit realism. The actual Nano was not used.
- The ordinary and timely matchers can assign different pairs. Zero nominal late frames does not guarantee timely detection; the report keeps those metrics separate.
- NN overhead is measured, with a validation-calibrated sensitivity replay, but sustained runtime, observation assembly, transport jitter/loss and hardware deployment remain unvalidated.
- ALERT source was not available locally; this is an independent implementation of the agreed ALERT-inspired design, not a reproduction of official code.

No existing audio models, controller/scorer logic, DSP, firmware, committed baseline results or sibling project resources were modified. No public evaluation audio was downloaded. No commit or push was performed. The pre-existing untracked `answers.txt` was preserved.
