# Controller V2 results

December 4, 2026 · 2,000 ms deadline · 9,000-byte budget · training and validation only

**Completed:** frozen REPORT/WAIT backbone, all-position complete-rollout targets, correctness and smoke tests, V2-A regression, V2-B causal-continuation regression, a justified 190-input representation ablation, validation checkpoint/threshold selection, direct replay verification, overhead replay and preservation audits. No internal-test or public-evaluation rollout was performed.

**Main findings**

The frozen no-refinement backbone B scores **37.85%** timely boundary micro-F1 on all 137 validation recordings. Mean/p95 frame reporting delay is 792.3/1020.0 ms.

- **V2-A-seed2026:** 37.85% timely F1; difference versus B +0.00 [+0.00, +0.00] percentage points (interval includes zero); threshold `never`, 0/137 recordings request, 0 beneficial and 0 harmful requests by realized net return.
- **V2-B-seed2026:** 37.85% timely F1; difference versus B +0.00 [+0.00, +0.00] percentage points (interval includes zero); threshold `0.05`, 1/137 recordings request, 0 beneficial and 1 harmful requests by realized net return.

**Primary 61-input conclusion:** neither A nor B improves detection F1 over the identical selective-WAIT backbone. A abstains entirely. B’s single request is retained only by the exact mean-delay tie-break: about 0.00195 ms less mean frame delay, at a cost of 8,574 bytes and negative net return. This is not meaningful refinement success, and no retrieval quota was imposed.

**190-input finding:** the design-approved feature/time extension improves primary-seed A to **37.96%** and B to **38.04%**, versus backbone B’s **37.85%**. The respective gains are only +0.11 and +0.19 percentage points, with paired intervals [0.00, +0.25] and [−0.20, +0.69]. A makes 16 requests (3 positive-net); B makes 59 (4 positive-net). Both were repeated at the two predeclared seeds. This is weak, validation-only evidence of accuracy improvement, not an established improvement in the overall accuracy/latency/communication trade-off. Guarded no-PCM remains stronger at 38.56%.

These are development/selection results on validation, not independent generalization evidence. Bootstrap intervals are descriptive after checkpoint/threshold selection. A positive validation difference alone does not establish that refinement reliably helps unseen recordings.

**Frozen system and exact policy definition**

The primary specification is [Controller_V2_Design.md](Controller_V2_Design.md). Implementation is isolated in [learned_controller_v2](ECE-M202A-Project/learned_controller_v2/README.md). Existing V1 code, checkpoints/results, baseline controller, scorer, frozen CNNs/BiGRU, DSP and firmware remain unchanged.

B is the validation-selected V1 2,000 ms checkpoint with REFINE explicitly masked, including after a refinement changes the feature history. REPORT wins equal Q-values. The gate either executes REFINE now or executes B’s legal REPORT/WAIT choice. Each physical action finalizes one frame; after the single request, B handles every remaining frame.

The 4,096-sample PCM crop has 8,192 payload bytes before framing. Two such requests exceed 9,000 bytes; additionally the unchanged REFINE mask requires 9,000 bytes remaining. The single-request invariant is checked in generation and acceptance tests. There is no forced EOF retrieval.

Training rho remains **0.349909871699714**, loaded from the precise training-only 2,000 ms calibration. Full return is U_final − U_initial − 0.02 × summed additional frame delay/320 ms − 0.05 × charged bytes/9,000, with U = 2TP − rho(2TP+FP+FN). The g target is the complete refined-branch return minus complete no-refinement B return. Every branch uses the unchanged scorer and validates equality with accumulated V1 step rewards.

**Backbone establishment, including unmasked V1**

| Partition | B timely F1 | Unmasked V1 timely F1 | B / unmasked REFINE counts |
|---|---:|---:|---:|
| train | 36.69% | 36.69% | 0 / 0 |
| validation | 37.85% | 37.85% | 0 / 0 |

Both policies were rerun on training and validation; equivalence was not inferred from the previous internal-test action counts. No-refinement gate fallback and complete B replay match the stored B trajectory exactly.

**Target generation and integrated training diagnostic**

All 639 training and 137 validation recordings retain the original source-group split. The tables contain **91,695 training** and **19,580 validation** eligible candidate positions. There is one unique no-request B path per recording and one complete continuation for every eligible REFINE position. No candidate subsampling or uncomputed-zero approximation was used.

The initial 12-training/four-validation pilot required 52.6/22.5 seconds of generation. Full generation used four processes on disjoint recordings, reusable exact inference caches, shared snapshots within each recording, and atomic resumable shards. Training/validation tables and B targets are in separate directories.

The diagnostic reuses the pre-existing 96-source event-count-stratified training subset and evaluates every eligible frame along B. It does not use the old every-tenth-frame REPORT-path oracle. The full-training diagnostic is descriptive and uses training data only.

| Training subset | Candidates | Clips with positive net option | Positive / zero / negative candidates | B / net-oracle timely F1 | Boundary-only oracle F1 |
|---|---:|---:|---:|---:|---:|
| 12 pilot | 1,660 | 58.33% | 6.20% / 0.00% / 93.80% | 36.19% / 40.86% | 40.86% |
| 96 diagnostic | 13,770 | 64.58% | 8.92% / 0.00% / 91.08% | 32.87% / 39.90% | 39.97% |
| 639 full | 91,695 | 66.04% | 8.49% / 0.00% / 91.51% | 36.69% / 43.75% | 43.77% |

| Training diagnostic | Timely / ordinary F1 | Mean / p95 frame delay (ms) | PCM bytes |
|---|---:|---:|---:|
| 96-source, B | 32.87% / 32.87% | 789.7 / 1020.0 | 0 |
| 96-source, net oracle | 39.90% / 39.90% | 798.2 / 1020.0 | 530,487 |
| 96-source, boundary-only oracle | 39.97% / 39.97% | 798.8 / 1020.0 | 616,113 |
| full training, B | 36.69% / 36.69% | 791.2 / 1020.0 | 0 |
| full training, net oracle | 43.75% / 43.75% | 800.7 / 1020.0 | 3,610,541 |
| full training, boundary-only oracle | 43.77% / 43.77% | 800.6 / 1020.0 | 4,244,713 |

On the 96-source subset, net-oracle minus B timely F1 is +7.03 [+5.45, +8.63] percentage points. The oracle chooses the best complete net return per clip, retaining no-refinement when the gain is nonpositive. The separately labeled boundary-only oracle maximizes timely boundary utility with real timing still enforced. Neither selection globally optimizes pooled F1, and neither is deployable.

| Full-training quantity | Mean | p10 / median / p90 / p99 |
|---|---:|---:|
| Net marginal gain | -0.23554 | -0.66677 / -0.19550 / -0.02673 / 1.82925 |
| Raw boundary-utility gain | -0.02611 | -0.69982 / 0.00000 / 0.00000 / 2.00000 |
| Incremental delay cost | 0.16187 | 0.01071 / 0.13883 / 0.36326 / 0.51969 |
| Byte cost | 0.04755 | 0.04753 / 0.04753 / 0.04763 / 0.04763 |

Of 6,197 candidates with positive raw boundary gain, 32 become nonpositive after costs. Conversely, 1,616 candidates have positive net return without positive boundary gain because refinement can change later B choices and reduce delay costs. Thus positive net return and improved F1 are distinct diagnostics. 69,515 branches change at least one subsequent REPORT/WAIT decision.

Primary fitting gives each unique legal candidate equal weight, with naturally occurring negative cases retained and no positive oversampling. Candidate-count distributions and all cost components are saved; no duplicated V1 behavior histories enter this dataset.

**Supervised training and continuation targets**

V2-A uses 61→128→128→1 with ReLU and MSE on g_now. V2-B uses 61→128→128→2 and equal-output MSE on g_now and g_defer. Both use Adam 1e−4, batch 256, at most 30 epochs, and five stale validation-primary evaluations. The unchanged 61 features are the only inference input; no label, future horizon, branch outcome or large-CNN replacement feature enters the gate.

For B, the selected A seed-2026 gate is frozen as the causal continuation for every B training seed. A reverse scan finds its first selected position strictly after each candidate. g_defer is that branch’s realized g, or zero if it never requests. It is not the future oracle maximum. Saved next-candidate indices are checked against a forward causal-choice scan. **In this run A selects never, so all B defer targets are zero.** The implementation supports a requesting continuation, but the measured B run does not establish learned opportunity-cost control. Its aggregate two-output MSE also averages a nontrivial now target with a trivial zero defer target; do not directly interpret its smaller MSE as better benefit prediction than A.

The grid was frozen before results: 0, 0.02, 0.05, 0.10, 0.20, 0.40, and never. Pooled validation timely F1 selects checkpoint and threshold, then lower mean delay, fewer bytes and a more conservative threshold. Every epoch/grid result is retained. Seed 2026 remains primary; 2027/2028 repeat only configurations meeting the predeclared gain >=0.001 over B with at least one request. B repeats keep the same frozen A continuation to isolate B fitting variability.

| Run | Epochs / selected | Threshold | Validation timely F1 | Requests |
|---|---:|---:|---:|---:|
| V2-A-seed2026 | 6 / 1 | never | 37.85% | 0 |
| V2-B-seed2026 | 6 / 6 | 0.05 | 37.85% | 1 |

V2-A did not meet the predeclared promising-configuration repeat rule; only the primary seed was run.

V2-B did not meet the predeclared promising-configuration repeat rule; only the primary seed was run.

**Selected primary regressors and request quality**

| Gate | Train / validation MSE | Validation MAE | Positive precision / recall | Sign accuracy | Spearman |
|---|---:|---:|---:|---:|---:|
| A | 0.2984 / 0.2409 | 0.2619 | — / 0.0000 | 0.9037 | 0.2126 |
| B | 0.1478 / 0.1195 | 0.1281 | 0.0227 / 0.0005 | 0.9016 | 0.2388 |

Sign/rank statistics use predicted net gain for A and predicted now-minus-defer advantage for B, at zero, not the selected operating threshold. A high sign accuracy can merely reflect many negative targets. Calibration deciles and per-output errors are retained in the diagnostics.

| Gate | Positive / negative / neutral selected net returns | Clips with a positive option but no positive request | Total realized gain over B |
|---|---:|---:|---:|
| A | 0 / 0 / 0 | 100 / 100 | 0.0000 |
| B | 0 / 1 / 0 | 100 / 100 | -0.0452 |

Useful/harmful here refers to realized complete net return, not necessarily F1. Candidate rank and chosen frame positions are also saved. No reward ablation, extra policy-improvement iteration or forced-request rule was added.

**Justified representation ablation: 190 causal inputs**

The primary 61-input regressors fail to realize the substantial training headroom. A predicts no positive gains at its selected checkpoint, and its validation Spearman correlation is only about 0.21. This justified the design’s single predeclared input extension: the 128-D current dequantized compact feature plus current audio-frame start time divided by a fixed ten seconds. The original 61 features remain unchanged; appended compact values are standardized using training eligible candidates only, with epsilon 1e−6. No full-CNN feature, remaining recording duration or future label is supplied.

A and B keep exactly the same primary targets, including B’s frozen primary-A continuation and zero defer targets. Hidden widths, reward, sampling, optimizer, threshold grid and selection remain fixed. Thus this is an input comparison, not a silently changed continuation-policy iteration. The protocol was saved after inspecting primary results and before fitting the ablation. No byte-penalty sweep was justified: very few positive raw-utility opportunities were eliminated by the existing costs.

| Ablation | Epochs / selected | Threshold | Timely / ordinary F1 | Difference vs B, pp [95% interval] | PCM bytes / requests | Mean / p95 frame delay (ms) |
|---|---:|---:|---:|---:|---:|---:|
| V2-A-190-seed2026 | 12 / 7 | 0.1 | 37.96% / 37.96% | +0.11 [+0.00, +0.25] | 137,147 / 16 | 792.9 / 1020.0 |
| V2-A-190-seed2027 | 9 / 4 | 0 | 37.90% / 37.90% | +0.05 [-0.39, +0.44] | 582,446 / 68 | 797.4 / 1020.0 |
| V2-A-190-seed2028 | 12 / 7 | 0 | 38.03% / 38.03% | +0.18 [-0.22, +0.70] | 762,365 / 89 | 797.8 / 1020.0 |
| V2-B-190-seed2026 | 13 / 8 | 0 | 38.04% / 38.04% | +0.19 [-0.20, +0.69] | 505,505 / 59 | 795.5 / 1020.0 |
| V2-B-190-seed2027 | 9 / 4 | 0 | 38.23% / 38.23% | +0.38 [-0.05, +0.88] | 590,943 / 69 | 797.7 / 1020.0 |
| V2-B-190-seed2028 | 11 / 11 | 0.1 | 37.91% / 37.91% | +0.06 [+0.00, +0.18] | 154,275 / 18 | 793.3 / 1020.0 |

190-input A, primary seed: validation MSE 0.2339, Spearman 0.3796, 3 positive-net and 13 negative-net requests.
Across 3 seeds, validation F1 mean 37.96%, population standard deviation 0.05 percentage points, range 37.90%–38.03%. Seed 2026 remains the primary result.

190-input B, primary seed: validation MSE 0.1180, Spearman 0.3744, 4 positive-net and 55 negative-net requests.
Across 3 seeds, validation F1 mean 38.06%, population standard deviation 0.13 percentage points, range 37.91%–38.23%. Seed 2026 remains the primary result.

Every selected 190-input checkpoint also passed lookup-versus-full-validation replay. Separate observation/feature-assembly/selection overhead replays, scaler provenance, all thresholds and all checkpoints are saved in the ablation directory. This additional validation experiment is exploratory and does not change the preserved 61-input results.

For primary seed 2026, 190-input A has total realized net gain +0.223 over all 137 clips, while 190-input B has −3.241 despite its higher F1. The seed-repeat runs also illustrate substantial variation in request counts. Threshold selection follows the specified F1-first rule, so it need not maximize aggregate reward. The richer input raises rank correlation to about 0.37–0.38, but useful requests remain rare among those selected. Because compact features and elapsed time were added together, this run does not isolate their individual contributions.

**Validation comparisons: all recordings, unchanged deadline and cap**

| Policy | Timely / ordinary F1 | Timely TP / FP / FN | Mean / p95 frame delay (ms) | PCM bytes | Requesting clips | REPORT / WAIT / REFINE |
|---|---:|---:|---:|---:|---:|---:|
| report | 35.78% / 35.78% | 344 / 848 / 387 | 700.4 / 828.0 | 0 | 0.00% | 19580 / 0 / 0 |
| lookahead-one-batch | 36.51% / 36.51% | 305 / 635 / 426 | 1008.8 / 1148.0 | 0 | 0.00% | 15801 / 3779 / 0 |
| uncertainty-refine | 36.13% / 36.13% | 345 / 834 / 386 | 755.2 / 889.7 | 1,119,302 | 95.62% | 19449 / 0 / 131 |
| adaptive-no-pcm | 38.11% / 38.61% | 306 / 569 / 425 | 835.9 / 1404.0 | 0 | 0.00% | 18282 / 1298 / 0 |
| adaptive | 38.11% / 38.61% | 306 / 569 / 425 | 836.3 / 1404.0 | 25,722 | 2.19% | 18279 / 1298 / 3 |
| guarded-no-pcm | 38.56% / 38.56% | 310 / 567 / 421 | 821.9 / 1340.0 | 0 | 0.00% | 18315 / 1265 / 0 |
| backbone | 37.85% / 37.85% | 338 / 717 / 393 | 792.3 / 1020.0 | 0 | 0.00% | 17544 / 2036 / 0 |
| original-v1 | 37.85% / 37.85% | 338 / 717 / 393 | 792.3 / 1020.0 | 0 | 0.00% | 17544 / 2036 / 0 |
| backbone-uncertainty | 37.80% / 37.80% | 337 / 715 / 394 | 819.9 / 1017.7 | 1,128,046 | 96.35% | 17843 / 1605 / 132 |
| V2-A-seed2026 | 37.85% / 37.85% | 338 / 717 / 393 | 792.3 / 1020.0 | 0 | 0.00% | 17544 / 2036 / 0 |
| V2-B-seed2026 | 37.85% / 37.85% | 338 / 717 / 393 | 792.3 / 1020.0 | 8,574 | 0.73% | 17545 / 2034 / 1 |

Legacy policies retain the original replay runner and its packet-consumption behavior. B, V2, unmasked V1 and B+uncertainty use the unchanged V1 environment’s arrival draining. The direct incremental B-to-V2 comparison shares identical mechanics. B+uncertainty uses the predeclared legal REFINE plus minimum absolute hysteresis margin <0.15 rule, otherwise B. Legacy WAIT also increments its raw REPORT counter; the table normalizes to exclusive frame-finalizing actions.

| Primary gate | Versus B, timely F1 difference [95% interval], pp | Versus REPORT | Versus guarded no-PCM |
|---|---:|---:|---:|
| V2-A-seed2026 | +0.00 [+0.00, +0.00] | +2.07 [+1.04, +3.20] | -0.71 [-2.68, +1.53] |
| V2-B-seed2026 | +0.00 [+0.00, +0.00] | +2.07 [+1.04, +3.20] | -0.71 [-2.68, +1.53] |

Separate, predeclared matched-environment checks use the existing baseline policy function in the V1 environment; no legal-action fallback or controller change was introduced. These are additional comparators and do not replace the legacy rows or change learned checkpoint selection.

| Matched policy | Timely / ordinary F1 | Mean / p95 frame delay (ms) | Change from legacy same policy, timely pp |
|---|---:|---:|---:|
| report | 35.78% / 35.78% | 700.4 / 828.0 | +0.00 [+0.00, +0.00] |
| guarded-no-pcm | 38.56% / 38.56% | 821.9 / 1340.0 | +0.00 [+0.00, +0.00] |

V2-A-seed2026 versus matched guarded no-PCM: -0.71 [-2.68, +1.53] percentage points.

V2-B-seed2026 versus matched guarded no-PCM: -0.71 [-2.68, +1.53] percentage points.

Intervals use 2,000 paired source-group bootstrap draws with seed 2026. These validation comparisons are exploratory, selected on the same partition, and not multiplicity-adjusted. Ordinary-F1 intervals, nominal late-frame counts/rates, boundary matches lost to deadlines and invalid-request counts are saved in JSON/CSV. PCM metrics include protocol framing and exclude the identical fixed feature stream; wire and budget-accounted bytes coincide.

![Validation trade-off](ECE-M202A-Project/output/controller_v2/validation_tradeoff.png)

![Regression training](ECE-M202A-Project/output/controller_v2/regression_training.png)

![Paired validation differences](ECE-M202A-Project/output/controller_v2/validation_paired_differences.png)

**Direct replay, overhead and correctness**

| Policy | Observation + selection mean / p95 (ms) | Nominal / overhead timely F1 | Overhead mean frame delay (ms) |
|---|---:|---:|---:|
| backbone | 0.0282 / 0.0297 | 37.85% / 37.85% | 792.4 |
| V2-A-seed2026 | 0.0284 / 0.0300 | 37.85% / 37.85% | 792.4 |
| V2-B-seed2026 | 0.0437 / 0.0470 | 37.85% / 37.85% | 792.4 |
| V2-A-190-seed2026 | 0.0491 / 0.0540 | 37.96% / 37.96% | 793.1 |
| V2-A-190-seed2027 | 0.0468 / 0.0559 | 37.90% / 37.90% | 797.5 |
| V2-A-190-seed2028 | 0.0453 / 0.0533 | 38.03% / 38.03% | 798.0 |
| V2-B-190-seed2026 | 0.0478 / 0.0539 | 38.04% / 38.04% | 795.7 |
| V2-B-190-seed2027 | 0.0458 / 0.0536 | 38.23% / 38.23% | 797.9 |
| V2-B-190-seed2028 | 0.0496 / 0.0545 | 37.91% / 37.91% | 793.5 |

Each selected checkpoint was replayed through the full environment on all 137 validation recordings and checked against its lookup outcomes. Observation assembly plus gate/backbone selection time was measured on that replay; a separate replay charges the fixed validation p95 cost per decision. This does not model long-tail OS/USB jitter or new hardware measurements.

Acceptance tests cover first/last candidates, masks and expiry, budget exhaustion, no eligible candidates, never fallback, ties, EOF, snapshots, labels and unreceived audio/features not affecting inputs, strict-later continuation targets, and branches changing future B decisions. Every generated branch checks chronology, exact timely counts, raw byte accounting and complete-return/step-reward equality. The only smoke adjustment was a 1e−9 ms MAE comparison tolerance after an observed ~1.4e−14 ms cross-process summation-order difference; counts, F1, events and actions remain exact.

The final audit verified 111,275 saved candidate outcomes, causal defer targets, source separation, hashes and selected settings. Previous V1 and sweep artifacts passed the preservation audit.

**Limits and interpretation**

- Refinement headroom is conditional on B and deterministic replay, with at most one request. It does not describe an unrestricted joint REPORT/WAIT/REFINE policy.
- A models refinement versus never retrieving. B models it against a particular frozen causal continuation, not an optimal future value. In-sample A predictions on training sources may influence B targets; no out-of-fold ablation was run.
- MSE, sign accuracy and positive oracle headroom do not ensure a better deployed gate. The complete-recording validation metrics and request-quality diagnostics are the relevant measured evidence.
- Validation has been used for checkpoint/threshold selection and earlier project decisions. Prior internal-test results influenced this research direction, but those recordings were not reopened for V2 development. Public evaluation remains reserved; pretrained-model source exposure is still a separate caveat.
- Calibration, persistent contention, finite recording coverage, ring-buffer rules and ordered EOF are inherited assumptions. No physical Nano was connected and no timing model was retuned.

**Artifacts and reproduction**

- [Complete experiment index](ECE-M202A-Project/output/controller_v2/experiment_index.json), [frozen protocol](ECE-M202A-Project/output/controller_v2/protocol.json), [source hashes](ECE-M202A-Project/output/controller_v2/implementation_hashes.json), [primary-stage checkpoints/thresholds](ECE-M202A-Project/output/controller_v2/selected_settings.json), [seed-repeat decisions](ECE-M202A-Project/output/controller_v2/repeat_seed_decisions.json).
- [96-source headroom](ECE-M202A-Project/output/controller_v2/training_headroom_96.json), [full-training diagnostic](ECE-M202A-Project/output/controller_v2/training_headroom_full.json), [all validation comparisons/intervals](ECE-M202A-Project/output/controller_v2/validation_comparison.json), [metrics CSV](ECE-M202A-Project/output/controller_v2/validation_metrics.csv), [separate matched-environment baselines](ECE-M202A-Project/output/controller_v2/validation_matched_comparison.json).
- [Pipeline log](ECE-M202A-Project/output/controller_v2/pipeline.log), [acceptance checks](ECE-M202A-Project/output/controller_v2/acceptance_checks.json), [final data/target audit](ECE-M202A-Project/output/controller_v2/final_artifact_audit.json), [preservation audit](ECE-M202A-Project/output/controller_v2/preservation_audit.json).
- Tables: `output/controller_v2/tables/{train,validation}`; continuation labels: `targets_B/{train,validation}`; per-worker generation logs: `generation/`.
- 190-input ablation: [declared rationale/protocol](ECE-M202A-Project/output/controller_v2/ablations/input190/protocol.json), [metrics/intervals/overhead](ECE-M202A-Project/output/controller_v2/ablations/input190/comparison.json), [checkpoints/thresholds](ECE-M202A-Project/output/controller_v2/ablations/input190/selected_settings.json), [training-only scaler provenance](ECE-M202A-Project/output/controller_v2/ablations/input190/scaler_provenance.json), [independent input/scaler audit](ECE-M202A-Project/output/controller_v2/ablations/input190/final_artifact_audit.json).
- **V2-A-seed2026:** [selected checkpoint](ECE-M202A-Project/output/controller_v2/A/2026/best.pt), [last/optimizer checkpoint](ECE-M202A-Project/output/controller_v2/A/2026/last.pt), [all epoch/threshold evaluations](ECE-M202A-Project/output/controller_v2/A/2026/training.jsonl), [validation regression/requests](ECE-M202A-Project/output/controller_v2/A/2026/selected_diagnostics.json), [direct replay](ECE-M202A-Project/output/controller_v2/A/2026/validation_direct.json), [overhead replay](ECE-M202A-Project/output/controller_v2/A/2026/validation_overhead.json).
- **V2-B-seed2026:** [selected checkpoint](ECE-M202A-Project/output/controller_v2/B/2026/best.pt), [last/optimizer checkpoint](ECE-M202A-Project/output/controller_v2/B/2026/last.pt), [all epoch/threshold evaluations](ECE-M202A-Project/output/controller_v2/B/2026/training.jsonl), [validation regression/requests](ECE-M202A-Project/output/controller_v2/B/2026/selected_diagnostics.json), [direct replay](ECE-M202A-Project/output/controller_v2/B/2026/validation_direct.json), [overhead replay](ECE-M202A-Project/output/controller_v2/B/2026/validation_overhead.json).

```bash
cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project
export MPLCONFIGDIR="$PWD/cache/matplotlib"
./.conda/bin/python -u -m learned_controller_v2.run --stage all --workers 4
./.conda/bin/python scripts/audit_controller_v2.py
./.conda/bin/python scripts/validate_controller_v2_matched.py
./.conda/bin/python scripts/controller_v2_input_ablation.py
./.conda/bin/python scripts/audit_controller_v2_input_ablation.py
./.conda/bin/python scripts/report_controller_v2.py
```

Completed stages are reused. All requested configurations, full targets, checkpoints, logs and comparative results are retained. No existing model, DSP, firmware or baseline/controller implementation was modified. No commit or push was performed.
