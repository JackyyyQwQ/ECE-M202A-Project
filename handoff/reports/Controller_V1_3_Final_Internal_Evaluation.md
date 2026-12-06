# Frozen V1.3 final internal-test evaluation

Primary controller: **V1.3 Round 1, seed 2026, full-training epoch 1**. All three frozen fine-tuning seeds are reported. No retraining, threshold change, checkpoint reselection or controller redesign occurred.

Protocol SHA-256: `fafec6d28e11f042554955423df78c255188206686346bae99fdd3677952a227`. Sealed at `2026-12-05T22:15:24.363616+00:00` after development-only correctness checks and before protected-population access at `2026-12-05T22:15:44.929650+00:00`.

This is hardware-calibrated desktop evaluation. It is separate from the completed physical prerecorded Nano demonstration; none of the figures below are direct board measurements. Live microphone acquisition and indefinite continuous operation remain future work.

**Main finding:** selected seed 2026 reaches **40.287% timely boundary F1**, versus **39.839%** for original V1. The paired gain is **+0.448 percentage points [−0.245, +1.179]**, which does not establish statistically significant superiority. Mean/p95 reporting delay is **821.99/1,081.70 ms**, within the proposed limits, with zero frame deadline misses. The controller requests on **65/138 recordings (47.1%)**, adding **555,525 PCM protocol bytes**, or about **4,025.5 bytes per recording**.

**REFINE itself has no demonstrated aggregate accuracy benefit here.** The same seed with REFINE disabled scores **40.306%**; the enabled-minus-disabled difference is **−0.019 percentage points [−0.483, +0.473]**, while enabled operation adds **18.62 ms** mean delay. Of 65 requests, eight have positive marginal pooled timely-F1 effect, thirteen negative and forty-four neutral. This indicates that the numerical improvement over original V1 is largely retained in V1.3's changed REPORT/WAIT decisions; it should not be attributed to raw-audio replacement. The separate physical demonstration establishes adaptive acquisition and correct execution, not general accuracy benefit.

All three frozen enabled seeds meet the proposed latency limits. Their mean timely F1 is **40.225% ± 0.107 percentage points** (sample SD); the family mean enabled-minus-disabled effect is **−0.026 percentage points [−0.488, +0.467]**. No seed or mode is reselected from these results. The user-selected deployed controller remains seed 2026, REFINE enabled, with these limitations preserved.

The official public evaluation is still blocked by DNS/download access in this environment. [Controller_V1_3_Public_Evaluation_Status.md](Controller_V1_3_Public_Evaluation_Status.md) records the failure and exact Terminal commands for the already sealed evaluation. The [final physical report](PHYSICAL_TEST_RESULTS_FINAL.md) preserves the successful autonomous hardware demonstration and the earlier failed run separately from these accuracy results.

## Method and frozen identities

The single V1.3 network is 61→128→128→3 with the original scaling, ReLU layers, legal masked argmax and REPORT/WAIT/REFINE tie order. All three checkpoints strictly load the frozen `online` network. The selected epoch-1 checkpoints, V1/V5/V6 weights/scalers, baseline thresholds and exact source identities are in the sealed protocol.

The unchanged calibrated replay uses a 2,000 ms reporting deadline, 9,000-byte optional PCM cap, one 4,096-sample request, alpha=1 replacement, ordered immutable reporting, first arrival 1,146 ms, batch period 320 ms, next-batch contention 61.704 ms, refinement 105.421 ms, and first/later head costs 14/2 ms. Fixed WAIT remains the original next-batch policy. Guarded no-PCM retains its 200 ms guard; uncertainty retains 0.15. V5 thresholds remain 0.001; V6-3 retains the original seed-specific 25%-validation-traffic thresholds.

Primary accuracy is pooled timely boundary F1; ordinary boundary F1 uses the same one-to-one class/boundary matching without timeliness. Onset collar is 200 ms; offset collar is max(200 ms, 20% of reference duration). Supplementary event micro/macro F1 requires both collars, clips references to observed coverage and closes active predictions offline only. This closure creates no online boundary. Delay is frame finalization minus frame end; late frames and boundary matches lost to the deadline are distinct.

Confidence intervals use 2,000 paired source-video-group bootstrap draws, seed 2026, with identical draws across policies. Counts are pooled before F1 and weighted frame distributions before latency quantiles. All three fine-tuning seeds share the original V1 initialization; their SD is fine-tuning variability, not independent original DDQN training. Family results average per-seed metrics, not predictions.

The proposed 850 ms mean / 1,400 ms p95 limits are reported alongside unconstrained performance. They are not new action thresholds. Test request rates are allowed to differ from validation; no traffic recalibration or favorable-seed selection is performed.

The existing internal partition has 138 recordings/source groups. It was previously used in V1, the deadline sweep and the historical final evaluation; it is not a historically untouched confirmatory benchmark. Historical comparator traces were copied with SHA-256 provenance after frozen-protocol and development equivalence checks. They were independently rescored, not silently substituted with different mechanics.

New execution comprises 1,242 V1.3 recording-policy rollouts (three seeds × enabled, disabled and fixed-overhead sensitivity × 138). The 4,140 historical comparator rollouts remain unchanged and are reused explicitly. All 5,382 complete recording-policy results are recounted in the acceptance audit.

## all138: 138 recordings, 138 source groups

| Policy | Timely F1 % | Ordinary F1 % | Event micro / macro % | Mean / p95 / max ms | Meets 850/1400 |
|---|---:|---:|---:|---:|---|
| REPORT | 38.404 | 38.404 | 29.136 / 13.407 | 700.42 / 828.00 / 840.00 | yes |
| Fixed-WAIT | 37.608 | 37.608 | 27.273 / 14.103 | 1008.90 / 1148.00 / 1148.00 | no |
| Guarded-no-PCM | 37.633 | 37.744 | 27.916 / 14.038 | 839.56 / 1404.00 / 1724.00 | no |
| Uncertainty-REFINE | 39.286 | 39.286 | 30.225 / 13.816 | 819.16 / 1017.70 / 1212.00 | yes |
| V1-2000 | 39.839 | 39.839 | 29.895 / 13.714 | 790.41 / 1020.00 / 1212.00 | yes |
| V5-2026 | 39.348 | 39.348 | 30.120 / 14.040 | 817.28 / 1017.70 / 1209.70 | yes |
| V5-2027 | 39.525 | 39.525 | 30.345 / 14.170 | 815.22 / 1017.70 / 1209.70 | yes |
| V5-2028 | 39.564 | 39.564 | 30.371 / 14.277 | 814.04 / 1017.70 / 1209.70 | yes |
| V6-3-2026 | 39.880 | 39.880 | 30.182 / 13.766 | 794.01 / 1020.00 / 1212.00 | yes |
| V6-3-2027 | 39.879 | 39.879 | 30.096 / 13.756 | 794.56 / 1020.00 / 1212.00 | yes |
| V6-3-2028 | 39.737 | 39.737 | 30.026 / 13.763 | 795.89 / 1020.00 / 1212.00 | yes |
| V1.3-R1-2026 | 40.287 | 40.287 | 30.249 / 13.776 | 821.99 / 1081.70 / 1273.70 | yes |
| V1.3-R1-2027 | 40.287 | 40.287 | 30.249 / 13.776 | 824.18 / 1081.70 / 1273.70 | yes |
| V1.3-R1-2028 | 40.102 | 40.102 | 30.018 / 13.720 | 823.73 / 1081.70 / 1273.70 | yes |

### Predeclared primary contrasts

| Contrast | Timely F1 difference, percentage points [paired 95% CI] | Mean delay difference ms [CI] | Additional PCM bytes/recording difference [CI] |
|---|---:|---:|---:|
| versus_V1_no_refine | 0.448 [-0.245, 1.179] | 31.58 [27.13, 36.19] | 4025.5 [3282.6, 4707.9] |
| refine_on_minus_off | -0.019 [-0.483, 0.473] | 18.62 [14.15, 23.28] | 4025.5 [3282.6, 4707.9] |

These intervals describe the frozen comparisons. They do not establish universal superiority or remove historical data-exposure and model-selection limitations. Other contrasts are secondary descriptive comparisons, unadjusted for multiplicity.

### Communication, actions and deadlines

| Policy | Requests / recordings (%) | Useful / requested | PCM bytes | Total modeled bytes | REPORT / WAIT / REFINE | Late frames / deadline-lost TP |
|---|---:|---:|---:|---:|---:|---:|
| REPORT | 0 / 138 (0.0%) | undefined (no requests) | 0 | 2,657,271 | 19895 / 0 / 0 | 0 / 0 |
| Fixed-WAIT | 0 / 138 (0.0%) | undefined (no requests) | 0 | 2,657,271 | 16054 / 3841 / 0 | 0 / 0 |
| Guarded-no-PCM | 0 / 138 (0.0%) | undefined (no requests) | 0 | 2,657,271 | 18525 / 1370 / 0 | 0 / 1 |
| Uncertainty-REFINE | 134 / 138 (97.1%) | 22/134 (16.4%) | 1,145,253 | 3,802,524 | 18111 / 1650 / 134 | 0 / 0 |
| V1-2000 | 0 / 138 (0.0%) | undefined (no requests) | 0 | 2,657,271 | 17810 / 2085 / 0 | 0 / 0 |
| V5-2026 | 130 / 138 (94.2%) | 14/130 (10.8%) | 1,110,653 | 3,767,924 | 18155 / 1610 / 130 | 0 / 0 |
| V5-2027 | 127 / 138 (92.0%) | 12/127 (9.4%) | 1,085,232 | 3,742,503 | 18145 / 1623 / 127 | 0 / 0 |
| V5-2028 | 125 / 138 (90.6%) | 12/125 (9.6%) | 1,068,161 | 3,725,432 | 18155 / 1615 / 125 | 0 / 0 |
| V6-3-2026 | 26 / 138 (18.8%) | 4/26 (15.4%) | 222,298 | 2,879,569 | 17862 / 2007 / 26 | 0 / 0 |
| V6-3-2027 | 22 / 138 (15.9%) | 5/22 (22.7%) | 188,002 | 2,845,273 | 17882 / 1991 / 22 | 0 / 0 |
| V6-3-2028 | 31 / 138 (22.5%) | 5/31 (16.1%) | 264,996 | 2,922,267 | 17892 / 1972 / 31 | 0 / 0 |
| V1.3-R1-2026 | 65 / 138 (47.1%) | 8/65 (12.3%) | 555,525 | 3,212,796 | 17721 / 2109 / 65 | 0 / 0 |
| V1.3-R1-2027 | 64 / 138 (46.4%) | 7/64 (10.9%) | 546,970 | 3,204,241 | 17694 / 2137 / 64 | 0 / 0 |
| V1.3-R1-2028 | 65 / 138 (47.1%) | 7/65 (10.8%) | 555,525 | 3,212,796 | 17698 / 2132 / 65 | 0 / 0 |

Every policy includes 2,546,560 compact payload bytes and 2,657,271 modeled compact-stream bytes including headers/markers. PCM bytes include the existing bidirectional protocol framing. USB link-layer traffic, startup banners and offline fixture upload are excluded. Feature-header lengths remain estimates; they are not captured hardware traffic.

Useful-request precision is a retrospective complete-policy counterfactual: replace the requested recording with its same-controller REFINE-disabled outcome, hold all other recording counts fixed, and check whether pooled timely F1 decreases. Training-reference usefulness is also retained in diagnostic JSON. Neither definition is exposed to inference or used for selection.

### REFINE on/off and seed variability

| Policy | Disabled timely F1 % | Disabled mean / p95 ms | On−off timely F1 pp [CI] | On−off mean ms [CI] |
|---|---:|---:|---:|---:|
| Uncertainty-REFINE | 39.839 | 790.41 / 1020.00 | -0.553 [-1.676, 0.589] | 28.75 [25.54, 32.10] |
| V1-2000 | 39.839 | 790.41 / 1020.00 | 0.000 [0.000, 0.000] | 0.00 [0.00, 0.00] |
| V5-2026 | 39.839 | 790.41 / 1020.00 | -0.492 [-1.551, 0.588] | 26.87 [23.63, 30.21] |
| V5-2027 | 39.839 | 790.41 / 1020.00 | -0.315 [-1.233, 0.659] | 24.81 [21.61, 28.18] |
| V5-2028 | 39.839 | 790.41 / 1020.00 | -0.275 [-1.181, 0.677] | 23.63 [20.49, 26.93] |
| V6-3-2026 | 39.839 | 790.41 / 1020.00 | 0.041 [-0.395, 0.514] | 3.60 [1.93, 5.58] |
| V6-3-2027 | 39.839 | 790.41 / 1020.00 | 0.040 [-0.236, 0.332] | 4.15 [2.29, 6.23] |
| V6-3-2028 | 39.839 | 790.41 / 1020.00 | -0.102 [-0.468, 0.236] | 5.47 [3.20, 7.92] |
| V1.3-R1-2026 | 40.306 | 803.37 / 1084.00 | -0.019 [-0.483, 0.473] | 18.62 [14.15, 23.28] |
| V1.3-R1-2027 | 40.347 | 806.09 / 1084.00 | -0.060 [-0.515, 0.426] | 18.09 [13.58, 22.68] |
| V1.3-R1-2028 | 40.102 | 804.96 / 1084.00 | 0.000 [-0.485, 0.533] | 18.77 [14.26, 23.51] |

| Family | Timely F1 mean ± seed SD % | Source-group CI for family F1 % | Mean delay ± seed SD ms | Mean PCM ± seed SD bytes/recording |
|---|---:|---:|---:|---:|
| V1.3-R1-mean | 40.225 ± 0.107 | 40.225 [35.214, 45.060] | 823.30 ± 1.15 | 4004.9 ± 35.8 |
| V5-mean | 39.479 ± 0.115 | 39.479 [34.485, 44.288] | 815.51 ± 1.64 | 7884.2 ± 154.9 |
| V6-3-mean | 39.832 ± 0.082 | 39.832 [34.764, 44.598] | 794.82 ± 0.97 | 1631.1 ± 279.5 |

### Controller overhead sensitivity

| Policy | Measured mean / p95 CPU ms | Frozen validation-p95 charge ms | Charged timely F1 % | Charged mean / p95 ms |
|---|---:|---:|---:|---:|
| REPORT | 0.0020 / 0.0022 | 0.002208 | 38.404 | 700.42 / 828.00 |
| Fixed-WAIT | 0.0020 / 0.0022 | 0.002292 | 37.608 | 1008.91 / 1148.00 |
| Guarded-no-PCM | 0.0021 / 0.0022 | 0.002375 | 37.633 | 839.57 / 1404.01 |
| Uncertainty-REFINE | 0.0291 / 0.0328 | 0.030292 | 39.286 | 819.34 / 1017.73 |
| V1-2000 | 0.0282 / 0.0296 | 0.030083 | 39.839 | 790.49 / 1020.00 |
| V5-2026 | 0.0321 / 0.0488 | 0.049667 | 39.348 | 817.45 / 1017.75 |
| V5-2027 | 0.0326 / 0.0488 | 0.049250 | 39.525 | 815.39 / 1017.75 |
| V5-2028 | 0.0327 / 0.0491 | 0.049666 | 39.564 | 814.21 / 1017.75 |
| V6-3-2026 | 0.0700 / 0.0815 | 0.082792 | 39.880 | 794.26 / 1020.00 |
| V6-3-2027 | 0.0697 / 0.0815 | 0.082625 | 39.879 | 794.83 / 1020.00 |
| V6-3-2028 | 0.0677 / 0.0815 | 0.082750 | 39.737 | 796.14 / 1020.00 |
| V1.3-R1-2026 | 0.0280 / 0.0308 | 0.024625 | 40.287 | 822.06 / 1081.73 |
| V1.3-R1-2027 | 0.0278 / 0.0308 | 0.024625 | 40.287 | 824.26 / 1081.75 |
| V1.3-R1-2028 | 0.0307 / 0.0310 | 0.024750 | 40.102 | 823.84 / 1081.73 |

Measured policy CPU excludes diagnostic trace copying/score verification; charged sensitivity uses the predeclared validation values, not new test timings. Old comparator CPU measurements come from their preserved runs and may reflect different host load. Physical receiver overhead is reported separately.

![Accuracy latency communication trade-offs](ECE-M202A-Project/output/final_frozen_v13_evaluation/internal/analysis/all138/tradeoffs.png)

![Refinement effects](ECE-M202A-Project/output/final_frozen_v13_evaluation/internal/analysis/all138/refine_effects.png)

## Verification, limitations and reproduction

Independent acceptance audit passed 5,382 complete recording-policy recounts, 179,055 saved decision checks and 15 explicit resampled-population checks. It verifies score counts, event matching, chronology, equal coverage, exact optional-PCM charges, frozen identities, source separation and seal-before-access ordering.

The calibrated simulator is finite-recording replay; actual packet jitter, OS scheduling, physical retrieval failures and USB contention variability are not new stochastic models in this evaluation. It preserves the historical EOF, PCM-availability and overhead execution behavior. Full-prefix BiGRU costs are modeled using the frozen calibration, not indefinite-operation scaling. No result repairs these limitations by changing a frozen policy.

Accuracy selection occurred during earlier training/validation development. Internal data were previously evaluated, and pretrained-model/source exposure remains incompletely known. The new action-selected physical fixture is a validation demonstration, not a quantitative test sample or evidence of general accuracy improvement. Three seeds quantify conditional fine-tuning variability only. Keep the original reports and confidence intervals intact.

Reproduction from `ECE-M202A-Project` uses the existing `.conda` environment. Commands verify the sealed identities and resume new-output recording files; they do not overwrite old experiment directories or select a new checkpoint:

```bash
OMP_NUM_THREADS=1 .conda/bin/python -u -m frozen_v13_evaluation.run --stage seal
OMP_NUM_THREADS=1 .conda/bin/python -u -m frozen_v13_evaluation.run --stage internal
OPENBLAS_NUM_THREADS=1 .conda/bin/python -u -m frozen_v13_evaluation.run --stage analyze --population internal
OMP_NUM_THREADS=1 .conda/bin/python -u -m frozen_v13_evaluation.run --stage audit --population internal
MPLCONFIGDIR="$PWD/output/final_frozen_v13_evaluation/matplotlib" .conda/bin/python -m frozen_v13_evaluation.run --stage report --population internal
.conda/bin/python -m frozen_v13_evaluation.run --stage preserve
```

Artifacts are under `output/final_frozen_v13_evaluation/internal/`: complete replay results and gzipped causal decision traces, copied legacy provenance (internal only), dataset/access verification, comparison CSV/JSON, exact bootstrap draws/statistics, request counterfactuals, plots and `acceptance_audit.json`. The shared protocol, checkpoint hashes and development correctness evidence are in the parent output directory.

No models, DSP, firmware, receiver behavior, thresholds or historical results were modified. No commit or push was performed.
