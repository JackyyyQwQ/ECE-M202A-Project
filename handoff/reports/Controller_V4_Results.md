# Controller V4 results

Objective alignment · 2,000 ms deadline · 9,000-byte budget · validation only

**Completed:** independent reconstruction of saved V3 outcomes, four reward coefficients, pretraining analysis, correctness checks, a two-epoch pilot, 12 full training runs, constrained and unconstrained checkpoint selection, full-recording REFINE on/off and overhead evaluations, and preservation audit. No internal-test or public-evaluation data was evaluated.

The highest three-seed mean constrained timely F1 is **37.17%**, at delay coefficient **0.005**. V1 achieves 37.85%, V2-B-190 38.04%, and guarded no-PCM 38.56%. The coefficient is compared using all three seeds; the best individual seed is not substituted for the mean.

**Interpretation**

Reducing the accumulated delay price corrects the measured baseline reward ordering: at 0, 0.0025 and 0.005, V1 and guarded no-PCM earn more validation reward than immediate REPORT. This does not make the fixed-rho surrogate identical to pooled F1, nor guarantee that conditional action ranking will produce a better closed-loop policy. The tables below distinguish reward alignment from actual recording performance.

At the best mean-performing coefficient (0.005), the three-seed mean improves by +0.54 percentage points over the original-coefficient control. Its seed-2026 controller reaches 36.83%, with mean/p95 delay 815.5/1340.0 ms. The best individual constrained V4 run reaches 38.03%; this is a selected validation result, not the three-seed headline.

Zero delay penalty gives a lower constrained three-seed mean (36.25%) than the original control (36.63%). Thus removing the penalty completely is not supported by this experiment. The intermediate coefficient improves the mean, but the existing higher-accuracy baselines still lead. This is evidence that reward misalignment is real and only part of the current limitation.

**What is preserved**

V4 imports the existing V3 causal feature builder, exact training-only scaler, 190→128→128→3 ReLU MLP, action policy, pairwise logistic loss, frozen audio runtime and hardware-calibrated replay. No new architecture, class weighting, acquisition quota or REFINE bonus is introduced. The same 639 training and 137 validation recordings, masks, 2,000 ms deadline, 9,000-byte cap, training rho 0.3499098716997137 and byte coefficient 0.05 remain fixed. V1, V2, V3, the deadline sweep, models, DSP and firmware are unchanged.

The 190 inputs are the existing 61 causal environment features, 128 standardized current compact features and normalized current frame position. The recordings are the preserved source-group partitions of the real validation corpus; synthetic audio is not added. Historical development reuse of this corpus remains a limitation. The internal-test split is only covered by preservation hashes, never loaded for V4 rollout, target generation or metric selection.

**Independent reconstruction and target reuse**

All 355,322 legal V3 branch entries were verified, including 230,280 unique complete outcomes within recordings. Original return reconstruction maximum absolute error was 0.0. The verifier re-scores saved events against annotations, reconstructs the initial empty-event utility, derives absolute finalization times from frame delays and frame indices, and independently counts wire bytes using the USB framing function. It compares stored finalization times, utility, cost and scorer counts. This is independent reward arithmetic around the unchanged project boundary scorer; it is not a second independently implemented matching algorithm.

For a complete rollout, let U = 2TP − rho(2TP+FP+FN), D = Σ max(0, t_report(i) − t_immediate(i))/320, and B = PCM wire bytes. The recalculated return is:

```text
G_c = U_final − U_initial − c D − 0.05 B/9000
    = G_0.02 + (0.02 − c) D
```

The immediate reference time is first-arrival 1,146 ms + batch-index × 320 ms + head cost (14 ms for the first batch, otherwise 2 ms). The delay term sums extra delay over frames; it is neither mean reporting delay nor raw event latency. Full prefix costs are included in saved returns but cancel in same-state pairwise differences. Masks and float64 targets are retained.

No training target required new audio inference or a newly generated counterfactual trajectory. V4 stores independent reward components and four sets of new target arrays; observations and complete traces remain referenced to the hashed V3 files. Actual policy selection/evaluation still uses full replay, because new policies can visit new histories. Shared deterministic inference caches are reused and may be extended by these evaluations.

| Partition | Recordings | States | Post-refinement states |
|---|---:|---:|---:|
| train | 639 | 103,678 | 11,983 |
| validation | 137 | 22,140 | 2,560 |

**Baseline reward alignment, measured before training**

V3’s headline reward comparison was on validation recordings. The same mismatch also occurs on the available training REPORT/V1 traces. The following training rows and matched-mechanics validation rows are kept separate; training guarded/V2/V3 trajectories were not regenerated merely to fill this table.

| Partition / policy | c=0 | c=0.0025 | c=0.005 | c=0.02 |
|---|---:|---:|---:|---:|
| train / REPORT | 1.98173 | 1.98173 | 1.98173 | 1.98173 |
| train / V1 | 2.21387 | 2.11210 | 2.01033 | 1.39973 |
| validation / REPORT | 1.97743 | 1.97743 | 1.97743 | 1.97743 |
| validation / V1 | 2.23975 | 2.13717 | 2.03460 | 1.41918 |
| validation / guarded | 2.28561 | 2.15000 | 2.01438 | 1.20069 |
| validation / V2-A-61 | 2.23975 | 2.13717 | 2.03460 | 1.41918 |
| validation / V2-A-190 | 2.24695 | 2.14369 | 2.04042 | 1.42080 |
| validation / V2-B-61 | 2.23940 | 2.13683 | 2.03426 | 1.41885 |
| validation / V2-B-190 | 2.24516 | 2.13896 | 2.03275 | 1.39552 |
| validation / V3-2026 | 1.98244 | 1.97806 | 1.97368 | 1.94741 |
| validation / V3-2027 | 2.14423 | 2.11173 | 2.07923 | 1.88423 |
| validation / V3-2028 | 2.09636 | 2.05610 | 2.01583 | 1.77423 |

On these validation traces the reward crossover against REPORT is approximately c=0.00639 for V1 and c=0.00568 for guarded no-PCM. Guarded has higher F1 than V1, yet at c=0.005 its reward is still slightly lower than V1’s: reducing this one cost does not completely align every policy ordering with F1. These are descriptive intersections of saved reward lines, not newly tuned coefficients.

**Action preferences and opportunity magnitude, measured before training**

Counts below cover the same 103,678 training states. A beneficial WAIT beats REPORT; a beneficial REFINE beats the best legal REPORT/WAIT alternative. There are 97,430 legal WAIT comparisons and 91,695 legal REFINE comparisons. Counts are state opportunities under the frozen V1 REPORT/WAIT continuation, not independent recordings or realized request precision. The complete JSON also contains validation, backbone-path-only and REFINE-versus-REPORT statistics.

| c | Best REPORT / WAIT / REFINE | Beneficial WAIT count / mean gain | Beneficial REFINE count / mean gain | Sum positive WAIT / REFINE gains |
|---|---:|---:|---:|---:|
| 0 | 96,266 / 1,581 / 5,831 | 1,661 / 0.8995 | 5,831 / 1.1017 | 1494.15 / 6424.01 |
| 0.0025 | 96,200 / 1,646 / 5,832 | 1,728 / 0.8564 | 5,832 / 1.0820 | 1479.90 / 6310.29 |
| 0.005 | 96,168 / 1,644 / 5,866 | 1,728 / 0.8482 | 5,866 / 1.0564 | 1465.65 / 6196.86 |
| 0.02 | 94,852 / 1,587 / 7,239 | 1,728 / 0.7987 | 7,239 / 0.7698 | 1380.14 / 5572.55 |

Target preference ties use the same 1e−10 tolerance as the unchanged loss, followed by REPORT→WAIT→REFINE priority. This avoids floating-point residuals at c=0 creating false WAIT preferences. It changes descriptive counts only; model action-score tie-breaking is unchanged.

Reducing the coefficient increases the magnitude of accuracy-improving opportunities but does not monotonically increase their count. Some REFINE branches reduce later WAIT delay under the frozen continuation, so part of their positive original return came from delay savings. At c=0, 94,826 legal REPORT/WAIT pairs have equal returns and are ignored by the ranking loss. This removes many small negative WAIT examples; the remaining comparisons and relative gap weights differ substantially even though the network and loss formula are fixed.

| c | Unequal / ignored equal legal pairs | Sum gap weights | REPORT/WAIT weight | WAIT-winning weight |
|---|---:|---:|---:|---:|
| 0 | 182,231 / 94,826 | 44230.86 | 2917.33 | 1494.15 |
| 0.0025 | 277,032 / 25 | 47662.72 | 3594.99 | 1479.90 |
| 0.005 | 277,032 / 25 | 51098.29 | 4272.66 | 1465.65 |
| 0.02 | 277,032 / 25 | 72235.14 | 8338.63 | 1380.14 |

![Baseline reward alignment](ECE-M202A-Project/output/controller_v4/reward_alignment.png)

**Training and validation-only selection**

Every coefficient uses seeds 2026, 2027 and 2028, Adam at 1e−4, batch size 256, a maximum of 30 epochs and five epochs without improvement in constrained validation timely F1. The unchanged loss is Σ |Ga−Gb| softplus(−sign(Ga−Gb)(sa−sb)) / Σ |Ga−Gb| over legal unequal pairs. No equal or illegal pair contributes a gradient. Reward labels remain float64; features and network remain float32.

At each epoch, all 137 validation recordings are replayed for the unchanged common score-margin grid {0, 0.05, 0.1, 0.2, 0.4, 1.0, REPORT-only}. A margin is subtracted from WAIT and REFINE scores before legal argmax. Constrained selection maximizes pooled timely F1 among candidates with pooled mean frame delay ≤850 ms and p95 ≤1,400 ms. Ties prefer lower mean delay, fewer bytes, larger margin, then the earliest checkpoint. A parallel unconstrained selector uses the same observed epochs and tie-breaks without the two validation limits. REPORT-only is always a feasible fallback.

The two selectors do not train different networks within a coefficient/seed run. Unconstrained results are the best over the same constrained-stopped run, not over a separate unrestricted-length training search. Both selected checkpoints and all candidate summaries are saved. Identical selections share evaluated outcomes. No coefficient, seed, epoch or margin is chosen using test data.

**Constrained complete-recording results**

| c | Seed | Epochs / selected | Margin | Timely / ordinary F1 | Mean / p95 ms | Wire bytes | REPORT / WAIT / REFINE | Reward at c / at 0.02 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2026 | 9 / 4 | 0.4 | 36.44% / 36.44% | 746.1 / 956.0 | 231,042 | 19298/255/27 | 2.05855 / 1.65076 |
| 0 | 2027 | 6 / 1 | 0.4 | 35.85% / 35.85% | 718.8 / 828.0 | 0 | 19459/121/0 | 1.98764 / 1.82374 |
| 0 | 2028 | 12 / 7 | 0.4 | 36.47% / 36.47% | 780.1 / 1209.7 | 692,633 | 19095/404/81 | 2.04201 / 1.33010 |
| 0.0025 | 2026 | 19 / 14 | 0.2 | 36.69% / 36.69% | 815.3 / 1340.0 | 777,862 | 18799/690/91 | 1.93619 / 1.03841 |
| 0.0025 | 2027 | 12 / 7 | 0.4 | 36.34% / 36.34% | 743.5 / 889.7 | 384,825 | 19322/213/45 | 1.99036 / 1.65374 |
| 0.0025 | 2028 | 21 / 16 | 0.2 | 37.60% / 37.60% | 824.9 / 1337.7 | 957,267 | 18721/747/112 | 2.04191 / 1.06899 |
| 0.005 | 2026 | 13 / 8 | 0.0 | 36.83% / 36.83% | 815.5 / 1340.0 | 726,950 | 18736/759/85 | 1.82619 / 1.05491 |
| 0.005 | 2027 | 8 / 3 | 0.05 | 36.66% / 36.66% | 760.1 / 1148.0 | 273,817 | 19166/382/32 | 1.95344 / 1.55352 |
| 0.005 | 2028 | 24 / 19 | 0.05 | 38.03% / 38.03% | 827.2 / 1340.0 | 803,581 | 18587/899/94 | 1.95587 / 1.10668 |
| 0.02 | 2026 | 10 / 8 | 0.0 | 35.85% / 35.85% | 704.3 / 828.0 | 128,363 | 19562/3/15 | 1.94741 / 1.94741 |
| 0.02 | 2027 | 30 / 27 | 0.0 | 37.18% / 37.18% | 729.5 / 889.7 | 538,872 | 19220/297/63 | 1.88423 / 1.88423 |
| 0.02 | 2028 | 30 / 28 | 0.05 | 36.87% / 36.87% | 736.5 / 889.7 | 684,287 | 19182/318/80 | 1.77423 / 1.77423 |

| c | Three-seed timely F1 mean ± sample SD | Mean delay across seeds (ms) | Mean bytes per recording | Mean REFINE on/off F1 gain (pp) |
|---|---:|---:|---:|---:|
| 0 | 36.25% ± 0.35 pp | 748.3 | 2247.4 | +0.183 |
| 0.0025 | 36.88% ± 0.65 pp | 794.6 | 5158.0 | +0.259 |
| 0.005 | 37.17% ± 0.74 pp | 800.9 | 4390.1 | +0.134 |
| 0.02 | 36.63% ± 0.69 pp | 723.5 | 3288.4 | +0.317 |

**Unconstrained complete-recording results**

| c | Seed | Epoch / margin | Timely / ordinary F1 | Mean / p95 ms | Fits 850 / 1400 limits? | Bytes | WAIT / REFINE | Reward at c |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| 0 | 2026 | 7 / 0.2 | 37.57% / 37.81% | 1234.2 / 1916.0 | no | 949,074 | 2552 / 111 | 2.14865 |
| 0 | 2027 | 3 / 0.05 | 36.61% / 37.81% | 1314.9 / 1977.7 | no | 530,392 | 2817 / 62 | 2.04408 |
| 0 | 2028 | 12 / 0.2 | 37.61% / 37.73% | 1102.1 / 1913.7 | no | 1,051,125 | 2006 / 123 | 2.16427 |
| 0.0025 | 2026 | 11 / 0.0 | 37.85% / 37.85% | 1000.5 / 1785.7 | no | 1,051,279 | 1727 / 123 | 1.84960 |
| 0.0025 | 2027 | 12 / 0.0 | 37.66% / 38.01% | 1085.1 / 1849.7 | no | 1,051,355 | 2338 / 123 | 1.73101 |
| 0.0025 | 2028 | 8 / 0.05 | 38.04% / 38.15% | 928.5 / 1721.7 | no | 974,664 | 1389 / 114 | 1.96677 |
| 0.005 | 2026 | 5 / 0.0 | 36.94% / 36.94% | 823.9 / 1509.4 | no | 555,961 | 758 / 65 | 1.82918 |
| 0.005 | 2027 | 7 / 0.0 | 36.88% / 36.88% | 856.2 / 1532.0 | no | 752,463 | 1047 / 88 | 1.73609 |
| 0.005 | 2028 | 21 / 0.0 | 38.13% / 38.13% | 898.8 / 1529.7 | no | 1,068,276 | 1416 / 125 | 1.78849 |
| 0.02 | 2026 | 8 / 0.0 | 35.85% / 35.85% | 704.3 / 828.0 | yes | 128,363 | 3 / 15 | 1.94741 |
| 0.02 | 2027 | 27 / 0.0 | 37.18% / 37.18% | 729.5 / 889.7 | yes | 538,872 | 297 / 63 | 1.88423 |
| 0.02 | 2028 | 28 / 0.05 | 36.87% / 36.87% | 736.5 / 889.7 | yes | 684,287 | 318 / 80 | 1.77423 |

Raw rewards from different coefficients should not be compared as if they were the same objective. The constrained table includes a common c=0.02 anchor, and the JSON/CSV retain both values for every evaluated policy. The all-candidate CSV and four-metric Pareto frontier expose accuracy, mean delay, p95 delay and traffic jointly. The plotted cloud includes infeasible candidates; selected constrained and unconstrained policies have different markers.

![Validation accuracy, latency and traffic](ECE-M202A-Project/output/controller_v4/validation_tradeoff.png)

**Equivalent-mechanics baseline comparison**

| Policy | Timely / ordinary F1 | Mean / p95 delay ms | Bytes | REPORT / WAIT / REFINE |
|---|---:|---:|---:|---:|
| REPORT | 35.78% / 35.78% | 700.4 / 828.0 | 0 | 19580/0/0 |
| V1 | 37.85% / 37.85% | 792.3 / 1020.0 | 0 | 17544/2036/0 |
| guarded | 38.56% / 38.56% | 821.9 / 1340.0 | 0 | 18315/1265/0 |
| V2-A-61 | 37.85% / 37.85% | 792.3 / 1020.0 | 0 | 17544/2036/0 |
| V2-A-190 | 37.96% / 37.96% | 792.9 / 1020.0 | 137,147 | 17540/2024/16 |
| V2-B-61 | 37.85% / 37.85% | 792.3 / 1020.0 | 8,574 | 17545/2034/1 |
| V2-B-190 | 38.04% / 38.04% | 795.5 / 1020.0 | 505,505 | 17547/1974/59 |
| V3-2026 | 35.85% / 35.85% | 704.3 / 828.0 | 128,363 | 19562/3/15 |
| V3-2027 | 37.18% / 37.18% | 729.5 / 889.7 | 538,872 | 19220/297/63 |
| V3-2028 | 36.87% / 36.87% | 736.5 / 889.7 | 684,287 | 19182/318/80 |

Existing matched-environment baseline traces are reused, including V2’s verified REPORT and guarded-no-PCM runs. All rows use the same 137 recordings, boundary scorer and V1 environment mechanics; the older legacy simulator is not mixed into the comparison. V2 rows use their previously frozen seed-2026 policies; all three V3 seeds are retained. Frame delay is pooled over 19,580 reporting frames. Traffic includes PCM protocol framing but excludes the unchanged feature stream.

| c | Seed | Δ timely F1 vs V1 [95% interval], pp | vs guarded | vs V2-B-190 | vs same-seed V3 |
|---|---:|---:|---:|---:|---:|
| 0 | 2026 | -1.41 [-2.68, -0.22] | -2.12 [-4.20, +0.18] | -1.60 [-2.79, -0.37] | +0.59 [+0.01, +1.22] |
| 0 | 2027 | -2.00 [-3.18, -0.90] | -2.71 [-4.71, -0.49] | -2.18 [-3.35, -1.12] | -1.33 [-2.20, -0.54] |
| 0 | 2028 | -1.38 [-2.84, +0.15] | -2.09 [-3.98, +0.04] | -1.57 [-2.98, -0.10] | -0.40 [-1.65, +0.83] |
| 0.0025 | 2026 | -1.16 [-2.33, +0.01] | -1.87 [-3.95, +0.29] | -1.35 [-2.67, -0.14] | +0.84 [-0.37, +2.04] |
| 0.0025 | 2027 | -1.51 [-2.69, -0.34] | -2.21 [-4.22, +0.07] | -1.69 [-2.85, -0.56] | -0.84 [-1.83, +0.08] |
| 0.0025 | 2028 | -0.25 [-1.50, +1.04] | -0.96 [-2.85, +1.11] | -0.44 [-1.75, +0.92] | +0.73 [-0.24, +1.77] |
| 0.005 | 2026 | -1.02 [-2.22, +0.19] | -1.73 [-3.80, +0.43] | -1.21 [-2.48, +0.04] | +0.98 [-0.25, +2.22] |
| 0.005 | 2027 | -1.19 [-2.32, -0.03] | -1.90 [-3.88, +0.30] | -1.38 [-2.44, -0.26] | -0.52 [-1.39, +0.41] |
| 0.005 | 2028 | +0.18 [-1.13, +1.51] | -0.53 [-2.60, +1.53] | -0.01 [-1.32, +1.29] | +1.16 [-0.05, +2.32] |
| 0.02 | 2026 | -2.00 [-3.16, -0.98] | -2.71 [-4.68, -0.47] | -2.18 [-3.27, -1.19] | +0.00 [+0.00, +0.00] |
| 0.02 | 2027 | -0.67 [-1.72, +0.36] | -1.38 [-3.36, +0.92] | -0.86 [-1.88, +0.12] | +0.00 [+0.00, +0.00] |
| 0.02 | 2028 | -0.98 [-2.05, +0.08] | -1.69 [-3.68, +0.60] | -1.17 [-2.14, -0.20] | +0.00 [+0.00, +0.00] |

Intervals use 2,000 paired source-group bootstrap samples, seed 2026. These are descriptive validation intervals after repeated development and selection, not independent confirmatory significance tests. REPORT comparisons and ordinary-F1 intervals are saved in JSON.

**REFINE isolation for every selected controller**

Each selected model is replayed again with action 2 masked. The weights, checkpoint, score margin and REPORT/WAIT ranking stay fixed. This measures the complete-policy effect of allowing retrieval, including its downstream state and timing effects. It does not attribute each individual request’s counterfactual benefit, and no new expensive three-way diagnostic branches were generated for V4.

| c | Seed | Selector | Full / masked timely F1 | Δ [95% interval], pp | Full / masked mean delay ms | Full / masked reward at c |
|---|---:|---|---:|---:|---:|---:|
| 0 | 2026 | constrained | 36.44% / 36.33% | +0.11 [+0.00, +0.26] | 746.1 / 739.0 | 2.05855 / 2.05260 |
| 0 | 2026 | unconstrained | 37.57% / 36.54% | +1.04 [+0.21, +1.95] | 1234.2 / 1210.3 | 2.14865 / 2.05830 |
| 0 | 2027 | constrained | 35.85% / 35.85% | +0.00 [+0.00, +0.00] | 718.8 / 718.8 | 1.98764 / 1.98764 |
| 0 | 2027 | unconstrained | 36.61% / 36.41% | +0.21 [-0.53, +0.87] | 1314.9 / 1306.2 | 2.04408 / 2.03857 |
| 0 | 2028 | constrained | 36.47% / 36.04% | +0.43 [-0.20, +1.17] | 780.1 / 753.0 | 2.04201 / 2.01098 |
| 0 | 2028 | unconstrained | 37.61% / 37.17% | +0.44 [-0.26, +1.20] | 1102.1 / 1042.1 | 2.16427 / 2.15033 |
| 0.0025 | 2026 | constrained | 36.69% / 36.48% | +0.21 [-0.30, +0.77] | 815.3 / 786.2 | 1.93619 / 1.97286 |
| 0.0025 | 2026 | unconstrained | 37.85% / 36.85% | +1.00 [+0.17, +1.93] | 1000.5 / 970.4 | 1.84960 / 1.80069 |
| 0.0025 | 2027 | constrained | 36.34% / 36.19% | +0.15 [-0.02, +0.34] | 743.5 / 729.6 | 1.99036 / 2.00103 |
| 0.0025 | 2027 | unconstrained | 37.66% / 37.39% | +0.27 [-0.52, +1.10] | 1085.1 / 1068.7 | 1.73101 / 1.75654 |
| 0.0025 | 2028 | constrained | 37.60% / 37.18% | +0.42 [-0.34, +1.21] | 824.9 / 781.7 | 2.04191 / 2.07420 |
| 0.0025 | 2028 | unconstrained | 38.04% / 37.23% | +0.81 [-0.01, +1.70] | 928.5 / 884.8 | 1.96677 / 1.95032 |
| 0.005 | 2026 | constrained | 36.83% / 36.99% | -0.16 [-0.54, +0.17] | 815.5 / 792.3 | 1.82619 / 1.92909 |
| 0.005 | 2026 | unconstrained | 36.94% / 36.39% | +0.55 [+0.16, +1.02] | 823.9 / 804.7 | 1.82918 / 1.82253 |
| 0.005 | 2027 | constrained | 36.66% / 36.62% | +0.04 [-0.27, +0.28] | 760.1 / 752.3 | 1.95344 / 1.97695 |
| 0.005 | 2027 | unconstrained | 36.88% / 36.54% | +0.34 [-0.38, +1.14] | 856.2 / 832.6 | 1.73609 / 1.77491 |
| 0.005 | 2028 | constrained | 38.03% / 37.51% | +0.52 [-0.27, +1.34] | 827.2 / 797.1 | 1.95587 / 1.98708 |
| 0.005 | 2028 | unconstrained | 38.13% / 38.19% | -0.05 [-1.22, +1.11] | 898.8 / 857.9 | 1.78849 / 1.92710 |
| 0.02 | 2026 | constrained | 35.85% / 35.78% | +0.07 [+0.00, +0.19] | 704.3 / 700.5 | 1.94741 / 1.97699 |
| 0.02 | 2026 | unconstrained | 35.85% / 35.78% | +0.07 [+0.00, +0.19] | 704.3 / 700.5 | 1.94741 / 1.97699 |
| 0.02 | 2027 | constrained | 37.18% / 36.68% | +0.50 [-0.11, +1.15] | 729.5 / 712.4 | 1.88423 / 1.99234 |
| 0.02 | 2027 | unconstrained | 37.18% / 36.68% | +0.50 [-0.11, +1.15] | 729.5 / 712.4 | 1.88423 / 1.99234 |
| 0.02 | 2028 | constrained | 36.87% / 36.49% | +0.38 [-0.16, +0.96] | 736.5 / 715.6 | 1.77423 / 1.93836 |
| 0.02 | 2028 | unconstrained | 36.87% / 36.49% | +0.38 [-0.16, +0.96] | 736.5 / 715.6 | 1.77423 / 1.93836 |

At c=0.005, allowing REFINE changes timely F1 by −0.158, +0.039 and +0.521 percentage points across seeds 2026/2027/2028; all three paired intervals include zero. The mean gain is +0.134 pp, versus +0.317 pp for the original-coefficient control. Lowering the delay cost therefore does not establish a stronger or consistently positive refinement contribution. More requests alone are not treated as success.

Every masked policy sends zero PCM bytes. Masked p95 delay, ordinary F1, action frequencies and constraints are retained in comparison.json and comparison.csv. Ablations are reported without reselecting checkpoints or margins.

![Refinement ablation](ECE-M202A-Project/output/controller_v4/refinement_ablation.png)

**Correctness, original-coefficient control and overhead**

The final audit checked 1,421,288 recalculated legal targets across the four coefficients and 9,864 saved recording outcomes, including no-REFINE and overhead runs. It verified input/scaler and split identity, original source/outcome hashes, every selected checkpoint against the full logged validation grid, per-recording byte caps, request counts, chronological finalization and independent outcome reward reconstruction. The 0.02 targets are bitwise identical to V3.

| Seed | V3 epoch / V4 c=0.02 epoch | V3 / V4 margin | Max weight difference |
|---|---:|---:|---:|
| 2026 | 8 / 8 | 0.0 / 0.0 | 0.0 |
| 2027 | 27 / 27 | 0.0 / 0.0 | 0.0 |
| 2028 | 28 / 28 | 0.05 / 0.05 | 0.0 |

| c | Seed | Measured controller p95 ms | Nominal / overhead timely F1 | Overhead mean / p95 ms | Feasible with overhead? |
|---|---:|---:|---:|---:|---|
| 0 | 2026 | 0.0315 | 36.44% / 36.44% | 746.2 / 956.5 | yes |
| 0 | 2027 | 0.0357 | 35.85% / 35.85% | 718.9 / 828.0 | yes |
| 0 | 2028 | 0.0366 | 36.47% / 36.47% | 780.2 / 1209.7 | yes |
| 0.0025 | 2026 | 0.0532 | 36.69% / 36.69% | 815.5 / 1340.3 | yes |
| 0.0025 | 2027 | 0.0373 | 36.34% / 36.34% | 743.6 / 889.7 | yes |
| 0.0025 | 2028 | 0.0300 | 37.60% / 37.60% | 825.0 / 1337.8 | yes |
| 0.005 | 2026 | 0.0309 | 36.83% / 36.83% | 815.7 / 1340.3 | yes |
| 0.005 | 2027 | 0.0599 | 36.66% / 36.66% | 760.3 / 1148.2 | yes |
| 0.005 | 2028 | 0.0322 | 38.03% / 38.03% | 827.3 / 1340.0 | yes |
| 0.02 | 2026 | 0.0314 | 35.85% / 35.85% | 704.4 / 828.0 | yes |
| 0.02 | 2027 | 0.0314 | 37.18% / 37.18% | 729.6 / 889.7 | yes |
| 0.02 | 2028 | 0.0300 | 36.87% / 36.87% | 736.6 / 889.7 | yes |

Selected nominal full-policy evaluations contain 0 late frames and 0 invalid requests across the 24 selector entries (identical selections can appear twice). Each recording remains within 9,000 wire bytes. Selection uses the unchanged nominal hardware timing; the separate overhead replay adds measured observation-plus-choice p95 time per decision without retuning. Measurements were made during concurrent laptop training and are environment-specific, not a new hardware calibration.

**Limitations and next decisions**

- The fixed-rho linear utility is a surrogate for pooled boundary F1. Removing the delay price corrects one mismatch without eliminating false-positive/false-negative weighting, ratio-metric or traffic trade-offs.
- At c=0, equal-return WAIT pairs disappear from the loss. This changes the supervision density and the relative weights of remaining pairs, so the experiment changes more than a deployment latency preference.
- Labels still use the frozen V1 REPORT/WAIT continuation and its state distribution, plus two sampled post-refinement histories. A newly learned policy may visit states not represented by these tables. No policy-improvement iteration or new teacher was introduced.
- The common margin grid is deliberately unchanged. An infeasible high-F1 policy and a much faster feasible policy can bracket the limits; no finer margin search was added after inspecting results.
- Early stopping follows constrained validation F1. Unconstrained checkpoints are best only over the same observed epochs. Runs stopped at different epochs, so these results are not a convergence guarantee.
- Validation has been reused for several project versions and now for coefficient/checkpoint/margin comparison. Three seeds describe training variability. Generalization and final coefficient choice still require a later frozen evaluation protocol; neither held-out test partition was accessed here.
- All experiments retain deterministic desktop timing, finite recording coverage, ordered EOF and one usable PCM request per recording. No physical Nano validation was possible or needed for this objective-alignment experiment.

![Training curves](ECE-M202A-Project/output/controller_v4/training_curves.png)

**Artifacts and reproduction**

- [Implementation and usage](ECE-M202A-Project/learned_controller_v4/README.md).
- [Frozen configuration](ECE-M202A-Project/output/controller_v4/protocol.json), [pretraining reward and opportunity analysis](ECE-M202A-Project/output/controller_v4/pretraining_analysis.json), [independent reconstruction audit](ECE-M202A-Project/output/controller_v4/reconstruction_audit.json).
- [complete comparisons and intervals](ECE-M202A-Project/output/controller_v4/comparison.json), [metrics CSV](ECE-M202A-Project/output/controller_v4/comparison.csv), [all epoch/margin candidates](ECE-M202A-Project/output/controller_v4/all_validation_candidates.csv), [evaluated Pareto frontier](ECE-M202A-Project/output/controller_v4/pareto_frontier.json).
- [final correctness audit](ECE-M202A-Project/output/controller_v4/acceptance_audit.json), [previous-version preservation audit](ECE-M202A-Project/output/controller_v4/preservation_audit.json).
- `components/{train,validation}` stores independently reconstructed utility/byte terms and delay units with V3 source hashes; `targets/{coefficient}/{partition}` stores recalculated returns. V3 retains the unchanged observations, masks and complete trajectories.
- `{coefficient}/{seed}` stores configuration, every epoch/margin metric in `training.jsonl`, best constrained/unconstrained and last optimizer checkpoints, selected ranking metrics, selection identities, and full/no-REFINE/overhead recording traces. `worker_*.log`, `pilot.log`, `pipeline.log` retain run logs.

```bash
cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project
export MPLCONFIGDIR="$PWD/cache/matplotlib"
export OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
./.conda/bin/python -u -m learned_controller_v4.run --stage prepare
./.conda/bin/python -u -m learned_controller_v4.run --stage pilot
./.conda/bin/python -u -m learned_controller_v4.run --stage all
./.conda/bin/python scripts/audit_controller_v4.py
./.conda/bin/python scripts/report_controller_v4.py
```

Completed stages are reused. Full training uses four coefficient workers, each training its three seeds sequentially. For a fresh reproduction, archive the V4 output directory to a new sibling name before rerunning; keep all prior versions and prepared resources. An interrupted training log is preserved rather than silently overwritten or resumed with a new shuffle order. No commit or push was performed.
