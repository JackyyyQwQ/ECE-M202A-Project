# Controller V1.2 results

Completed a frozen-checkpoint action-margin experiment on training and validation data only. **No DDQN retraining, reward changes, architecture changes or held-out evaluation.** All six V1.1 primary checkpoints are preserved and reused.

The original-penalty models do not improve with positive WAIT margins: their best accuracy settings retain zero WAIT margin. Their three-seed validation timely boundary F1 remains **37.603% ± 0.249 pp**, with mean delay **787.4 ms** and no PCM requests.

Margins make all three reduced-delay models latency-feasible, but their selected three-seed timely F1 falls from **37.971% to 37.114%**, while mean delay falls from **943.8 to 808.0 ms**. This does not establish a stronger feasible replacement for original V1. The unconstrained margin selections reach **38.028% ± 0.351 pp**, at **907.1 ms** mean delay; all three still exceed the proposed 850 ms limit.

REFINE margins offer a narrow traffic improvement for reduced-delay seed 2028: at zero WAIT margin, q90 preserves its 38.340% F1 while reducing requests from 12 to 6. That policy remains latency-infeasible. No seed is discarded or promoted as a new primary controller.

**Frozen settings and action rule**

The 61-dimensional causal observation, 61→128→128→3 ReLU DDQN, six selected weight sets, 2,000 ms reporting deadline, 9,000-byte additional PCM protocol cap, original legality masks, one-request constraint, frozen audio models, DSP, firmware, source-group splits and hardware-calibrated arrival-draining environment are unchanged. Neither the original DDQN nor baseline implementation is edited. The wrapper lives in `learned_controller_v1_2`.

At each actual decision state:

```text
eligible(REPORT) = original_mask(REPORT)
eligible(WAIT)   = original_mask(WAIT)   AND Q_WAIT   − Q_REPORT >= m_WAIT
eligible(REFINE) = original_mask(REFINE) AND Q_REFINE − Q_REPORT >= m_REFINE
action = argmax of the original Q scores over eligible actions
```

`off` disables that optional action. Margins only gate eligibility; they are not subtracted from Q scores. REPORT/WAIT/REFINE tie order stays unchanged. REPORT is always legal. With both margins zero, every excluded optional action has Q below REPORT and cannot have been the original argmax; this yields exact original behavior, including ties. Separate REFINE masking controls reproduce the saved no-REFINE policies.

**Training-only grid and predefined sequence**

The existing 2,000 ms experience buffer contains 2,934,098 transitions on 639 training recordings. We deduplicate by `(recording, history)` to avoid counting repeated behavior visits and counterfactual action rows multiple times. This yields 708,698 distinct stored states per checkpoint. All saved source-buffer hashes are checked. No validation state contributes to the grid.

For each checkpoint and optional action, the predefined grid is **zero, q10, q25, q50, q75, q90, off**, where quantiles refer to strictly positive legal training-state advantages. Different learned Q scales justify separate numeric grids. If a model has no positive REFINE advantage, its diagnostic grid uses the pooled positive legal REFINE advantages of all six frozen models; no validation fallback is used. Only two models have any such positive training advantages, and one has only seven; these REFINE estimates are sparse.

| Delay c | Seed | Legal WAIT states | Positive WAIT | Legal REFINE states | Positive REFINE |
|---|---|---|---|---|---|
| 0.02 | 2026 | 614267 | 75692 | 165310 | 0 |
| 0.02 | 2027 | 614267 | 109427 | 165310 | 0 |
| 0.02 | 2028 | 614267 | 95648 | 165310 | 0 |
| 0.005 | 2026 | 614267 | 330441 | 165310 | 0 |
| 0.005 | 2027 | 614267 | 208597 | 165310 | 7 |
| 0.005 | 2028 | 614267 | 205232 | 165310 | 927 |

| c | Seed | Action | q10 | q25 | q50 | q75 | q90 |
|---|---|---|---|---|---|---|---|
| 0.02 | 2026 | WAIT | 0.00225937366 | 0.00554864109 | 0.0118459463 | 0.0222198069 | 0.0353478879 |
| 0.02 | 2026 | REFINE | 0.000400483608 | 0.00129523873 | 0.00333064981 | 0.00760160387 | 0.0154425025 |
| 0.02 | 2027 | WAIT | 0.00407366753 | 0.0104262829 | 0.025878191 | 0.0466296673 | 0.0698774338 |
| 0.02 | 2027 | REFINE | 0.000400483608 | 0.00129523873 | 0.00333064981 | 0.00760160387 | 0.0154425025 |
| 0.02 | 2028 | WAIT | 0.00356472135 | 0.00846904516 | 0.0171940327 | 0.0278048664 | 0.0535991609 |
| 0.02 | 2028 | REFINE | 0.000400483608 | 0.00129523873 | 0.00333064981 | 0.00760160387 | 0.0154425025 |
| 0.005 | 2026 | WAIT | 0.0049187541 | 0.0109884739 | 0.021646142 | 0.0394411087 | 0.0533443689 |
| 0.005 | 2026 | REFINE | 0.000400483608 | 0.00129523873 | 0.00333064981 | 0.00760160387 | 0.0154425025 |
| 0.005 | 2027 | WAIT | 0.00245906413 | 0.00510175526 | 0.0110034943 | 0.0191626549 | 0.0263367847 |
| 0.005 | 2027 | REFINE | 0.00150563717 | 0.00660792738 | 0.0109746009 | 0.0208571777 | 0.0268522382 |
| 0.005 | 2028 | WAIT | 0.00174011439 | 0.00496130437 | 0.0101557225 | 0.0210045129 | 0.0328726709 |
| 0.005 | 2028 | REFINE | 0.000386428833 | 0.00127971172 | 0.00331390277 | 0.00755828619 | 0.0152307183 |

Exact unrounded thresholds and checkpoint hashes are in `output/controller_v1_2/grids.json` and `protocol.json`, sealed before validation replay. `training_state_manifest.json` retains recording identities, source hashes and sample counts; six saved NPZ files retain the Q distributions.

![Training advantages](ECE-M202A-Project/output/controller_v1_2/training_advantages.png)

Stage A evaluates all seven WAIT settings with REFINE off, completing all six models before Stage B. Stage B tests all seven REFINE settings at WAIT=0 and at the model's Stage-A feasible optimum (one anchor if identical). These are **42 Stage-A and 63 Stage-B configurations, 96 distinct configurations after shared controls**, each replayed causally over all 137 validation recordings. This is a bounded two-anchor REFINE sweep, not a full 7×7 search.

Selection first filters for pooled mean frame delay ≤850 ms and pooled p95 ≤1,400 ms, then maximizes pooled timely boundary F1. Ties favor lower mean delay, fewer PCM bytes, larger WAIT margin and then larger REFINE margin (`off` is most conservative). Unconstrained selection uses the same ordering without the latency filter. Final reported selections consider the union of both completed stages; the Stage-A unconstrained winner is retained even when it was not a Stage-B anchor. No threshold interpolation, extra grid points, seed selection, reward-based selection or additional model fitting follows the results.

**Correctness and population isolation**

Five action-selection fixtures test legality, independent gating, raw-Q ranking, ties and disabled actions. Zero-margin argmax equivalence is checked on 4,252,188 saved Q vectors. A three-training-recording pilot covers all six checkpoints, both zero controls, positive margins and complete legal replay.

All **1,644 zero-control recording comparisons** reproduce saved V1.1 events, request positions, finalization times, delays, action sequences, integer scoring counts and communication exactly. In-memory request tuples are normalized to the equivalent JSON lists for this comparison; the initial serialization mismatch was diagnosed without changing any policy or simulator behavior. Wall-clock selection timings are measured anew and are not expected to match.

All **13,152 complete validation rollouts / 1,879,680 decisions** pass original-mask checks, ordered-report checks, request-count/byte constraints and selection-rule audits. Every configuration uses the same 19,580 validation frames. There are **0 late frames across the grid**, zero invalid requests and no boundary matches lost to deadlines. Timely and ordinary boundary F1 coincide for every tested policy.

The runtime permits only existing training/validation record identities. Original shared annotation TSV and split/provenance metadata are parsed; only allowlisted labels are used. No internal-test or public audio, inference-cache shard or outcome file is loaded. The public corpus is not used. Original artifacts are checked by size/mtime metadata without opening held-out outcome contents; model/source/report hashes are checked separately. New inference-cache entries are written only under the V1.2 output directory.

**Validation selections: all six checkpoints**

F1 values are pooled percentages, not averages of recording F1. Mean/p95 pool frame reporting delays. The native reward uses each checkpoint's original training coefficient. `zero` below means both margins zero; `feasible` means the final latency-constrained selection.

| c | Seed | Mode | WAIT / REFINE | Timely = ordinary F1 % | Event F1 % | Mean / p95 ms | REPORT / WAIT / REFINE | PCM / total wire bytes | Native mean return | Limits |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.02 | 2026 | zero | zero/zero | 37.850 | 29.923 | 792.3 / 1020.0 | 17544 / 2036 / 0 | 0 / 2,615,215 | 1.419179 | True |
| 0.02 | 2026 | feasible | zero/off | 37.850 | 29.923 | 792.3 / 1020.0 | 17544 / 2036 / 0 | 0 / 2,615,215 | 1.419179 | True |
| 0.02 | 2027 | zero | zero/zero | 37.351 | 30.409 | 753.7 / 1020.0 | 18328 / 1252 / 0 | 0 / 2,615,215 | 1.695428 | True |
| 0.02 | 2027 | feasible | zero/off | 37.351 | 30.409 | 753.7 / 1020.0 | 18328 / 1252 / 0 | 0 / 2,615,215 | 1.695428 | True |
| 0.02 | 2028 | zero | zero/zero | 37.607 | 30.588 | 816.3 / 1148.0 | 17824 / 1756 / 0 | 0 / 2,615,215 | 1.166778 | True |
| 0.02 | 2028 | feasible | zero/off | 37.607 | 30.588 | 816.3 / 1148.0 | 17824 / 1756 / 0 | 0 / 2,615,215 | 1.166778 | True |
| 0.005 | 2026 | zero | zero/zero | 37.477 | 30.403 | 1018.7 / 1340.0 | 16035 / 3545 / 0 | 0 / 2,615,215 | 1.455442 | False |
| 0.005 | 2026 | feasible | q75/off | 37.278 | 30.285 | 791.5 / 1148.0 | 18213 / 1367 / 0 | 0 / 2,615,215 | 1.955738 | True |
| 0.005 | 2027 | zero | zero/zero | 38.095 | 29.854 | 894.9 / 1148.0 | 16571 / 3009 / 0 | 0 / 2,615,215 | 1.832440 | False |
| 0.005 | 2027 | feasible | q50/q25 | 37.152 | 28.983 | 831.5 / 1084.0 | 17090 / 2489 / 1 | 8,555 / 2,623,770 | 1.857640 | True |
| 0.005 | 2028 | zero | zero/zero | 38.340 | 30.261 | 917.8 / 1212.0 | 16625 / 2943 / 12 | 102,737 / 2,717,952 | 1.795644 | False |
| 0.005 | 2028 | feasible | q50/q90 | 36.911 | 29.521 | 801.1 / 1084.0 | 17634 / 1941 / 5 | 42,757 / 2,657,972 | 1.887259 | True |

The larger-margin tie-break may disable REFINE when the entire observed trajectory is identical; this does not establish superiority to the zero-margin controller. For original-penalty models the selected `zero/off` policy is exactly the original observed behavior. Reduced-delay seed 2028 retains five requests in the feasible selection solely because they lower mean delay by about 1.05 ms at the same F1; the declared selector prioritizes delay before traffic. Its no-request alternative is retained below rather than presented as an accuracy gain from refinement.

**Unconstrained selections from all tested configurations**

| c | Seed | WAIT / REFINE | Timely = ordinary F1 % | Mean / p95 ms | Requests | PCM bytes | Limits |
|---|---|---|---|---|---|---|---|
| 0.02 | 2026 | zero/off | 37.850 | 792.3 / 1020.0 | 0 | 0 | True |
| 0.02 | 2027 | zero/off | 37.351 | 753.7 / 1020.0 | 0 | 0 | True |
| 0.02 | 2028 | zero/off | 37.607 | 816.3 / 1148.0 | 0 | 0 | True |
| 0.005 | 2026 | q50/off | 37.648 | 909.2 / 1212.0 | 0 | 0 | False |
| 0.005 | 2027 | zero/off | 38.095 | 894.9 / 1148.0 | 0 | 0 | False |
| 0.005 | 2028 | zero/q90 | 38.340 | 917.2 / 1212.0 | 6 | 51,312 | False |

Reduced-delay seed 2026's unconstrained winner is its Stage-A q50 WAIT setting. It was not used as a new Stage-B anchor; no extra search was launched after seeing that result.

**Three-seed comparisons**

Values are means ± sample standard deviations of three separate policies, not an ensemble. A reported mean p95 is the mean of three policy p95 values; feasibility is enforced separately on every seed.

| c | Selection | Timely/ordinary F1 % | Event F1 % | Mean ms | p95 ms | PCM B/recording | Native return | Feasible seeds / 3 |
|---|---|---|---|---|---|---|---|---|
| 0.02 | zero_full | 37.603 ± 0.249 | 30.307 ± 0.344 | 787.442 ± 31.586 | 1062.667 ± 73.901 | 0.000 ± 0.000 | 1.427 ± 0.264 | 3 |
| 0.02 | A_constrained | 37.603 ± 0.249 | 30.307 ± 0.344 | 787.442 ± 31.586 | 1062.667 ± 73.901 | 0.000 ± 0.000 | 1.427 ± 0.264 | 3 |
| 0.02 | final_constrained | 37.603 ± 0.249 | 30.307 ± 0.344 | 787.442 ± 31.586 | 1062.667 ± 73.901 | 0.000 ± 0.000 | 1.427 ± 0.264 | 3 |
| 0.02 | final_unconstrained | 37.603 ± 0.249 | 30.307 ± 0.344 | 787.442 ± 31.586 | 1062.667 ± 73.901 | 0.000 ± 0.000 | 1.427 ± 0.264 | 3 |
| 0.005 | zero_full | 37.971 ± 0.445 | 30.172 ± 0.285 | 943.825 ± 65.887 | 1233.333 ± 97.762 | 249.968 ± 432.958 | 1.695 ± 0.208 | 0 |
| 0.005 | A_constrained | 37.100 ± 0.184 | 29.587 ± 0.668 | 808.277 ± 20.568 | 1105.333 ± 36.950 | 0.000 ± 0.000 | 1.899 ± 0.052 | 3 |
| 0.005 | final_constrained | 37.114 ± 0.187 | 29.596 ± 0.654 | 808.022 ± 20.893 | 1105.333 ± 36.950 | 124.847 ± 165.140 | 1.900 ± 0.050 | 3 |
| 0.005 | final_unconstrained | 38.028 ± 0.351 | 30.258 ± 0.403 | 907.101 ± 11.301 | 1190.667 ± 36.950 | 124.847 ± 216.241 | 1.786 ± 0.054 | 0 |

| c | Selection | REPORT % | WAIT % | REFINE % |
|---|---|---|---|---|
| 0.02 | zero_full | 91.413 ± 2.029 | 8.587 ± 2.029 | 0.000 ± 0.000 |
| 0.02 | final_constrained | 91.413 ± 2.029 | 8.587 ± 2.029 | 0.000 ± 0.000 |
| 0.02 | final_unconstrained | 91.413 ± 2.029 | 8.587 ± 2.029 | 0.000 ± 0.000 |
| 0.005 | zero_full | 83.812 ± 1.666 | 16.168 ± 1.686 | 0.020 ± 0.035 |
| 0.005 | final_constrained | 90.121 ± 2.868 | 9.869 ± 2.865 | 0.010 ± 0.014 |
| 0.005 | final_unconstrained | 85.262 ± 0.840 | 14.728 ± 0.834 | 0.010 ± 0.018 |

| c | Selection | Vs own zero: F1 pp [95% CI] | Vs own zero: mean ms [95% CI] | Vs guarded F1 pp | Vs original V1 seed 2026 F1 pp |
|---|---|---|---|---|---|
| 0.02 | final_constrained | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | -0.954 [-2.826, +1.107] | -0.247 [-0.991, +0.467] |
| 0.02 | final_unconstrained | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | -0.954 [-2.826, +1.107] | -0.247 [-0.991, +0.467] |
| 0.005 | final_constrained | -0.857 [-1.581, -0.108] | -135.803 [-141.940, -129.978] | -1.443 [-3.437, +0.668] | -0.736 [-1.512, -0.028] |
| 0.005 | final_unconstrained | +0.057 [-0.300, +0.404] | -36.724 [-40.168, -33.328] | -0.529 [-2.437, +1.434] | +0.178 [-0.757, +1.055] |

Intervals use 2,000 paired source-video-group bootstrap draws, seed 2026, with the same recording resamples across policies and seeds. Seed means average separate pooled policy metrics within each resample. They are descriptive validation intervals after model and margin selection, without multiplicity or selection correction; they are not evidence from an untouched test set. All per-seed intervals and seven bootstrap metrics are saved in `analysis.json` / `bootstrap_statistics.npz`.

**Stage A: REPORT/WAIT isolation**

Each cell below is timely F1 % / mean delay ms, with REFINE disabled. The full grid also records ordinary/event F1, p95, actions, bytes and returns.

| c | Seed | zero | q10 | q25 | q50 | q75 | q90 | off |
|---|---|---|---|---|---|---|---|---|
| 0.02 | 2026 | 37.850 / 792.3 | 37.681 / 785.8 | 37.660 / 777.8 | 37.397 / 759.3 | 36.868 / 736.6 | 36.441 / 718.4 | 35.777 / 700.4 |
| 0.02 | 2027 | 37.351 / 753.7 | 37.125 / 748.9 | 37.112 / 742.1 | 36.950 / 729.2 | 37.053 / 717.4 | 36.539 / 709.6 | 35.777 / 700.4 |
| 0.02 | 2028 | 37.607 / 816.3 | 37.493 / 805.6 | 37.269 / 785.5 | 36.898 / 741.0 | 37.057 / 729.7 | 36.101 / 713.3 | 35.777 / 700.4 |
| 0.005 | 2026 | 37.477 / 1018.7 | 37.599 / 997.7 | 37.104 / 969.5 | 37.648 / 909.2 | 37.278 / 791.5 | 36.705 / 753.2 | 35.777 / 700.4 |
| 0.005 | 2027 | 38.095 / 894.9 | 37.923 / 881.0 | 37.795 / 864.1 | 37.111 / 831.2 | 36.879 / 801.7 | 36.139 / 764.2 | 35.777 / 700.4 |
| 0.005 | 2028 | 38.240 / 918.9 | 38.040 / 894.0 | 37.644 / 854.0 | 36.911 / 802.1 | 36.721 / 745.7 | 35.917 / 713.7 | 35.777 / 700.4 |

![WAIT sweep](ECE-M202A-Project/output/controller_v1_2/wait_sweep.png)

Suppressing marginal WAIT decisions improves latency but mostly removes useful context. The original-penalty models already meet the proposed limits, and none has a positive WAIT-margin accuracy improvement. Reduced-delay models cross the mean-delay limit only at settings that cost accuracy. Disabling both optional actions reproduces immediate REPORT exactly for all six checkpoints.

**Stage B: independent REFINE margin**

Four checkpoints make no requests throughout either applicable anchor. Reduced-delay seed 2027 makes one request after WAIT is constrained, although it makes none at WAIT=0. Changing WAIT can therefore expose a different refinement state. The full REFINE sweeps for the two checkpoints with positive training REFINE advantages are below; each cell is F1 % / requests / mean delay ms.

| Seed (c=.005) | Fixed WAIT | zero | q10 | q25 | q50 | q75 | q90 | off |
|---|---|---|---|---|---|---|---|---|
| 2027 | zero | 38.095 / 0 / 894.90 | 38.095 / 0 / 894.90 | 38.095 / 0 / 894.90 | 38.095 / 0 / 894.90 | 38.095 / 0 / 894.90 | 38.095 / 0 / 894.90 | 38.095 / 0 / 894.90 |
| 2027 | q50 | 37.152 / 1 / 831.50 | 37.152 / 1 / 831.50 | 37.152 / 1 / 831.50 | 37.111 / 0 / 831.21 | 37.111 / 0 / 831.21 | 37.111 / 0 / 831.21 | 37.111 / 0 / 831.21 |
| 2028 | zero | 38.340 / 12 / 917.83 | 38.340 / 11 / 917.82 | 38.340 / 10 / 917.72 | 38.340 / 10 / 917.54 | 38.340 / 8 / 917.29 | 38.340 / 6 / 917.21 | 38.240 / 0 / 918.90 |
| 2028 | q50 | 36.911 / 10 / 801.69 | 36.911 / 9 / 801.68 | 36.911 / 8 / 801.59 | 36.911 / 8 / 801.41 | 36.911 / 7 / 801.19 | 36.911 / 5 / 801.10 | 36.911 / 0 / 802.15 |

| c | Seed | WAIT | Selected REFINE | Selected / disabled F1 % | Difference pp [95% CI] | Selected / disabled mean ms | Requests |
|---|---|---|---|---|---|---|---|
| 0.02 | 2026 | zero | off | 37.850 / 37.850 | +0.000 [+0.000, +0.000] | 792.28 / 792.28 | 0 |
| 0.02 | 2027 | zero | off | 37.351 / 37.351 | +0.000 [+0.000, +0.000] | 753.71 / 753.71 | 0 |
| 0.02 | 2028 | zero | off | 37.607 / 37.607 | +0.000 [+0.000, +0.000] | 816.33 / 816.33 | 0 |
| 0.005 | 2026 | q75 | off | 37.278 / 37.278 | +0.000 [+0.000, +0.000] | 791.47 / 791.47 | 0 |
| 0.005 | 2027 | q50 | q25 | 37.152 / 37.111 | +0.041 [+0.000, +0.138] | 831.50 / 831.21 | 1 |
| 0.005 | 2028 | q50 | q90 | 36.911 / 36.911 | +0.000 [-0.121, +0.119] | 801.10 / 802.15 | 5 |

Seed 2027 gains about 0.041 pp from its one feasible-setting request; seed 2028 gains no feasible-setting F1 from its five requests. This is weak, sparse refinement evidence. At the infeasible WAIT=0 operating point, seed 2028's q90 REFINE margin cuts PCM protocol traffic from 102,737 to 51,312 bytes with unchanged boundary F1. That is a validation-specific traffic saving, not a demonstrated deployable accuracy improvement across seeds.

![Independent REFINE margins](ECE-M202A-Project/output/controller_v1_2/refine_sweep.png)

**Latency is not assumed monotone**

Across 36 adjacent WAIT-margin comparisons, pooled mean delay increases in 0 and pooled p95 increases in 0. At least one recording's mean delay increases in 5 comparisons.

Across 54 adjacent REFINE-margin comparisons, pooled mean delay increases in 2 and pooled p95 increases in 0. At least one recording's mean delay increases in 3 comparisons.

For seed 2028, raising REFINE from q90 to off increases mean delay by **1.694 ms at WAIT=0** and **1.051 ms at WAIT=q50**. Removing a retrieval changes later context and WAIT decisions, outweighing its direct cost on those trajectories. Even when the pooled WAIT curve decreases, individual recordings can reverse. Every point was replayed; no monotonic pruning, binary search or fixed-trajectory rescaling was used.

**Frozen baselines and reward accounting**

| Policy | Timely/ordinary F1 % | Event F1 % | Mean / p95 ms | REPORT / WAIT / REFINE | PCM / total bytes | Return c=.02 / .005 |
|---|---|---|---|---|---|---|
| REPORT | 35.777 | 26.993 | 700.4 / 828.0 | 19580 / 0 / 0 | 0 / 2,615,215 | 1.977427 / 1.977427 |
| Guarded-no-PCM | 38.557 | 30.655 | 821.9 / 1340.0 | 18315 / 1265 / 0 | 0 / 2,615,215 | 1.200690 / 2.014383 |
| V1-2000 | 37.850 | 29.923 | 792.3 / 1020.0 | 17544 / 2036 / 0 | 0 / 2,615,215 | 1.419179 / 2.034604 |

These are the saved V1.1 **validation** replays under identical simulator mechanics. No held-out comparisons are used. Native returns are reconstructed with the unchanged formula:

```text
U = 2 TP − rho (2 TP + FP + FN)
rho = 0.3499098716997137
G_c = U_final − U_empty
      − c * sum_frame(max(0, finalization_ms − immediate_report_ms) / 320)
      − 0.05 * PCM_protocol_bytes / 9000
```

`c` is 0.02 for original models and 0.005 for reduced-delay models; no rewards are refitted. The previously verified V1.1 complete-trajectory reconstruction is reused. Both fixed common-coefficient returns are also saved for every configuration so differently defined native rewards need not be compared as if they were the same objective. The original environment's reward computation is unmodified; evaluation uses complete outcome reconstruction only. The increased reduced-model return after margining does not imply improved F1.

Boundary scoring uses the original onset/offset matching collars; an event-level match requires both collars after coverage clipping and the existing offline closure of active predictions. The latter adds no online report. The 2,000 ms deadline and proposed 850/1,400 ms limits are distinct. PCM traffic includes existing bidirectional framing; total wire traffic also includes the fixed **2,615,215 bytes** of compact payload, modeled feature headers and stream control over validation. USB link-layer overhead is excluded. Controller compute time is measured per decision and retained in every result; as in the V1.1 primary comparison, nominal replay charges the fixed hardware model, not noisy measured Python action-selection time.

![Accuracy, delay and PCM trade-off](ECE-M202A-Project/output/controller_v1_2/validation_tradeoff.png)

**Limitations and conclusion**

This lightweight wrapper can trade some WAIT-derived accuracy for lower latency and sometimes remove unnecessary retrievals. It does not solve the original models' sparse offline successor-state support or align Q scores perfectly with recording-level F1. Nonnegative margins cannot promote an action below REPORT on the same state; they can nevertheless expose different future states. Only a bounded training-derived grid and two REFINE anchors were evaluated, so this is not proof that all possible margins fail.

All checkpoints and margins share the repeatedly used development validation partition. Per-seed calibration adds selection flexibility; small single-seed changes, bootstrap intervals and request savings require independent confirmation before deployment. There are no new hardware measurements or held-out claims. The original V1 remains intact; the experiment does **not** justify replacing it with a reduced-delay, margin-constrained controller on accuracy grounds. No further sweep or training was started.

**Artifacts, preservation and reproduction**

Implementation: `ECE-M202A-Project/learned_controller_v1_2/`. Results: `ECE-M202A-Project/output/controller_v1_2/`. Saved artifacts include frozen protocol/grids, six training-Q arrays, state manifest, pilot, exact controls, per-recording traces for all 96 configurations, both stage selections, all-grid CSV, paired bootstrap draws/statistics, action/reward summaries, plots, logs and preservation audit. No model checkpoint is created or overwritten.

The final audit verifies **43,510 prior artifact metadata entries**, **105 prior source/report/model hashes**, all six DDQN hashes, original split hash and all rollout invariants. Existing tracked files remain unchanged. No commit or push is performed.

From `ECE-M202A-Project`, using the prepared environment:

```bash
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/cache/matplotlib"
.conda/bin/python -m learned_controller_v1_2.prepare
.conda/bin/python -m learned_controller_v1_2.run --stage all
.conda/bin/python -m learned_controller_v1_2.analyze
.conda/bin/python -m learned_controller_v1_2.plots
.conda/bin/python -m learned_controller_v1_2.audit
.conda/bin/python -m learned_controller_v1_2.report
```

`--stage pilot`, `--stage controls`, `--stage A` and `--stage B` expose the ordered stages; each enforces preceding checks. Commands reuse completed V1.2 artifacts and verify configuration identities. For a clean independent reproduction, copy the repository/resources to a separate output workspace instead of deleting previous results. [Full 96-configuration table](ECE-M202A-Project/output/controller_v1_2/grid_results.csv), [analysis and paired comparisons](ECE-M202A-Project/output/controller_v1_2/analysis.json), [audit](ECE-M202A-Project/output/controller_v1_2/audit.json).
