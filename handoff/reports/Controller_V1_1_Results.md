# Controller V1.1 results

**Completed:** reward reconstruction, trajectory checks, pilot, original-seed reproduction, six full DDQN runs, validation-selected complete-recording comparisons, REFINE on/off ablations and preservation audit. Training and validation only.

The reduced-delay DDQN achieves **37.971% ± 0.445 pp** validation timely boundary F1 across seeds 2026–2028. The original-penalty three-seed reproduction achieves **37.603% ± 0.249 pp**. The paired seed-mean difference is **+0.368 [-0.464, +1.109] pp** (95% descriptive source-group bootstrap interval).

The mean reporting delay across seeds rises from **787.4 ms to 943.8 ms**. None of the three reduced-penalty runs produced any visited checkpoint satisfying both proposed latency limits. The modest unconstrained accuracy change therefore does not establish a replacement meeting the proposed 850/1,400 ms operating limits.

Seed 2026 exactly reproduces the original seven-epoch run and epoch-2 selection: zero difference in saved best/last online and target weights, per-epoch loss and Q maxima; identical validation counts, actions, delays and bytes. Wall-clock runtimes and checkpoint container hashes are not expected to match. The original checkpoint is also replayed on training recordings and checked against its previously saved V2 backbone traces.

The new seed-2026 checkpoint also matches every historical training event, action, request and report delay. Cross-process boundary-MAE summation differs by at most 2.85e−14 ms, within the 1e−9 ms audit tolerance; integer counts and F1 agree exactly. This numerical summation tolerance changes neither scoring nor selection.

**Experiment and isolation**

| Setting | Preserved value |
|---|---|
| A / B delay coefficient | 0.02 / 0.005; communication coefficient 0.05 in both |
| Network / observation | Original 61→128→128→3 ReLU DDQN; original 61D causal scaling, no new normalization |
| Optimizer / targets | Adam 1e−4, batch 256, Smooth L1 beta=1, gamma=1, target Polyak tau=0.003 |
| Training / stopping | Maximum 30 epochs; five epochs without strict validation timely-F1 improvement |
| Seeds | 2026, 2027, 2028; initializer and shuffle seed vary, experience data remain identical |
| Resources | 2,000 ms deadline; 9,000-byte additional PCM protocol budget; one usable request |
| Populations | 639 training and 137 validation recordings, original source-group partitions |
| Frozen mechanics | Original masks, arrivals, timing, ordered EOF, CNNs, BiGRU, DSP, firmware and baseline logic |

The reports motivated this controlled return to the original DDQN: V4 corrected part of the reward ordering but used a different supervised controller; V6 and the overlooked-direction diagnostics did not establish robust refinement improvements. No blending, batch selection, added feature history, reward sweep or new architecture enters V1.1. Prior internal-test findings motivated the question only; no held-out waveform, inference-cache shard or result file was loaded for this development round. The explicitly requested historical reports were reviewed.

**Reward reconstruction and experience reuse**

For each saved transition, with U = 2TP − rho(2TP+FP+FN):

```text
r_c = U_after − U_before − c * extra_delay_ms / 320 − 0.05 * PCM_wire_charge / 9000
rho = 0.3499098716997137  (original training-only immediate-REPORT reference)
Σ r_c = U_final − U_initial − c Σ(extra_delay_ms/320) − 0.05 * total_PCM_wire_bytes/9000
```

All **2,934,098 transitions** and **8,307 behavior trajectories** pass reconstruction. Integer scorer-count differences and float64 timing/charge components reproduce every original float32 reward bit-for-bit. The largest pre-rounding reward difference is 1.15e-07. Complete-trajectory telescoping tolerance is 1e−9. Reduced rewards are computed in float64 and cast once to float32. A deliberately uses the original reward bytes to isolate seed reproducibility.

The 13 original behavior policies and all legal one-step counterfactual branches are retained in their original order. Actual behavior chains are recovered using saved behavior seeds and verified against successor history/state/mask identities and episode sidecars; summing every counterfactual branch would be incorrect. REPORT and WAIT can share a successor at a batch boundary despite different delay charges, so successor identity alone is insufficient to choose the followed transition. Twenty-six complete trajectories on two training recordings were replayed independently, matching saved states, masks, histories, rewards and charged bytes. No experiences or expensive audio trajectories were regenerated.

Exact nonterminal successor-history support is REPORT 97.63%, WAIT 20.23%, REFINE 6.20%. These are behavior-duplicated transition frequencies, not unique-state percentages. A history includes report timing/events and received/refined prefixes; different histories can alias in the 61D observation. Sparse WAIT/REFINE successor support means offline DDQN can bootstrap through poorly supported states. Reweighting the same data does not repair that limitation.

**Pilot, checkpoint selection and evaluation definitions**

Both coefficients ran two epochs on the first 12 training / four validation recordings before full training. The original-coefficient pilot matches the unmodified original trainer exactly. Correctness tests cover online-choice/target-value Double DQN, illegal-action masking, empty terminal masks/no bootstrap and REPORT tie-breaking. No pilot hyperparameter tuning was performed.

Primary selection is unchanged: maximize validation pooled timely boundary F1, break ties by lower pooled mean frame delay then fewer PCM bytes, retain the earliest exact tie. Early stopping counts epochs without a strict primary-F1 increase. The secondary constrained selector considers only these same visited epochs, with mean ≤850 ms and p95 ≤1,400 ms. It does not alter early stopping or train another model; an unavailable feasible checkpoint would be reported rather than replaced with a tuned fallback.

Every selected checkpoint is replayed with REFINE legal and with REFINE masked, on all 639 training and 137 validation recordings. These ablations do not reselect checkpoints. Frozen comparators use the identical V1 arrival-draining environment. V5 uses all three original accuracy-only constrained checkpoints (threshold 0.001); V6-3 uses all three original 25%-traffic checkpoints/thresholds. No threshold is recalibrated.

Timely and ordinary boundary F1 pool TP/FP/FN; onset tolerance is 200 ms, offset tolerance max(200 ms, 20% of reference duration). Timeliness requires report time within 2,000 ms of the reference boundary. Supplementary event F1 requires both event collars after coverage clipping and offline closure of active predictions, as in final evaluation; it adds no online reports. Mean/p95 delay pool frame finalization minus frame end. Deadline-lost boundary matches and late frames are distinct. PCM bytes include existing bidirectional framing; total traffic also includes compact payload, modeled feature headers and stream markers, excluding USB link-layer overhead.

**Primary validation results**

| Policy / c / seed | Epoch | Timely / ordinary F1 | Event micro / macro F1 | Mean / p95 ms | REPORT / WAIT / REFINE | PCM / total wire bytes | Late / lost TP | Limits |
|---|---|---|---|---|---|---|---|---|
| 0.02 / 2026 | 2 | 37.850% / 37.850% | 29.923% / 15.138% | 792.3 / 1020.0 | 17544 / 2036 / 0 | 0 / 2,615,215 | 0 / 0 | True |
| 0.02 / 2027 | 9 | 37.351% / 37.351% | 30.409% / 15.382% | 753.7 / 1020.0 | 18328 / 1252 / 0 | 0 / 2,615,215 | 0 / 0 | True |
| 0.02 / 2028 | 5 | 37.607% / 37.607% | 30.588% / 15.503% | 816.3 / 1148.0 | 17824 / 1756 / 0 | 0 / 2,615,215 | 0 / 0 | True |
| 0.005 / 2026 | 4 | 37.477% / 37.477% | 30.403% / 15.696% | 1018.7 / 1340.0 | 16035 / 3545 / 0 | 0 / 2,615,215 | 0 / 0 | False |
| 0.005 / 2027 | 1 | 38.095% / 38.095% | 29.854% / 15.298% | 894.9 / 1148.0 | 16571 / 3009 / 0 | 0 / 2,615,215 | 0 / 0 | False |
| 0.005 / 2028 | 1 | 38.340% / 38.340% | 30.261% / 15.476% | 917.8 / 1212.0 | 16625 / 2943 / 12 | 102,737 / 2,717,952 | 0 / 0 | False |

**Latency-constrained alternatives**

| Policy / c / seed | Epoch | Timely / ordinary F1 | Event micro / macro F1 | Mean / p95 ms | REPORT / WAIT / REFINE | PCM / total wire bytes | Late / lost TP | Limits |
|---|---|---|---|---|---|---|---|---|
| 0.02 / 2026 | 2 | 37.850% / 37.850% | 29.923% / 15.138% | 792.3 / 1020.0 | 17544 / 2036 / 0 | 0 / 2,615,215 | 0 / 0 | True |
| 0.02 / 2027 | 9 | 37.351% / 37.351% | 30.409% / 15.382% | 753.7 / 1020.0 | 18328 / 1252 / 0 | 0 / 2,615,215 | 0 / 0 | True |
| 0.02 / 2028 | 5 | 37.607% / 37.607% | 30.588% / 15.503% | 816.3 / 1148.0 | 17824 / 1756 / 0 | 0 / 2,615,215 | 0 / 0 | True |

The primary and constrained rows may select the same checkpoint. Identical epoch identities share saved complete replays, with both selectors retained in the comparison manifest. Every visited epoch, including infeasible and unsuccessful epochs, remains in training.jsonl and its own checkpoint.

**Three-seed mean ± sample standard deviation**

| Coefficient / selector | Seeds | Timely F1 % | Ordinary F1 % | Event F1 % | Mean ms | p95 ms | PCM bytes/recording |
|---|---|---|---|---|---|---|---|
| 0.02 / primary | 3 | 37.603 ± 0.249 | 37.603 ± 0.249 | 30.307 ± 0.344 | 787.442 ± 31.586 | 1062.667 ± 73.901 | 0.000 ± 0.000 |
| 0.02 / constrained | 3 | 37.603 ± 0.249 | 37.603 ± 0.249 | 30.307 ± 0.344 | 787.442 ± 31.586 | 1062.667 ± 73.901 | 0.000 ± 0.000 |
| 0.005 / primary | 3 | 37.971 ± 0.445 | 37.971 ± 0.445 | 30.172 ± 0.285 | 943.825 ± 65.887 | 1233.333 ± 97.762 | 249.968 ± 432.958 |
| 0.005 / constrained | 0 | No feasible checkpoint | — | — | — | — | — |

All seeds are separate trained policies; these means do not describe an ensemble. Sample SD quantifies optimizer/initialization variability conditional on one fixed experience buffer. Complete action-frequency, traffic, late-frame and event-macro statistics are also retained in comparison.json / comparison.csv.

| Coefficient | REPORT % mean ± SD | WAIT % mean ± SD | REFINE % mean ± SD |
|---|---|---|---|
| 0.02 | 91.413 ± 2.029 | 8.587 ± 2.029 | 0.000 ± 0.000 |
| 0.005 | 83.812 ± 1.666 | 16.168 ± 1.686 | 0.020 ± 0.035 |

**Frozen validation comparators**

| Policy / c / seed | Epoch | Timely / ordinary F1 | Event micro / macro F1 | Mean / p95 ms | REPORT / WAIT / REFINE | PCM / total wire bytes | Late / lost TP | Limits |
|---|---|---|---|---|---|---|---|---|
| REPORT | — | 35.777% / 35.777% | 26.993% / 13.202% | 700.4 / 828.0 | 19580 / 0 / 0 | 0 / 2,615,215 | 0 / 0 | True |
| Guarded-no-PCM | — | 38.557% / 38.557% | 30.655% / 17.042% | 821.9 / 1340.0 | 18315 / 1265 / 0 | 0 / 2,615,215 | 0 / 0 | True |
| V1-2000 | — | 37.850% / 37.850% | 29.923% / 15.138% | 792.3 / 1020.0 | 17544 / 2036 / 0 | 0 / 2,615,215 | 0 / 0 | True |
| V5-2026 | 25 | 38.431% / 38.431% | 30.918% / 16.887% | 819.9 / 1017.7 | 17855 / 1594 / 131 | 1,119,054 / 3,734,269 | 0 / 0 | True |
| V5-2027 | 25 | 38.414% / 38.414% | 30.636% / 16.144% | 817.6 / 1017.7 | 17826 / 1631 / 123 | 1,050,842 / 3,666,057 | 0 / 0 | True |
| V5-2028 | 25 | 38.384% / 38.384% | 30.784% / 16.180% | 818.2 / 1017.7 | 17827 / 1628 / 125 | 1,067,932 / 3,683,147 | 0 / 0 | True |
| V6-3-2026 | 1 | 38.362% / 38.362% | 29.952% / 15.172% | 797.3 / 1020.0 | 17625 / 1921 / 34 | 290,604 / 2,905,819 | 0 / 0 | True |
| V6-3-2027 | 9 | 38.466% / 38.466% | 30.515% / 16.109% | 800.6 / 1020.0 | 17585 / 1961 / 34 | 290,454 / 2,905,669 | 0 / 0 | True |
| V6-3-2028 | 16 | 38.229% / 38.229% | 30.145% / 15.315% | 799.7 / 1020.0 | 17599 / 1947 / 34 | 290,567 / 2,905,782 | 0 / 0 | True |

| Family | Timely F1 mean ± SD | Mean delay ± SD ms | PCM bytes/recording ± SD |
|---|---|---|---|
| V5- | 38.410% ± 0.024 pp | 818.6 ± 1.2 | 7877.9 ± 259.1 |
| V6-3- | 38.352% ± 0.119 pp | 799.2 ± 1.7 | 2120.7 ± 0.6 |

![Validation trade-offs](ECE-M202A-Project/output/controller_v1_1/validation_tradeoff.png)

**REFINE on/off and paired coefficient differences**

| Configuration | On / off timely F1 | On − off pp [95% CI] | Requests | On / off mean ms |
|---|---|---|---|---|
| 0.02/2026/primary | 37.850% / 37.850% | +0.000 [+0.000, +0.000] | 0 | 792.3 / 792.3 |
| 0.02/2026/constrained | 37.850% / 37.850% | +0.000 [+0.000, +0.000] | 0 | 792.3 / 792.3 |
| 0.02/2027/primary | 37.351% / 37.351% | +0.000 [+0.000, +0.000] | 0 | 753.7 / 753.7 |
| 0.02/2027/constrained | 37.351% / 37.351% | +0.000 [+0.000, +0.000] | 0 | 753.7 / 753.7 |
| 0.02/2028/primary | 37.607% / 37.607% | +0.000 [+0.000, +0.000] | 0 | 816.3 / 816.3 |
| 0.02/2028/constrained | 37.607% / 37.607% | +0.000 [+0.000, +0.000] | 0 | 816.3 / 816.3 |
| 0.005/2026/primary | 37.477% / 37.477% | +0.000 [+0.000, +0.000] | 0 | 1018.7 / 1018.7 |
| 0.005/2027/primary | 38.095% / 38.095% | +0.000 [+0.000, +0.000] | 0 | 894.9 / 894.9 |
| 0.005/2028/primary | 38.340% / 38.240% | +0.100 [-0.248, +0.559] | 12 | 917.8 / 918.9 |

Five of the six primary-selected controllers make no requests. Reduced-penalty seed 2028 makes 12 validation requests (102,737 PCM protocol bytes); masking REFINE reduces its timely F1 by 0.100 pp, with a paired interval spanning −0.248 to +0.559 pp. Its mean delay is slightly lower with REFINE because retrieval changes downstream WAIT decisions. This is a complete-policy effect and does not establish a consistent refinement advantage across seeds.

| Comparison: reduced − original coefficient | Timely F1 pp [95% CI] | Mean delay ms [95% CI] |
|---|---|---|
| primary/2026 | -0.373 [-2.105, +1.373] | +226.5 [+212.6, +240.1] |
| primary/2027 | +0.744 [-0.366, +1.868] | +141.2 [+127.5, +154.8] |
| primary/2028 | +0.733 [-0.485, +1.959] | +101.5 [+87.7, +116.2] |
| primary/mean | +0.368 [-0.464, +1.109] | +156.4 [+149.4, +163.6] |

| Three-seed DDQN mean | Vs original V1 pp [95% CI] | Vs REPORT | Vs guarded | Vs V5 mean | Vs V6-3 mean |
|---|---|---|---|---|---|
| 0.02 | -0.247 [-0.991, +0.467] | +1.825 [+0.759, +2.970] | -0.954 [-2.826, +1.107] | -0.807 [-2.032, +0.367] | -0.750 [-1.592, +0.059] |
| 0.005 | +0.121 [-0.861, +1.113] | +2.193 [+0.835, +3.539] | -0.586 [-2.354, +1.236] | -0.439 [-1.736, +0.878] | -0.381 [-1.449, +0.663] |

Intervals use 2,000 paired source-group bootstrap draws, seed 2026. Seed-mean differences average three separate pooled F1 values within each common resample; recordings are not triplicated as independent observations. These are descriptive intervals after repeated development-validation use, without multiplicity correction. No inferential claim about an untouched evaluation population is made.

![REFINE ablation and successor coverage](ECE-M202A-Project/output/controller_v1_1/refinement_and_coverage.png)

**Training population and reward ordering**

| Policy / c / seed | Epoch | Timely / ordinary F1 | Event micro / macro F1 | Mean / p95 ms | REPORT / WAIT / REFINE | PCM / total wire bytes | Late / lost TP | Limits |
|---|---|---|---|---|---|---|---|---|
| 0.02 / 2026 | 2 | 36.691% / 36.691% | 28.497% / 16.616% | 791.2 / 1020.0 | 82028 / 9667 / 0 | 0 / 12,247,267 | 0 / 0 | True |
| 0.02 / 2027 | 9 | 36.046% / 36.046% | 27.938% / 16.089% | 756.1 / 1020.0 | 85677 / 6018 / 0 | 0 / 12,247,267 | 0 / 0 | True |
| 0.02 / 2028 | 5 | 36.362% / 36.362% | 28.315% / 16.790% | 813.0 / 1148.0 | 83722 / 7973 / 0 | 0 / 12,247,267 | 0 / 0 | True |
| 0.005 / 2026 | 4 | 36.916% / 36.916% | 28.782% / 17.204% | 1018.4 / 1276.0 | 75110 / 16585 / 0 | 0 / 12,247,267 | 0 / 0 | False |
| 0.005 / 2027 | 1 | 37.009% / 37.009% | 28.880% / 16.834% | 890.4 / 1148.0 | 77772 / 13923 / 0 | 0 / 12,247,267 | 0 / 0 | False |
| 0.005 / 2028 | 1 | 37.319% / 37.319% | 29.298% / 17.501% | 909.2 / 1148.0 | 78154 / 13506 / 35 | 299,482 / 12,546,749 | 0 / 0 | False |
| REPORT | — | 34.991% / 34.991% | 26.667% / 15.377% | 700.4 / 828.0 | 91695 / 0 / 0 | 0 / 12,247,267 | 0 / 0 | True |
| Guarded-no-PCM | — | 36.841% / 36.941% | 28.822% / 17.587% | 837.4 / 1404.0 | 85460 / 6235 / 0 | 0 / 12,247,267 | 0 / 4 | False |
| V1-2000 | — | 36.691% / 36.691% | 28.497% / 16.616% | 791.2 / 1020.0 | 82028 / 9667 / 0 | 0 / 12,247,267 | 0 / 0 | True |

| Validation policy | Mean return at c=0.02 | Mean return at c=0.005 |
|---|---|---|
| c0.02-s2026-e2 | 1.419179 | 2.034604 |
| c0.02-s2027-e9 | 1.695428 | 2.052470 |
| c0.02-s2028-e5 | 1.166778 | 1.943295 |
| c0.005-s2026-e4 | -0.677124 | 1.455442 |
| c0.005-s2027-e1 | 0.529545 | 1.832440 |
| c0.005-s2028-e1 | 0.339125 | 1.795644 |
| REPORT | 1.977427 | 1.977427 |
| Guarded-no-PCM | 1.200690 | 2.014383 |
| V1-2000 | 1.419179 | 2.034604 |

Returns reconstruct full rollouts relative to their empty-event initial utility. Delay cost sums extra per-frame delay relative to immediate REPORT; it is not simply the mean reporting delay. Cross-coefficient rewards are different objectives, so both common anchors are shown. Training performance is descriptive and never used for checkpoint selection.

At c=0.005, the frozen V1 and guarded policies earn more return than immediate REPORT, confirming the earlier reward-alignment finding. Nevertheless, all three newly selected DDQNs earn less than REPORT under their own reduced-cost objective. Selection follows timely F1 rather than realized return, and offline bootstrapped learning is not guaranteed to maximize this surrogate. Thus the new experiment does not demonstrate successful reward optimization merely because two seeds improve F1.

**TD loss, Q values and stability**

| c / seed | Epochs / primary selected | First → last TD loss | Peak absolute Q | Selected legal Q p01 / p50 / p99 | Selected TD mean / SD |
|---|---|---|---|---|---|
| 0.02/2026 | 7 / 2 | 0.02746 → 0.05247 | 5.330 | -0.689 / 0.549 / 1.961 | 0.0018 / 0.2834 |
| 0.02/2027 | 14 / 9 | 0.02690 → 0.09699 | 8.091 | -0.646 / 2.005 / 4.192 | 0.0133 / 0.4165 |
| 0.02/2028 | 10 / 5 | 0.02731 → 0.06508 | 6.197 | -0.742 / 1.106 / 3.024 | -0.0264 / 0.3331 |
| 0.005/2026 | 9 / 4 | 0.02755 → 0.11234 | 8.606 | -0.300 / 1.761 / 3.548 | -0.0097 / 0.3551 |
| 0.005/2027 | 6 / 1 | 0.02721 → 0.09128 | 6.843 | -0.554 / 0.266 / 1.444 | 0.0105 / 0.2598 |
| 0.005/2028 | 6 / 1 | 0.02759 → 0.09280 | 7.302 | -0.458 / 0.354 / 1.471 | 0.0132 / 0.2595 |

Loss, Q values and targets remain finite. A rising TD loss under a moving bootstrapped target is not an independent supervised-fit convergence metric; the original run itself shows rising loss. Fixed 32,768-row diagnostics at every epoch retain legal Q distributions, target/TD distributions, greedy action counts, and supported/unsupported successor TD statistics by action. Diagnostic sampling does not consume the training RNG. Sampled gradient norms are also logged without gradient clipping or changed updates. The sparse support and gamma=1 bootstrap remain plausible limitations; these experiments do not establish a causal diagnosis of value overestimation.

![Training and Q diagnostics](ECE-M202A-Project/output/controller_v1_1/training_curves.png)

![Selected Q distributions](ECE-M202A-Project/output/controller_v1_1/selected_q_distributions.png)

**Limitations and decision**

The experiment isolates the delay coefficient and optimizer seed, conditional on the same imperfect offline buffer. It adds no exploration, successor-state coverage or representation. The original primary selector is preserved even when a selected policy exceeds the proposed aggregate latency limits; the secondary table supplies the constrained view without changing training. The fixed-rho utility is a surrogate for pooled F1 and remains imperfectly aligned even with reduced delay cost.

Validation has informed many previous versions. The internal test had already been reported before this new question, so motivation is not independent of historical evaluation; no new held-out selection or scoring occurs here. The public corpus remains reserved. Any future confirmatory use requires a separately frozen protocol, with all seeds retained.

The replay retains deterministic timing, per-recording budget/state resets, ordered EOF, finite coverage and one usable PCM request. Physical jitter, packet loss, sustained streaming and model-state integration are not newly evaluated. Nominal comparisons charge the existing hardware timing model; measured laptop controller times are stored separately and were not added to simulated time or used for selection. Model size and execution logic remain unchanged.

**Artifacts, preservation and reproduction**

Acceptance passed 12,462 complete recording-policy recounts, all selected-checkpoint rules, the 639 original experience-shard hashes and all prepared-buffer hashes. 26,824 prior output/cache files retain size and nanosecond modification time; 69 previous source/model/report hashes match. Held-out result contents were not opened for preservation checks. No commit or push was performed.

- [Protocol](ECE-M202A-Project/output/controller_v1_1/protocol.json), [reward audit](ECE-M202A-Project/output/controller_v1_1/reconstruction_audit.json), [trajectory replay check](ECE-M202A-Project/output/controller_v1_1/trajectory_replay_check.json).
- [Original-seed reproduction](ECE-M202A-Project/output/controller_v1_1/original_reproduction.json), [original training replay](ECE-M202A-Project/output/controller_v1_1/original_train_reproduction.json), [pilot](ECE-M202A-Project/output/controller_v1_1/pilot.log).
- [Complete metrics CSV](ECE-M202A-Project/output/controller_v1_1/comparison.csv), [comparisons / seed statistics / intervals](ECE-M202A-Project/output/controller_v1_1/comparison.json), [acceptance audit](ECE-M202A-Project/output/controller_v1_1/acceptance_audit.json).
- `output/controller_v1_1/buffer` stores shared original tensors and both reward arrays; `buffer_manifest.json` preserves source hashes/order; `behavior_paths` and `behavior_returns.json` preserve the telescoping evidence.
- `training/{coefficient}/{seed}` retains configurations, every epoch checkpoint, best primary/constrained and last checkpoints, optimizer/target/RNG state, and diagnostic logs. `evaluation/{train,validation}` retains every recording’s events, actions, request positions, report times and metrics.
- [Implementation](ECE-M202A-Project/learned_controller_v1_1/README.md).

```bash
cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project
export MPLCONFIGDIR="$PWD/cache/matplotlib"
export OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
./.conda/bin/python -u -m learned_controller_v1_1.run --stage prepare
./.conda/bin/python -u -m learned_controller_v1_1.audit --smoke
./.conda/bin/python -u -m learned_controller_v1_1.run --stage pilot
./.conda/bin/python -u -m learned_controller_v1_1.run --stage train
./.conda/bin/python -u -m learned_controller_v1_1.evaluate
./.conda/bin/python -u -m learned_controller_v1_1.analyze
./.conda/bin/python -u -m learned_controller_v1_1.audit
./.conda/bin/python -u -m learned_controller_v1_1.report
```

Completed stages reuse their artifacts. A partial training log is rejected instead of silently restarting with a different shuffle sequence. For a fresh reproduction, archive the entire V1.1 output to a separate location before running; preserve every earlier experiment. Individual full runs can be selected with `--coefficient 0.02|0.005 --seed 2026|2027|2028`.
