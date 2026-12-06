# Controller V5 results

Direct recording-level policy optimization · frozen V1 REPORT/WAIT backbone · validation only

**Completed:** saved-outcome communication diagnostic; six full training runs (two objectives × three seeds); probability, gradient and causal-input checks; a small pilot; complete validation replay and lookup equivalence; matched-traffic uncertainty/random controls; REFINE-disabled and overhead evaluations; preservation audit. No internal-test or public-evaluation recordings were loaded or evaluated.

Accuracy-only V5 achieves **38.41% ± 0.024 percentage points** across three seeds, versus 37.85% for V1, 38.04% for V2-B-190, and 38.56% for guarded no-PCM. All selected policies satisfy the proposed 850/1,400 ms limits.

This is a repeatable validation gain over the frozen backbone, with substantial retrieval traffic. It does not establish superiority over guarded no-PCM or traffic-matched uncertainty retrieval. Source-group confidence intervals versus V1 include zero. Useful-request precision is approximately 22–23% for accuracy-only V5.

The communication-regularized variant averages **37.88%**. Two seeds select the no-refinement backbone; the third selects a high-traffic policy with only a small accuracy gain. The regularizer reduces stochastic acquisition strongly but does not reliably produce an intermediate deterministic traffic operating point.

**Design and preserved resources**

V5 uses one 190→128→128→1 MLP with ReLU hidden layers and a sigmoid output. At an eligible state before any request, hθ(s) is the conditional probability of issuing REFINE now. If a deterministic gate declines, the frozen V1 model chooses REPORT or WAIT. After a request, the same frozen backbone handles every subsequent decision. The original 2,000 ms deadline masks, PCM availability/expiry, 9,000-byte wire budget, hardware timings, audio models, DSP and firmware are unchanged.

The sole request payload is 8,192 bytes before framing; a second request cannot fit. Consequently, every no-request prefix follows the saved V1 backbone exactly, and every possible request has a complete V2 branch outcome with the correct refined continuation. This makes recording-level expectation exact within this policy family and simulator. It avoids V3/V4’s mismatch between a new REPORT/WAIT policy and a frozen-backbone continuation target.

Inputs preserve the 61 causal environment values, 128 current dequantized compact features normalized by the existing training-only scaler, and current frame time divided by fixed ten seconds. The model never receives annotations, TP/FP/FN, branch returns, future unreceived features, candidate count or remaining recording length. Candidate lengths are used only by the offline expectation calculation, not by the deployed model.

| Partition | Recordings | Eligible request positions | Complete outcomes including never |
|---|---:|---:|---:|
| train | 639 | 91,695 | 92,334 |
| validation | 137 | 19,580 | 19,717 |

The existing source-group partitions and 190-input scaler are reused unchanged. V2 arrays, features and full outcomes are hashed; V5 inputs are also checked for exact equality against the V3 backbone-path observations. No new training inference trajectory was generated. Synthetic audio is not added. Historical reuse of this real development corpus remains a limitation.

**Cheap communication-cost diagnostic, before fitting**

This diagnostic keeps delay price 0.005, training rho 0.3499098716997137 and all simulator constraints. For each saved complete outcome it evaluates G = ΔU − 0.005 D − cB/9000, where U=2TP−rho(2TP+FP+FN) and D sums extra per-frame reporting delay relative to immediate REPORT in units of 320 ms. Only c varies over 0.05, 0.025, 0.01 and 0. No communication-coefficient training sweep was launched.

A beneficial refinement here beats the saved never-refine backbone outcome for that recording. The reward oracle selects the highest-return legal complete outcome, abstaining on a tie with no request. It is privileged, label-dependent and not deployable. These oracle F1 values are measured from the selected complete outcomes; reward maximization is not generally the same as maximizing pooled F1.

| Partition | c | Positive candidates | Mean positive gain | Reward-oracle timely / ordinary F1 | Oracle bytes / requests | Mean / p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| train | 0.05 | 6,245 | 1.0513 | 43.77% / 43.77% | 3,396,436 / 397 | 801.2 / 1020.0 |
| train | 0.025 | 6,681 | 1.0054 | 43.77% / 43.77% | 3,456,322 / 404 | 801.1 / 1020.0 |
| train | 0.01 | 8,153 | 0.8366 | 43.77% / 43.77% | 3,653,278 / 427 | 800.8 / 1020.0 |
| train | 0 | 11,020 | 0.6271 | 43.77% / 43.77% | 4,244,713 / 496 | 800.6 / 1020.0 |
| validation | 0.05 | 1,533 | 0.9212 | 46.67% / 46.67% | 778,413 / 91 | 804.6 / 1020.0 |
| validation | 0.025 | 1,604 | 0.9034 | 46.67% / 46.67% | 795,504 / 93 | 804.4 / 1020.0 |
| validation | 0.01 | 2,029 | 0.7265 | 46.67% / 46.67% | 864,040 / 101 | 803.9 / 1020.0 |
| validation | 0 | 2,752 | 0.5438 | 46.67% / 46.67% | 915,484 / 107 | 803.9 / 1020.0 |

Training beneficial candidates increase from 6,245 to 11,020 as the communication price goes to zero. The mean positive gain decreases because many newly positive candidates have small benefits. Reward-oracle timely F1 is unchanged at 43.77% on training and 46.67% on validation across all four prices, while traffic grows. Thus reducing the communication price primarily admits more weak or delay-saving requests within these saved outcomes, rather than raising this measured accuracy ceiling.

For comparison with V4, the same price change is also applied to its saved three-action returns, using the actual single-request wire charge for every history. These state preferences include the alternative REPORT/WAIT continuation and are distinct from the V2 never-refine comparison above.

| c | Training best REPORT / WAIT / REFINE | Validation best REPORT / WAIT / REFINE | Training beneficial REFINE vs best REPORT/WAIT |
|---|---:|---:|---:|
| 0.05 | 96,168 / 1,644 / 5,866 | 20,345 / 353 / 1,442 | 5,866 |
| 0.025 | 95,793 / 1,625 / 6,260 | 20,287 / 351 / 1,502 | 6,260 |
| 0.01 | 94,501 / 1,583 / 7,594 | 19,949 / 341 / 1,850 | 7,594 |
| 0 | 92,143 / 1,530 / 10,005 | 19,293 / 332 / 2,515 | 10,005 |

An additional exact pooled-F1 oracle uses Dinkelbach iteration over the finite saved choice sets: at each iteration choose one outcome per recording maximizing 2TP−q(2TP+FP+FN), then update q to pooled F1. It reaches 43.77% training and 46.71% validation. Deadline and per-recording byte constraints apply; the aggregate latency limits are reported rather than included in this oracle search. Both oracle selections happen to meet the aggregate limits. They are diagnostic bounds for the frozen-backbone, single-request family, not predictions of attainable generalization.

![Communication sensitivity](ECE-M202A-Project/output/controller_v5/communication_sensitivity.png)

**Mathematical training objective**

For recording r, index its eligible positions by i=1,…,Kr and let hri=σ(fθ(sri)). The conditional model defines:

```text
P_r(first request at i) = h_ri × product_{j<i}(1 − h_rj)
P_r(never request)     = product_{j=1..Kr}(1 − h_rj)
sum_i P_r(i) + P_r(never) = 1
```

The never outcome is the saved no-refinement trajectory. All other outcomes execute REFINE at the chosen position and then the frozen backbone to EOF. If Kr=0, the never probability is exactly one. With saved complete counts T_ri, F_ri, N_ri and wire bytes B_ri, sum expected counts across the entire training partition:

```text
Tbar = sum_r sum_choice P_r(choice) × TP_r,choice
Fbar = sum_r sum_choice P_r(choice) × FP_r,choice
Nbar = sum_r sum_choice P_r(choice) × FN_r,choice
Bbar = sum_r sum_choice P_r(choice) × wire_bytes_r,choice

J_lambda = 2 Tbar / (2 Tbar + Fbar + Nbar) − lambda × Bbar / (9000 × recordings)
loss = −J_lambda
accuracy-only: lambda = 0
communication-regularized: lambda = 0.005
```

The two lambda values were declared in protocol.json and in the progress update before fitting. A full 9,000-byte request per recording would cost 0.005 F1, or half a percentage point. This coefficient is in F1 units and is not the 0.005 delay coefficient or any communication coefficient from the diagnostic reward. The primary training objective has no additive delay or fixed-rho utility term; deadline and byte legality remain hard constraints, and mean/p95 latency are constrained during validation selection.

This is the ratio of expected pooled counts, as requested. It is not the expectation of per-recording F1, an average of minibatch ratios, or generally the expectation of a finite-sample F1 ratio. No individual benefit regression, pairwise ranking loss, TD bootstrap or forced refinement quota is used.

Training makes one optimizer update per full-partition pass. A no-gradient pass obtains the pooled expected counts. The exact derivatives of the global ratio and byte term with respect to those four totals are then held fixed while each chunk of 64 complete recordings backpropagates its contribution. Parameters remain unchanged until every chunk has contributed. This chain-rule computation is mathematically equivalent to one full pooled computation graph and was checked against it with zero observed gradient difference on the pilot.

**Numerical behavior and training protocol**

First-request probabilities use float64 log survival: log P(i)=log h_i+Σj<i log(1−h_j), implemented through log-sigmoid and cumulative sums. Padding contributes no hazard. The model itself remains float32. The output weights start with standard deviation 0.001 and bias logit(0.01), so it initially explores a long no-request prefix instead of requesting immediately with probability 0.5 at every frame. The initial 1% hazard is per eligible position, not per recording.

Adam uses LR 0.001, full pooled gradients and norm clipping at 1. Runs allow up to 200 updates, evaluate validation every five updates plus the first, require at least 50 updates, and stop after eight stale validation checks. Seeds 2026/2027/2028 vary initialization; there is no minibatch sampling noise. Probability mass, never-request mass, hazard quantiles, near-saturation fraction, expected F1 and expected traffic are logged.

Tests cover the hand example h=(0.2,0.3), giving probabilities (never=0.56, first=0.20, second=0.24), empty and padded candidate lists, logits ±1,000, probability gradients, full-pool versus chunked gradients, original causal feature equality, annotation invisibility and unreceived-feature perturbations. No NaN or probability-mass failure occurred.

The initialization and log-space computation prevent immediate numerical collapse, but they do not guarantee non-saturated learned hazards. Late training does drive many probabilities near zero, particularly for the communication objective. That behavior is recorded as an optimization limitation rather than hidden by clipping probabilities, adding entropy bonuses or forcing requests.

**Validation selection and actual replay**

The fixed deterministic threshold grid is {0, .001, .0025, .005, .0075, .01, .015, .02, .03, .05, .075, .1, .2, .35, .5, .75, .9, .99, never}. The gate takes the first legal state with h>threshold; equality abstains. All 137 validation recordings are evaluated at every checkpoint/grid evaluation. Saved lookup is exact in this fixed-backbone policy family and is used for efficient selection. Every threshold of each selected checkpoint is then checked with actual full causal replay on all 137 recordings. Selected full event/action/time traces are also compared with the corresponding original V2 outcome, not only aggregate F1.

Constrained selection maximizes timely F1 subject to mean frame reporting delay ≤850 ms and p95 ≤1,400 ms. Ties prefer lower mean delay, fewer bytes, larger threshold and the earliest epoch. An unconstrained selector is saved over the same observed training run. Both selectors chose identical checkpoints and thresholds for all six runs: the proposed latency limits did not bind the selected V5 policies. All evaluated operating points, including unconstrained choices, are retained in validation_grid.csv.

| Variant | Seed | Updates / selected | Threshold | Timely / ordinary F1 | Mean / p95 ms | Wire bytes / requests | Useful request precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| accuracy | 2026 | 65 / 25 | 0.001 | 38.43% / 38.43% | 819.9 / 1017.7 | 1,119,054 / 131 | 22.90% |
| accuracy | 2027 | 65 / 25 | 0.001 | 38.41% / 38.41% | 817.6 / 1017.7 | 1,050,842 / 123 | 21.95% |
| accuracy | 2028 | 65 / 25 | 0.001 | 38.38% / 38.38% | 818.2 / 1017.7 | 1,067,932 / 125 | 23.20% |
| communication | 2026 | 50 / 1 | never | 37.85% / 37.85% | 792.3 / 1020.0 | 0 / 0 | — |
| communication | 2027 | 50 / 1 | never | 37.85% / 37.85% | 792.3 / 1020.0 | 0 / 0 | — |
| communication | 2028 | 60 / 20 | 0.001 | 37.95% / 37.95% | 816.4 / 1017.7 | 1,076,677 / 126 | 19.84% |

| Variant | Three-seed mean timely F1 ± sample SD | Mean bytes per recording | Mean frame delay across seeds ms |
|---|---:|---:|---:|
| accuracy | 38.41% ± 0.024 pp | 7877.9 | 818.6 |
| communication | 37.88% ± 0.057 pp | 2619.7 | 800.3 |

**Equivalent-mechanics baselines and REFINE isolation**

| Policy | Timely / ordinary F1 | Mean / p95 ms | Wire bytes | REPORT / WAIT / REFINE |
|---|---:|---:|---:|---:|
| REPORT | 35.78% / 35.78% | 700.4 / 828.0 | 0 | 19580/0/0 |
| V1 | 37.85% / 37.85% | 792.3 / 1020.0 | 0 | 17544/2036/0 |
| guarded | 38.56% / 38.56% | 821.9 / 1340.0 | 0 | 18315/1265/0 |
| V2-A-61 | 37.85% / 37.85% | 792.3 / 1020.0 | 0 | 17544/2036/0 |
| V2-A-190 | 37.96% / 37.96% | 792.9 / 1020.0 | 137,147 | 17540/2024/16 |
| V2-B-61 | 37.85% / 37.85% | 792.3 / 1020.0 | 8,574 | 17545/2034/1 |
| V2-B-190 | 38.04% / 38.04% | 795.5 / 1020.0 | 505,505 | 17547/1974/59 |
| uncertainty-0.15 | 37.80% / 37.80% | 819.9 / 1017.7 | 1,128,046 | 17843/1605/132 |

These are matched V1-environment mechanics, including V2’s separately verified REPORT and guarded-no-PCM traces, not the older legacy simulator. The standard uncertainty gate requests when min absolute signed hysteresis margin <0.15 and otherwise uses the frozen backbone. V2 rows retain their existing seed-2026 selections. All comparisons use the same 137 recordings.

REFINE-disabled V5 uses the same gate checkpoint but masks acquisition, and exactly recovers the frozen V1 backbone for every seed: 37.85% timely/ordinary F1, 792.3 ms mean, 1,020 ms p95 and zero PCM. Thus any V5 difference below is caused by allowing its learned acquisition schedule and the resulting backbone continuation, not by changing REPORT/WAIT logic.

| Variant | Seed | REFINE on/off F1 difference [95% interval], pp | vs V2-B-190 | vs guarded |
|---|---:|---:|---:|---:|
| accuracy | 2026 | +0.58 [-0.51, +1.76] | +0.39 [-0.84, +1.62] | -0.13 [-2.31, +2.15] |
| accuracy | 2027 | +0.56 [-0.50, +1.66] | +0.38 [-0.80, +1.50] | -0.14 [-2.37, +2.19] |
| accuracy | 2028 | +0.53 [-0.61, +1.66] | +0.35 [-0.89, +1.56] | -0.17 [-2.42, +2.12] |
| communication | 2026 | +0.00 [+0.00, +0.00] | -0.19 [-0.69, +0.20] | -0.71 [-2.68, +1.53] |
| communication | 2027 | +0.00 [+0.00, +0.00] | -0.19 [-0.69, +0.20] | -0.71 [-2.68, +1.53] |
| communication | 2028 | +0.10 [-0.80, +0.96] | -0.09 [-1.10, +0.90] | -0.61 [-2.71, +1.64] |

Intervals use 2,000 paired source-group bootstrap resamples, seed 2026. They describe the repeatedly used validation partition after model selection; they are not independent confirmation of a generalization gain. Ordinary-F1 intervals and full action frequencies are retained in JSON/CSV.

![Validation trade-off](ECE-M202A-Project/output/controller_v5/validation_tradeoff.png)

**Retrieval at comparable traffic**

For each selected V5 policy, the uncertainty threshold is calibrated solely to its validation wire-byte total. Random retrieval uses a constant causal request hazard until the first request, with five fixed random seeds (8101–8105); its hazard is calibrated to the same traffic target. Calibration sweeps score breakpoints and minimizes absolute byte difference, then lower traffic. It uses no F1, annotation or branch-benefit criterion. Random numbers are reproducible from recording identity and current frame, with no future length input. Actual comparator policies are replayed on every validation recording and checked against saved outcomes.

| Variant / seed | V5 F1 / bytes | Matched uncertainty F1 / bytes | Random F1 mean ± SD | Random byte range | Maximum absolute byte mismatch |
|---|---:|---:|---:|---:|---:|
| accuracy/2026 | 38.43% / 1,119,054 | 37.80% / 1,119,491 | 37.62% ± 0.179 pp | 1,120,197–1,120,517 | 1,463 |
| accuracy/2027 | 38.41% / 1,050,842 | 38.43% / 1,051,774 | 37.65% ± 0.180 pp | 1,052,079–1,052,363 | 1,521 |
| accuracy/2028 | 38.38% / 1,067,932 | 38.45% / 1,068,770 | 37.68% ± 0.204 pp | 1,069,075–1,069,454 | 1,522 |
| communication/2026 | 37.85% / 0 | 37.85% / 0 | 37.85% ± 0.000 pp | 0–0 | 0 |
| communication/2027 | 37.85% / 0 | 37.85% / 0 | 37.85% ± 0.000 pp | 0–0 | 0 |
| communication/2028 | 37.95% / 1,076,677 | 38.43% / 1,077,344 | 37.71% ± 0.207 pp | 1,077,628–1,077,990 | 1,313 |

Accuracy-only V5 exceeds the five-seed random mean at each matched traffic target. It is effectively tied with matched uncertainty for seeds 2027 and 2028; seed 2026 is better than its matched uncertainty operating point. Therefore the results do not establish a consistent advantage over the simple uncertainty heuristic at comparable traffic. Detailed paired comparisons, ordinary F1, latency, useful-request precision and each random seed are preserved in comparison.json/csv.

![Matched traffic](ECE-M202A-Project/output/controller_v5/matched_traffic.png)

**Useful requests and stochastic/deterministic mismatch**

A request is called useful when removing that single request, replacing that recording with its no-refinement backbone outcome while keeping every other recording unchanged, lowers pooled timely F1. This definition directly follows the V5 accuracy objective and is used only for retrospective diagnostics. Precision is useful requests divided by selected requests; it is undefined when no request is made. This is different from positive fixed-rho reward. Each request’s marginal pooled-F1 effect and net reward gain at delay=0.005, communication=0.05 are saved.

For accuracy-only seeds 2026/2027/2028, 30/131, 27/123 and 29/125 requests are useful by this definition. Retrieval usage is high, but most requests are neutral or harmful to pooled F1. REFINE is not forced by the loss or a quota; the low selected deterministic threshold produces this traffic.

| Variant / seed | Selected stochastic train / validation F1 | Selected train never probability | Selected train near-saturation fraction | Last-update train never probability / near-saturation fraction |
|---|---:|---:|---:|---:|
| accuracy/2026 | 36.70% / 37.82% | 88.12% | 4.51% | 70.83% / 62.14% |
| accuracy/2027 | 36.70% / 37.83% | 90.04% | 4.82% | 79.94% / 67.45% |
| accuracy/2028 | 36.70% / 37.82% | 89.35% | 5.40% | 78.09% / 67.19% |
| communication/2026 | 36.52% / 37.76% | 24.21% | 0.00% | 100.00% / 94.46% |
| communication/2027 | 36.52% / 37.76% | 24.24% | 0.00% | 100.00% / 95.83% |
| communication/2028 | 36.68% / 37.85% | 92.89% | 0.16% | 100.00% / 97.82% |

At the selected accuracy-only checkpoints, mean stochastic training never-request probability is high, while threshold 0.001 yields requests on most validation recordings. Training optimizes the stochastic distribution; a deterministic threshold changes that distribution. The validation threshold is therefore an operating-point selection, not proof that the stochastic objective and deployed policy are identical.

Late accuracy-only training reaches approximately 62–67% near-zero hazards; regularized runs reach roughly 94–98%, and mean never-request probability is above 99.99%. These are finite probabilities, not NaNs or missing probability mass. Selected accuracy-only checkpoints occur earlier, with only a few percent of hazards below 1e−6. Still, vanishing-gradient/abstention behavior and the fixed threshold grid limit what can be concluded about convergence. No post hoc entropy bonus, probability floor, forced quota, regularization sweep or architecture change was applied.

![Training and probability behavior](ECE-M202A-Project/output/controller_v5/training_probabilities.png)

**Latency, equivalence and preservation checks**

| Variant / seed | Measured observation/selection p95 ms | Overhead timely F1 | Overhead mean / p95 ms | Fits 850/1400? |
|---|---:|---:|---:|---|
| accuracy/2026 | 0.0476 | 38.43% | 820.1 / 1017.8 | yes |
| accuracy/2027 | 0.0495 | 38.41% | 817.7 / 1017.8 | yes |
| accuracy/2028 | 0.0490 | 38.38% | 818.3 / 1017.8 | yes |
| communication/2026 | 0.0302 | 37.85% | 792.4 / 1020.0 | yes |
| communication/2027 | 0.0307 | 37.85% | 792.4 / 1020.0 | yes |
| communication/2028 | 0.0496 | 37.95% | 816.5 / 1017.8 | yes |

The audit verified 112,051 saved complete outcomes and 114 selected-checkpoint threshold settings on complete validation recordings. Maximum probability-sum error across selected models and both allowed partitions was 4.44e-16. Selected replay preserves exact events, requests, action sequences, scorer counts and finalization times (MAE-only comparison allows 1e−9 ms summation-order tolerance). No invalid requests or per-recording budget violations occurred. Mean/p95 latency and wire costs are measured from complete traces.

Preservation hashes passed for 15,421 previous-version files, plus frozen model/DSP/firmware provenance checks. No prior code, result or checkpoint was changed. The only implementation repair after training cast two diagnostic NumPy integer counts to Python integers for JSON output. It changed no input, target, gradient, policy or trained weight. The original source file and before/after hashes are saved; evaluation resumed without retraining.

**Limitations and decision on extra feature history**

- This exact optimization covers only the fixed V1 REPORT/WAIT backbone with at most one request. It does not optimize future WAIT decisions, multiple requests, or a different continuation policy.
- The frozen audio models, deterministic timing, finite coverage and ordered EOF assumptions remain. No new physical Nano calibration or deployment was performed.
- The stochastic objective and deterministic threshold policy can differ greatly in traffic. A smaller training cost is not guaranteed to select a lower-traffic deterministic controller when validation prioritizes F1.
- Low-probability saturation emerges later in optimization. Initialization, log-space arithmetic and exact gradients solve numerical/probability errors, but do not prove escape from local abstention solutions. The selected models are not claimed to be globally optimal.
- High request rates and approximately 22–23% useful-request precision leave a large gap to the privileged oracle. Validation results are competitive with a simple uncertainty threshold rather than consistently better.
- Both selection modes are reported, but all selected policies satisfy the latency limits. Their equality does not imply the limits never matter outside this restricted backbone family.
- The same development corpus and validation partition have been reused across versions. Seed variation measures initialization variability, not unseen-domain generalization. Internal-test and public-evaluation recordings were not accessed.

No recent-feature-history ablation was added. The current inputs already produce a consistent validation gain over V1, while the more immediate limitations are stochastic-to-deterministic conversion, acquisition cost, saturation and weak superiority over matched uncertainty. These results do not isolate missing recent history as the cause. The primary experiment is kept intact rather than adding representation changes after inspecting validation.

**Artifacts and reproduction**

- [Implementation and usage](ECE-M202A-Project/learned_controller_v5/README.md), [pre-fit protocol](ECE-M202A-Project/output/controller_v5/protocol.json).
- [communication sensitivity and oracle selections](ECE-M202A-Project/output/controller_v5/communication_diagnostic.json), [diagnostic CSV](ECE-M202A-Project/output/controller_v5/communication_diagnostic.csv).
- [all metrics, matched controls and paired intervals](ECE-M202A-Project/output/controller_v5/comparison.json), [comparison CSV](ECE-M202A-Project/output/controller_v5/comparison.csv), [all epoch/threshold candidates](ECE-M202A-Project/output/controller_v5/validation_grid.csv).
- [probability/gradient/causality checks](ECE-M202A-Project/output/controller_v5/correctness.json), [full audit and selected probability metrics](ECE-M202A-Project/output/controller_v5/acceptance_audit.json), [preservation audit](ECE-M202A-Project/output/controller_v5/preservation_audit.json).
- `data/{train,validation}` stores verified eligible 190-vectors, candidate frames and every complete outcome’s timely/ordinary counts, wire bytes, delays, actions and reward components. Original full event traces remain in the hashed V2 sidecars.
- `{accuracy,communication}/{2026,2027,2028}` stores configurations, training logs, initial probability diagnostics, best constrained/unconstrained and last optimizer checkpoints, complete replay/no-refinement/overhead traces, per-request diagnostics and all matched random/uncertainty outcomes.
- `epoch*_threshold_replay_checks.json` records actual-replay verification for every threshold of the selected checkpoint. Source manifests and the isolated serialization repair are retained. `pilot.log`, `worker_*.log`, `pipeline.log` and `audit.log` retain execution logs.

```bash
cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project
export MPLCONFIGDIR="$PWD/cache/matplotlib"
export OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
./.conda/bin/python -u -m learned_controller_v5.run --stage prepare
./.conda/bin/python -u -m learned_controller_v5.run --stage pilot
./.conda/bin/python -u -m learned_controller_v5.run --stage all
./.conda/bin/python scripts/audit_controller_v5.py
./.conda/bin/python scripts/report_controller_v5.py
```

Completed stages are reused. Evaluation can resume with `--stage evaluate` without fitting again. To reproduce from scratch, archive only the V5 output directory under a new name and rerun using the same prepared resources; preserve all previous versions. No commit or push was performed.
