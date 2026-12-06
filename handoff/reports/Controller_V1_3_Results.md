# Controller V1.3 results

**Completed: bounded conservative rollout-based policy iteration.** Original V1 is preserved. No additional architecture, reward coefficient or action-threshold sweep was run; no internal-test or public recording was used.

**Finding: Retain original V1 and conclude controller development.**

| Round | Fitting population | Timely F1 % mean ± SD | Mean / p95 ms, seed means | PCM B/recording | Vs original V1 pp [95% CI] | Evidence screen |
|---|---|---|---|---|---|---|
| 1 | full | 38.383 ± 0.025 | 819.8 / 1084.0 | 3681.0 | +0.534 [-0.295, +1.351] | False |
| 2 | full | 38.457 ± 0.157 | 805.7 / 1084.0 | 5410.4 | +0.607 [-0.273, +1.489] | False |

Original V1 validation timely F1 is **37.850%**, mean/p95 **792.3/1020.0 ms**, with **zero PCM requests**. A gain that requires additional traffic is an accuracy–communication trade-off, not Pareto dominance. All intervals below are descriptive after repeated validation use and checkpoint selection.

Refreshing experiences adds **+0.074 [-0.573, +0.774] pp** over Round 1, with mean delay **-14.1 ms** and additional PCM **+1729.3 bytes/recording**. Requests rise from 59.0 to 86.7 per 137-recording evaluation. Supplementary event F1 changes by **-0.738 [-1.559, -0.081] pp**. The refresh therefore does not establish a convincing overall improvement: its boundary-F1 increment is uncertain, it uses more traffic, and its event score is lower. Both rounds meet latency limits but fail the declared paired-boundary-F1 evidence requirement.

**Why this experiment differs from the previous work**

V1 and the deadline sweep exposed sparse exact successor-history coverage and moving DDQN bootstrap targets. V3/V4 showed that fitting conditional action returns from a fixed continuation need not yield a good complete policy; reduced delay cost improved reward ordering but did not fully align it with pooled F1. V1.1 reproduced the original model exactly and found that retraining DDQN with lower delay cost failed the proposed mean-delay limit. V1.2 traded WAIT-derived accuracy for latency and showed nonmonotone effects from later state changes. V2/V5/V6 and the batch-selection, blending and verification reports also showed that privileged refinement headroom alone is insufficient evidence of deployable benefit.

V1.3 starts from the existing **2,000 ms seed-2026 epoch-2 V1**. It replaces bootstrapped target fitting with complete terminal-rollout advantages, then refreshes both states and continuation policy once. No third iteration follows the results. Previous reports were reviewed as historical context; no held-out outcome file, waveform or inference-cache shard was loaded for this experiment.

**Frozen implementation and deployment**

The original **61→128→128→3 ReLU MLP, 24,835 parameters** is retained, with its existing 61D causal observation and scaling. All layers are fine-tuned; there is no additional feature encoder, retrieval gate, score margin, policy mixture or ensemble at deployment. The controller chooses the largest score under the original legal-action mask, with REPORT→WAIT→REFINE tie order. One current network is deployed; the frozen anchor network is used only during fitting.

Audio models, DSP, firmware, large-CNN replacement operation, 4,096-sample/256 ms crop, ordered reporting, arrival draining, head/refinement timings, PCM expiry, 2,000 ms deadline and 9,000-byte additional PCM protocol cap are unchanged. REFINE remains subject to actual simulator availability, slack and one-request eligibility. No labels, rollout outcomes, unreceived future features or remaining duration enter the input.

Implementation is isolated in `learned_controller_v1_3`; all artifacts and cache extensions live in `output/controller_v1_3`. The three seeds **2026/2027/2028 start with exactly the same original weights**. They measure minibatch-order fine-tuning variability, not three independent original DDQN training runs. Each Round-2 seed starts from its own selected Round-1 weights.

**Protocol declared before fitting**

`protocol.json` and `started.json` freeze the method, safety thresholds and original checkpoint hash before target generation or fitting. Each round uses a four-epoch pilot on the existing stratified 96-recording training diagnostic subset. A qualifying full fit restarts from that round's initial checkpoint and uses all 639 training recordings; pilot updates are not silently carried into full training. All 137 validation recordings are replayed after each epoch.

The expansion screen requires all three finite/legal pilots, mean validation F1 no more than 0.5 pp below original V1, no seed more than 1 pp below it, each seed mean/p95 ≤900/1,450 ms, and each diagnostic-training F1 no more than 1 pp below original. These are degradation screens, deliberately looser than final operating limits. If Round 1 fails expansion, a bounded 96-recording Round 2 is still allowed unless any selected updated model loses more than 2 pp or exceeds 1,000/1,600 ms. Both decisions are saved; no threshold was changed after observing results.

Full fits use **Adam, learning rate 1e−5, batch 256, no weight decay, gradient norm clipping at 1, maximum 12 epochs, and four epochs without strict feasible validation-F1 improvement**. There is one fixed recipe, not a search. Updated checkpoints are selected by highest pooled timely F1 subject to mean ≤850 and p95 ≤1,400 ms; ties favor lower mean delay, fewer PCM bytes and earlier epoch. An unconstrained selector uses the same visited epochs without those two limits. Epoch-zero original/parent performance is retained separately, so falling back to it is not mislabeled as learned improvement. Missing feasible updated checkpoints would be reported explicitly.

**Complete-return advantages and loss**

At state history h, let b = π(h) be the frozen round-start policy's action. Every legal first action a is followed by that same frozen policy to recording end. The target is:

```text
U = 2 TP − rho (2 TP + FP + FN)
G(h,a;π) = U_final − U_empty
           − 0.005 * Σ_frame additional_delay_ms / 320
           − 0.05 * total_PCM_protocol_bytes / 9000
A(h,a;π) = G(h,a;π) − G(h,b;π)
rho = 0.3499098716997137
```

Common prefix utility and costs cancel in the difference. TP/FP/FN use the unchanged timely boundary scorer. Delay is accumulated relative to the original immediate-report frame time, not simply mean reporting latency. Rho remains the training-only immediate-REPORT reference; it is not recalibrated from validation. Complete outcomes, raw counts, costs, histories, masks and return differences are saved.

The model predicts relative advantages through `d_a = Qθ(s,a) − Qθ(s,b)`. For each state, the supervised term averages Smooth L1 with beta=0.1 over legal non-base actions; those state losses are averaged. States with no alternative contribute zero supervised loss. The preservation term is:

```text
L = mean_state mean_legal_a≠b SmoothL1_beta=.1(d_a − A_a)
    + 0.02 * mean_state KL(p_anchor || p_theta)
p = softmax(Q / 0.05), over legal actions only
```

The anchor is the frozen policy at the start of that round. Illegal actions have zero gradient; the loss is invariant to a common score shift. There is **no DDQN target network, Bellman bootstrap, discount bootstrap, positive-action reweighting or forced request quota**. The network retains arbitrary common score offsets; only relative scores define decisions. The KL is a conservative training regularizer, not a second deployed controller or a guarantee of monotonic policy improvement.

**State sampling, exact reuse and refreshed history coverage**

On each current-policy trajectory, states are sampled every fifth frame, at every selected WAIT/REFINE, and at the first/last frame. Additional histories follow one legal forced WAIT at the middle eligible position and forced REFINE at the 25th/75th eligible-position quantiles, then the frozen current policy. These exploration branches contribute the first subsequent state, every tenth frame and last state. Forced actions are only dataset exploration; evaluation policies never have a forced retrieval.

Round 1 checks V3's saved 61D prefix of the observation, mask, history ID, clock, refined frame and complete prefix against the reconstructed state. V3 includes V2-derived refinement outcomes. Because V3's continuation masks REFINE while original V1 permits all legal actions, their equality is **not assumed globally**: cheap full causal replay verifies every suffix action, event, request, report time and count before an old outcome is marked equivalent. Otherwise the actual full-policy outcome is retained. Cached frozen inference is reused throughout. The reported exact-reuse count therefore denotes fully verified saved-outcome equivalence, not that all corresponding simulator steps were skipped.

Round 2 never uses V1-continuation lookups. It executes the selected updated Round-1 policy and generates every legal branch with that same updated frozen continuation. It also retains every fourth sampled Round-1 history per recording: the earlier prefix is replayed exactly, and **all its targets are recomputed with the updated continuation**. Duplicate fresh/retained histories are removed. Mini-batches mix approximately 75% fresh and 25% retained states when both exist, with replacement for retained rows. No stale Round-1 return is presented as a Round-2 target.

The stronger new history fingerprint includes reporting times, events, requests, action prefix, clock, received prefix, refined index, hysteresis and EOF state. The legacy 64-bit V1 history ID omits parts of that prefix; its overlap statistic below is reported separately and is not used alone to authorize reuse.

| Targets | Recordings | States | Current-path sampled | Post-refinement | Retained | REPORT / WAIT / REFINE complete targets | Exact V3 matches | New full histories vs R1 | New current-path histories vs R1 | Absent legacy history IDs |
|---|---|---|---|---|---|---|---|---|---|---|
| round1 | 639 | 45472 | 28017 | 11983 | 0 | 45472 / 40545 / 33489 | 104374 | — | — | 37238 |
| round2/2026 | 639 | 55084 | 27241 | 26361 | 10582 | 55084 / 49346 / 28723 | 0 | 41782 | 24763 | 46242 |
| round2/2027 | 639 | 55255 | 27373 | 26452 | 10597 | 55255 / 49517 / 28803 | 0 | 42010 | 24955 | 46430 |
| round2/2028 | 639 | 55238 | 27334 | 26828 | 10618 | 55238 / 49505 / 28410 | 0 | 42060 | 24989 | 46432 |

Between **90.9% and 91.4%** of sampled Round-2 current-path histories are absent from the Round-1 target set under the complete fingerprint. This confirms substantial state-distribution change, rather than simply relabeling the same V1 trajectory. It is new history coverage on existing recordings, not additional independent audio.

All legal alternatives at each sampled state have complete outcomes, including WAIT and REFINE where available. This removes bootstrap dependence at those states; it does not establish exhaustive history coverage or solve aliasing in the 61D observation. Two histories with identical inputs may still have different returns.

**Pilot and expansion results**

| Round | Seed | Pilot selected epoch | Validation timely F1 % | Mean/p95 ms | Requests | Family expanded |
|---|---|---|---|---|---|---|
| 1 | 2026 | 4 | 37.601 | 847.2/1084.0 | 11 | True |
| 1 | 2027 | 4 | 37.601 | 847.3/1084.0 | 11 | True |
| 1 | 2028 | 4 | 37.601 | 847.9/1084.0 | 11 | True |
| 2 | 2026 | 3 | 38.821 | 822.2/1084.0 | 95 | True |
| 2 | 2027 | 3 | 38.725 | 824.4/1084.0 | 95 | True |
| 2 | 2028 | 1 | 38.673 | 836.3/1084.0 | 97 | True |

Pilot results remain visible even if a full fit performs worse. Full fitting does not select between pilot and full weights using validation; the predeclared expansion determines the final population.

**Selected complete-recording validation policies**

Each row is an updated model; all seeds are shown. Boundary and supplementary event F1 are percentages. Communication includes the compact feature stream in total wire bytes.

| Round | Seed | Selector | Epoch | Timely / ordinary F1 | Event F1 | Mean / p95 ms | REPORT / WAIT / REFINE | PCM / total wire bytes | Useful-request precision | Mean return | Limits |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2026 | constrained | 1 | 38.369 / 38.369 | 31.361 | 818.4 / 1084.0 | 17534 / 1987 / 59 | 504,308 / 3,119,523 | 22.03% | 2.012263 | True |
| 1 | 2026 | unconstrained | 1 | 38.369 / 38.369 | 31.361 | 818.4 / 1084.0 | 17534 / 1987 / 59 | 504,308 / 3,119,523 | 22.03% | 2.012263 | True |
| 1 | 2027 | constrained | 1 | 38.369 / 38.369 | 31.361 | 821.4 / 1084.0 | 17496 / 2025 / 59 | 504,308 / 3,119,523 | 22.03% | 2.005619 | True |
| 1 | 2027 | unconstrained | 1 | 38.369 / 38.369 | 31.361 | 821.4 / 1084.0 | 17496 / 2025 / 59 | 504,308 / 3,119,523 | 22.03% | 2.005619 | True |
| 1 | 2028 | constrained | 1 | 38.413 / 38.413 | 31.392 | 819.6 / 1084.0 | 17518 / 2003 / 59 | 504,289 / 3,119,504 | 20.34% | 2.014690 | True |
| 1 | 2028 | unconstrained | 1 | 38.413 / 38.413 | 31.392 | 819.6 / 1084.0 | 17518 / 2003 / 59 | 504,289 / 3,119,504 | 20.34% | 2.014690 | True |
| 2 | 2026 | constrained | 1 | 38.281 / 38.281 | 30.709 | 806.9 / 1084.0 | 18014 / 1478 / 88 | 752,650 / 3,367,865 | 13.64% | 2.017816 | True |
| 2 | 2026 | unconstrained | 1 | 38.281 / 38.281 | 30.709 | 806.9 / 1084.0 | 18014 / 1478 / 88 | 752,650 / 3,367,865 | 13.64% | 2.017816 | True |
| 2 | 2027 | constrained | 1 | 38.510 / 38.510 | 30.512 | 804.8 / 1084.0 | 18042 / 1451 / 87 | 744,057 / 3,359,272 | 16.09% | 2.051915 | True |
| 2 | 2027 | unconstrained | 1 | 38.510 / 38.510 | 30.512 | 804.8 / 1084.0 | 18042 / 1451 / 87 | 744,057 / 3,359,272 | 16.09% | 2.051915 | True |
| 2 | 2028 | constrained | 1 | 38.580 / 38.580 | 30.678 | 805.4 / 1084.0 | 18029 / 1466 / 85 | 726,947 / 3,342,162 | 15.29% | 2.060798 | True |
| 2 | 2028 | unconstrained | 1 | 38.580 / 38.580 | 30.678 | 805.4 / 1084.0 | 18029 / 1466 / 85 | 726,947 / 3,342,162 | 15.29% | 2.060798 | True |

Constrained and unconstrained selectors can choose the same epoch and share behavior; both are retained. An unconstrained row is selected from the same stopped run, not from an extended independent fit. Action counts sum to 19,580 validation frame decisions; REFINE frame frequency is requests/19,580, while retrieval recording frequency is requests/137.

Across the selected updated policies, the maximum nominal late-frame count is 0, maximum deadline-lost boundary matches 0, and maximum invalid requests 0.

**Three-seed means and frozen comparators**

Means ± sample SD describe separate policies, not an ensemble. The average p95 below averages three policy p95 values; feasibility is enforced separately for each seed.

| Family | Timely F1 % | Ordinary F1 % | Event F1 % | Mean ms | p95 ms | PCM B/recording | Mean return | Feasible / 3 |
|---|---|---|---|---|---|---|---|---|
| R1/constrained/on | 38.383 ± 0.025 | 38.383 ± 0.025 | 31.371 ± 0.018 | 819.840 ± 1.497 | 1084.000 ± 0.000 | 3681.034 ± 0.080 | 2.011 ± 0.005 | 3 |
| R1/unconstrained/on | 38.383 ± 0.025 | 38.383 ± 0.025 | 31.371 ± 0.018 | 819.840 ± 1.497 | 1084.000 ± 0.000 | 3681.034 ± 0.080 | 2.011 ± 0.005 | 3 |
| R2/constrained/on | 38.457 ± 0.157 | 38.457 ± 0.157 | 30.633 ± 0.106 | 805.712 ± 1.050 | 1084.000 ± 0.000 | 5410.350 ± 95.508 | 2.044 ± 0.023 | 3 |
| R2/unconstrained/on | 38.457 ± 0.157 | 38.457 ± 0.157 | 30.633 ± 0.106 | 805.712 ± 1.050 | 1084.000 ± 0.000 | 5410.350 ± 95.508 | 2.044 ± 0.023 | 3 |
| V5-mean | 38.410 ± 0.024 | 38.410 ± 0.024 | 30.779 ± 0.141 | 818.568 ± 1.233 | 1017.704 ± 0.000 | 7877.927 ± 259.071 | 2.005 ± 0.005 | 3 |
| V6-3-mean | 38.352 ± 0.119 | 38.352 ± 0.119 | 30.204 ± 0.286 | 799.182 ± 1.728 | 1020.000 ± 0.000 | 2120.742 ± 0.570 | 2.071 ± 0.014 | 3 |
| V1.1/c0.02 | 37.603 ± 0.249 | 37.603 ± 0.249 | 30.307 ± 0.344 | 787.442 ± 31.586 | 1062.667 ± 73.901 | 0.000 ± 0.000 | 2.010 ± 0.059 | 3 |
| V1.2/c0.02 | 37.603 ± 0.249 | 37.603 ± 0.249 | 30.307 ± 0.344 | 787.442 ± 31.586 | 1062.667 ± 73.901 | 0.000 ± 0.000 | 2.010 ± 0.059 | 3 |
| V1.1/c0.005 | 37.971 ± 0.445 | 37.971 ± 0.445 | 30.172 ± 0.285 | 943.825 ± 65.887 | 1233.333 ± 97.762 | 249.968 ± 432.958 | 1.695 ± 0.208 | 0 |
| V1.2/c0.005 | 37.114 ± 0.187 | 37.114 ± 0.187 | 29.596 ± 0.654 | 808.022 ± 20.893 | 1105.333 ± 36.950 | 124.847 ± 165.140 | 1.900 ± 0.050 | 3 |

| Single policy | Timely/ordinary F1 % | Event F1 % | Mean/p95 ms | Requests | Total wire bytes | Return at .005 |
|---|---|---|---|---|---|---|
| V1-2000 | 37.850 | 29.923 | 792.3/1020.0 | 0 | 2,615,215 | 2.034604 |
| REPORT | 35.777 | 26.993 | 700.4/828.0 | 0 | 2,615,215 | 1.977427 |
| Guarded-no-PCM | 38.557 | 30.655 | 821.9/1340.0 | 0 | 2,615,215 | 2.014383 |

Original V1 means the single historical seed-2026 model. V1.1/c0.02 is the later three-seed original-penalty reproduction; V1.1/c0.005 is its reduced-delay counterpart. V1.2 uses the six previously selected feasible margin configurations. V5 uses all three frozen accuracy-only checkpoints, and V6-3 all three frozen 25% operating-point checkpoints. No comparator checkpoint or threshold is reselected here. Their saved **validation** replays use identical V1 arrival-draining and final-scoring mechanics. Individual comparator rows and useful-request precision are in the full CSV/JSON.

| Round | Vs V1 F1 pp [95% CI] | Vs V1 mean ms [95% CI] | Vs guarded F1 pp | Vs V5 mean F1 pp | Vs V6-3 mean F1 pp | Refreshed minus R1 F1 pp |
|---|---|---|---|---|---|---|
| 1 | +0.534 [-0.295, +1.351] | +27.557 [+23.494, +31.527] | -0.174 [-2.291, +2.126] | -0.026 [-1.067, +0.996] | +0.031 [-0.945, +0.979] | — |
| 2 | +0.607 [-0.273, +1.489] | +13.429 [+6.242, +20.222] | -0.100 [-2.160, +2.156] | +0.047 [-0.917, +1.055] | +0.105 [-0.803, +1.126] | +0.074 [-0.573, +0.774] |

Paired percentile intervals use 2,000 source-video-group resamples, seed 2026. Counts are pooled and frame quantiles recomputed within each resample. Seed-mean differences average three separately scored policies on the same draws. They are not adjusted for checkpoint selection, multiple comparisons or extensive prior validation reuse. They must not be treated as untouched-test confidence intervals.

**REFINE-enabled versus disabled**

The disabled run masks REFINE in the same selected network, retaining its learned REPORT/WAIT scores. It is a full causal replay, so downstream WAIT histories may change. No separate gate or backbone substitution is used.

| Round | Seed | On / off timely F1 % | On − off pp [95% CI] | On / off mean ms | On / off return | Useful / harmful / neutral requests | Precision |
|---|---|---|---|---|---|---|---|
| 1 | 2026 | 38.369 / 37.742 | +0.626 [-0.058, +1.446] | 818.4 / 804.5 | 2.012263 / 1.986837 | 13 / 7 / 39 | 22.03% |
| 1 | 2027 | 38.369 / 37.742 | +0.626 [-0.058, +1.446] | 821.4 / 807.7 | 2.005619 / 1.979723 | 13 / 7 / 39 | 22.03% |
| 1 | 2028 | 38.413 / 37.785 | +0.627 [-0.093, +1.480] | 819.6 / 805.9 | 2.014690 / 1.988845 | 12 / 7 / 40 | 20.34% |
| 2 | 2026 | 38.281 / 37.949 | +0.332 [-0.387, +1.115] | 806.9 / 781.0 | 2.017816 / 2.065959 | 12 / 11 / 65 | 13.64% |
| 2 | 2027 | 38.510 / 37.992 | +0.518 [-0.280, +1.359] | 804.8 / 779.4 | 2.051915 / 2.074745 | 14 / 11 / 62 | 16.09% |
| 2 | 2028 | 38.580 / 37.949 | +0.632 [-0.197, +1.522] | 805.4 / 780.0 | 2.060798 / 2.068107 | 13 / 10 / 62 | 15.29% |

Primary useful-request precision counts retrieved recordings whose substitution with their own REFINE-disabled outcome reduces pooled validation timely F1. It holds all other recordings fixed. This is a complete-policy ablation, not an assertion that each request independently causes the gain; it includes downstream decision changes. No-request policies have undefined precision, not zero precision.

**Do the updated actions improve actual decisions?**

Separate diagnostics sample every tenth actually visited frame plus every selected REFINE on the first 16 immutable validation records. Every legal action is then completed using that selected controller, including post-refinement states. These diagnostic targets never enter fitting or checkpoint selection. The parent action is queried on exactly the same current history; both alternatives share the new controller as continuation.

| Controller | States | Post-refinement | Changed vs parent | Improving changes | Harming changes | Mean gain vs parent action | Mean regret vs best action | Return-beneficial requests | Sampled missed REFINE |
|---|---|---|---|---|---|---|---|---|---|
| R1-2026-constrained | 234 | 36 | 19 | 2 | 17 | 0.002174 | 0.129011 | 0/4 | 37 |
| R1-2027-constrained | 234 | 36 | 20 | 2 | 18 | 0.002153 | 0.126743 | 0/4 | 36 |
| R1-2028-constrained | 234 | 36 | 20 | 1 | 19 | -0.000817 | 0.128964 | 0/4 | 37 |
| R2-2026-constrained | 241 | 43 | 20 | 2 | 18 | -0.011760 | 0.185627 | 0/12 | 52 |
| R2-2027-constrained | 240 | 43 | 15 | 3 | 12 | -0.008397 | 0.153151 | 0/11 | 47 |
| R2-2028-constrained | 239 | 39 | 14 | 4 | 10 | 0.005904 | 0.175530 | 1/10 | 51 |

On this bounded actual-policy diagnostic, more changed decisions lose return than gain it for every seed and round. The magnitude of a few gains can outweigh many small losses, so action counts alone are insufficient; mean return differences are shown. Round 2 does not show consistent positive sampled advantage over its parent despite much greater training-history coverage. This is a diagnostic limitation of the learned decisions, not evidence that the simulator lacks refinement headroom.

Return-beneficial requests in this diagnostic must beat both legal REPORT/WAIT alternatives, which may themselves lead to a later retrieval. This differs from the whole-validation F1-based on/off precision above. Counts apply only to sampled states in 16 recordings; they are not an exhaustive oracle or representative population estimate. Complete recording metrics, rather than this retrospective action diagnostic or training loss, determine the policy comparison.

![Coverage and changed decisions](ECE-M202A-Project/output/controller_v1_3/coverage_and_decisions.png)

**Training stability and correctness**

| Round | Seed | Epochs | First → last total loss | Last KL | Weight L2 from round start | Last max |score| | Training state decisions changed | Mean selected target advantage |
|---|---|---|---|---|---|---|---|---|
| 1 | 2026 | 5 | 0.129595 → 0.087837 | 0.098616 | 0.38212 | 2.92821 | 16.78% | 0.001144 |
| 1 | 2027 | 5 | 0.129546 → 0.087838 | 0.098773 | 0.38206 | 2.92669 | 16.76% | 0.001217 |
| 1 | 2028 | 5 | 0.129074 → 0.087840 | 0.098881 | 0.38152 | 2.92857 | 16.86% | 0.001176 |
| 2 | 2026 | 5 | 0.077804 → 0.075918 | 0.027714 | 0.31750 | 2.78077 | 15.31% | 0.001452 |
| 2 | 2027 | 5 | 0.078003 → 0.075149 | 0.029219 | 0.32044 | 2.76434 | 15.65% | 0.001413 |
| 2 | 2028 | 5 | 0.077706 → 0.075056 | 0.027568 | 0.31774 | 2.76847 | 15.69% | 0.001505 |

All losses, scores and gradient norms remained finite. A reduction in supervised error is not proof of better complete-recording F1; the curves expose any divergence. Every epoch checkpoint, optimizer state, validation trace, supervised/KL loss and action-change diagnostic is saved.

The small correctness pilot independently reconstructs **394** complete outcomes with maximum return error **2.22e-15**, and verifies complete-trajectory telescoping for six training rollouts, including retrieved paths. Loss tests check shift invariance, gradient direction and zero illegal-action gradients. Original V1 reproduces all **137** saved validation event/request/action/timing/count traces exactly. Labels are inaccessible to action selection; the original observation/masks and frozen inference remain unchanged.

An independent refreshed-target check replays **24** complete branches from visited, post-retrieval and retained states using the actual updated continuation for all three seeds. It matches saved actions/events/times/counts and stepwise reward telescoping, with maximum error **8.88e-15**.

The final audit checks **338,940 unique-outcome entries within recording shards** and **519,387 legal complete-return targets**, prefix actions, source/checkpoint hashes, per-recording request/budget/ordering constraints and target arithmetic. Every target shard is training-only; validation provides full-policy selection and post-selection diagnostics only. Shared annotation/split manifests are parsed and restricted to the train/validation allowlist; no internal-test/public waveform, cache shard or result is used.

![Learning and rollout curves](ECE-M202A-Project/output/controller_v1_3/learning_curves.png)

![Validation trade-offs](ECE-M202A-Project/output/controller_v1_3/validation_tradeoff.png)

**Scoring, timing and remaining limitations**

Ordinary/timely boundary F1 pool TP/FP/FN with the original onset and offset collars. Timely matching requires reporting within 2,000 ms of the reference boundary. Supplementary event F1 requires both collars after coverage clipping and the existing offline closure convention; no online report is added. Mean/p95 pool finalization minus frame-end delays. Nominal late frames, lost boundary matches and invalid requests remain separate metrics in the CSV. The proposed 850/1,400 ms operating limits are stricter summary constraints, not changed action deadlines.

Total communication includes the compact payload, modeled feature headers/stream control, and PCM protocol traffic. USB link-layer overhead is excluded. Primary replay preserves the fixed calibrated hardware timing; measured Python policy computation is saved separately and is not fed back as noisy per-run latency. No physical Nano measurements were made. Per-recording resets, ordered EOF approximation, deterministic arrivals/contention and finite PCM availability remain simulator limitations.

Complete-rollout supervision removes bootstrapping at sampled state/action pairs and the refresh adds histories visited by the updated policy. It does not remove observation aliasing, sampling gaps, surrogate-reward/F1 mismatch or the next distribution shift caused by the final update. Round 2 still evaluates actions with its frozen Round-1 continuation; the final Round-2 policy can make different later choices. No unbounded iteration was attempted to chase that shift.

The 96-recording diagnostic subset and 137-recording validation partition have been reused throughout development. Three fine-tuning seeds do not supply new data or independent DDQN initializations. The declared evidence screen requires all seeds feasible, at least two nonnegative, seed-mean gain ≥0.1 pp and a paired lower bound above zero; passing it would still be development evidence with an explicit traffic cost, not external confirmation.

**Final decision:** Retain original V1 and conclude controller development. Both rounds and unsuccessful epochs are preserved. No further reward, threshold, architecture or policy-iteration sweep is launched.

**Artifacts and reproduction**

The new implementation is `ECE-M202A-Project/learned_controller_v1_3/`. Artifacts are `ECE-M202A-Project/output/controller_v1_3/`: frozen protocol/start time, correctness tests, exact 96-recording list, full state/target arrays, compressed complete outcomes and prefix identities, both expansion decisions, per-epoch checkpoints/optimizer states and traces, selected REFINE-on/off evaluations, sampled actual-policy diagnostics, CSV/JSON comparisons, paired bootstrap draws/statistics, plots, logs and the preservation audit.

The audit verifies **56,790 prior artifact metadata entries** and **126 previous source/model/report hashes**, plus the original checkpoint and split hash. No previous implementation, result or checkpoint is overwritten. No commit or push is performed.

From `ECE-M202A-Project`:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/cache/matplotlib"
.conda/bin/python -u -m learned_controller_v1_3.run
.conda/bin/python -u -m learned_controller_v1_3.check_refresh
.conda/bin/python -u -m learned_controller_v1_3.evaluate
.conda/bin/python -u -m learned_controller_v1_3.analyze
.conda/bin/python -u -m learned_controller_v1_3.audit
.conda/bin/python -u -m learned_controller_v1_3.plots
.conda/bin/python -u -m learned_controller_v1_3.report
```

Commands reuse completed shards/checkpoints and enforce their frozen protocol identities. Full fitting is conditional on the saved safety screens. For an independent clean reproduction use a separate output workspace and preserve this run. [All selected models and comparators](ECE-M202A-Project/output/controller_v1_3/comparison.csv), [paired comparisons and request diagnostics](ECE-M202A-Project/output/controller_v1_3/comparison.json), [history coverage and preservation audit](ECE-M202A-Project/output/controller_v1_3/audit.json).
