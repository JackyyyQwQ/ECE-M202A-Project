# Controller overlooked directions: batch selection and partial feature refinement

**Completed: training-first diagnostics with frozen models and controllers; no new controller training.** Results are exploratory development evidence. Internal-test recordings/outcomes were not reevaluated or used for selection, and the public corpus remains reserved. The requested filename was truncated; this report uses `Controller_Overlooked_Directions.md`.

## Main findings and decision

**Neither direction establishes a robust improvement that warrants changing the frozen controller or refinement operation.** The two gaps in prior experimentation are now tested, with all unsuccessful settings retained.

**A — available positions contain useful headroom, but these simple scores do not reliably recover it.** On validation, combined selection achieves **37.892%** versus first crossing **37.801%**, a difference of **+0.091 [-0.530, +0.733] pp**. Temporal selection reaches **37.805%**. All make **132 requests**. Combined selection adds only **57 bytes** of framing and **0.85 ms** mean delay, so traffic does not explain the small difference. The paired interval includes zero; the no-request backbone is **37.850%**.

The restricted fixed-request oracle reaches **40.068%** over all 137 validation recordings while requesting on the same 132 recordings: **+2.267 [+1.489, +3.079] pp** over first crossing. It only chooses among up to five already-received candidates, while still enforcing ordered continuation and execution-time legality. This is a bounded opportunity gap. No A rule passed the training screen for the V5 or V6-3 families, so those families were not expanded to validation.

**B — damping reduced some training harm but did not generalize in the qualifying comparison.** Alpha=0.25 on the uncertainty trigger improved training F1 from **32.200%** to **32.931%**. Validation reversed that ordering: **37.396%** versus alpha=1 **37.801%**, **-0.406 [-1.211, +0.440] pp**. Both use identical positions and **1,128,046 PCM protocol bytes**. Charged alpha=0 reaches **37.217%**, distinct from the zero-traffic backbone.

Across every training candidate, alpha=1 has **963** beneficial opportunities and **39.968%** oracle F1, versus **543** and **35.849%** for alpha=0.25. Damping reduces harmful outcomes too, but also removes useful corrections. These results do not support a blanket claim that full replacement is unnecessarily disruptive.

Retain the existing frozen operation for evaluation. Batch-local candidate predictability remains a possible future research question, but the oracle alone does not justify another training run. No new learned controller, alpha selection based on validation, architecture sweep, or public/test confirmation was launched.

## What had and had not been tried

The review covered [P13-handoff.md](P13-handoff.md), [the December 3 progress report](Project_Progress_feasibility-checkpoint_2026-12-03.md), [V2](Controller_V2_Results.md), [V6](Controller_V6_Results.md), and [the final evaluation](Controller_Final_Evaluation.md), then searched executable code and experiment documentation.

| Existing work | Why it does not implement this experiment |
|---|---|
| `scripts/refine_sim.py` | Sorts recording-wide uncertainty scores in an older offline experiment with different normalization/budget/timing assumptions. Despite its historical “online-feasible” label, that complete-recording ordering is not a frozen-trigger, already-arrived five-frame choice. |
| `scripts/controller_sim.py` | Older tick-based simulator scans expiring positions and can retrieve multiple spans; it does not implement the requested batch-local choice on the current frozen V1 backbone. |
| `receiver/replay_controller_eval.py` | Implements first uncertainty crossing, replacement-span/context ablations and a label-based recording-wide position oracle. It does not implement the handoff’s deployable batch-local selection. |
| V2/V5 complete outcomes and V6 ranking | Supply all-position outcomes and retrospective ranking diagnostics; deployed gates still stop at the first legal threshold crossing. |
| Partial blending | No compact/large feature convex-mixture experiment was found. Existing replacement-width and longer-crop tests change different quantities. |

Both requested directions therefore required separate experiment adapters. Existing sources, results and checkpoints were preserved. New implementation: [controller_overlooked](ECE-M202A-Project/controller_overlooked/README.md).

## Frozen protocol and population

The pre-result [protocol](ECE-M202A-Project/output/controller_overlooked/protocol.json) retains the 2,000 ms deadline, 9,000-byte additional PCM budget, 4,096-sample/256 ms crop, 2-second ring, exact frozen hardware timing, causal DSP, chunk-local large-CNN normalization, feature coverage, source-group partitions, all model weights and training-only scalers. Training rho is **0.349909871699714**. The original reward is reconstructed for diagnosis only; no reward coefficient was changed.

Training uses the exact pre-existing **96-source, event-count-stratified diagnostic subset**. It has **13,770 eligible single-request positions**. V1’s frozen REPORT/WAIT backbone governs all other decisions both before and after retrieval. Seven existing triggers are tested: uncertainty <0.15, V5 accuracy-only seeds 2026/2027/2028 at 0.001, and V6-3 seeds 2026/2027/2028 at their original 25% validation-traffic thresholds. No trigger is recalibrated. Family means average three separate policy metrics, never predictions or favorable seeds.

The training screen was recorded before fitting or inspecting these results: at least 0.001 mean timely-F1 gain over the corresponding first-crossing/alpha=1 comparison; at least two of three learned seeds nonnegative; all mean/p95 delays ≤850/1,400 ms. Batch selection also requires request counts within max(1, 5% of the reference); partial blending must additionally match or beat the actual no-request backbone on average. The three partial alphas can qualify; alpha=0 and 1 are controls. Only qualifying family/configuration pairs expand to all 137 validation recordings, keeping every family seed. No validation-driven second pass or retuning is permitted. These are pragmatic screening criteria, not significance tests.

## Experiment A: one trigger snapshot, up to five candidates

At the original gate’s first legal crossing, candidates are frames i through i+4 intersected with already-arrived, unreported frames and current request legality. The set may cross a packet boundary if a backlog already exists; it never exceeds five frames. All candidate scores are computed **at this one instant** using the currently committed active-event flags. No later frame’s saved decision-state score or future hysteresis state is substituted.

- **Distance:** max(0, 1 − min_class |p − current hysteresis threshold| / 0.15). Thresholds are 0.5 when inactive and 0.3 when active.
- **Temporal:** the maximum absolute class probability change from the preceding frame at the current received prefix, or from the same frame at the immediately previous received prefix if it already existed there. Missing comparisons contribute zero.
- **Combined:** 0.5 × distance + 0.5 × temporal. These weights and scaling are fixed, not tuned. Ties choose the earliest frame.

If the selected frame is later, the frozen backbone finalizes intervening frames in order. At the selected frame, request legality is checked again. Expired requests are canceled without selecting a new target or retriggering; previously committed reports are immutable. Waiting can expose another packet before execution, which legitimately changes the execution state, but cannot change the already-selected target.

Every actual batch policy is replayed in full and compared with the exact corresponding V2 outcome. Reuse is accepted only when baseline histories/observations/masks/actions match and the complete events, requests, actions, times, counts and bytes agree. The restricted oracle chooses only from the original trigger-visible candidate set that remains legal when reached. A fixed-request version preserves each triggering recording’s request, while an optional version may abstain. Both use complete outcomes/labels and are diagnostic, never deployable scores.

## Experiment B: change only the feature contribution

`f_new = (1 − alpha) f_small + alpha f_large`, with alpha ∈ {0, 0.25, 0.5, 0.75, 1}. The mixture is applied to the original dequantized compact 128-vector and the existing normalized-chunk large-CNN 128-vector at exactly one selected frame. No second normalization, replacement-span change, crop change, model-weight change or DSP change is introduced. The unchanged BiGRU and backbone then complete the recording.

All five alphas use the same pre-request trajectory, legal frame, PCM crop, wire bytes, retrieval delay and contention model. Post-request REPORT/WAIT decisions may differ because probabilities differ; freezing those later actions would test a different controller. Alpha=1 uses the original prediction path and saved V2 outcomes exactly. The three intermediate settings require new BiGRU predictions only; cached compact/large features are reused.

**Alpha=0 is a charged retrieval control, not no retrieval.** It retains the compact vector but still charges the request and changes the arrival schedule. It can change later backbone decisions and boundary scores through timing alone. The genuine no-request backbone is separately reported everywhere.

The charged action also takes the place of whichever REPORT/WAIT action V1 would otherwise choose for that frame. Thus alpha=0 can change both immediate waiting and later context availability, even though no feature value changes. Its oracle headroom is scheduling headroom, not evidence of useful retrieved feature content.

## Scoring and oracle interpretation

Primary timely and ordinary boundary F1 retain the exact scorer: class/type-matched onset tolerance 200 ms and offset tolerance max(200 ms, 20% event duration), optimal one-to-one matching; timely reports must also arrive by the reference boundary plus 2,000 ms. Counts pool across recordings. Mean/p95 delay pools finalized frames. PCM bytes include request/data/end framing; the unchanged compact payload is 128 bytes per covered frame and is excluded from the additional-PCM columns.

Detection utility uses U=2TP−rho(2TP+FP+FN) with unchanged training rho. A beneficial opportunity means its complete count delta strictly increases pooled timely F1 against the fixed 639-training-recording no-request reference (1601/3507/2018 TP/FP/FN). Positive utility and positive training-reference F1 are both retained. Realized useful-request precision instead removes one selected request from the evaluated population while holding other recordings fixed. These definitions are not mixed.

The oracle maximizes the ratio of pooled timely counts exactly over each finite choice set using Dinkelbach iteration. This differs from V2’s per-recording fixed-rho utility oracle, so small differences from V2’s previously printed headroom are not model changes. Deadline and byte constraints remain enforced; 850/1,400 ms aggregate latency limits are reported, not constraints of the privileged oracle search. Paired F1 intervals use 2,000 source-group bootstrap draws, seed 2026, and are descriptive after development selection.

## Train results (96 recordings)

Actual no-request backbone: **32.873%** timely / **32.873%** ordinary F1; **789.7/1020.0 ms** mean/p95; zero PCM.

### A: causal policies, exact achieved traffic

| Trigger | Rule | Timely / ordinary F1 | Δ vs first, pp [95% CI] | Requests; moved / canceled | PCM bytes | Mean / p95 ms | Useful precision |
|---|---|---|---|---:|---:|---:|---:|
| Uncertainty-REFINE | combined | 32.371% / 32.371% | +0.171 [-0.287, +0.681] | 89; 39 / 0 | 760,712 | 815.8 / 1017.7 | 12.360% |
| Uncertainty-REFINE | distance | 32.175% / 32.175% | -0.024 [-1.077, +0.875] | 89; 43 / 0 | 760,712 | 815.9 / 1017.7 | 12.360% |
| Uncertainty-REFINE | first | 32.200% / 32.200% | +0.000 [+0.000, +0.000] | 89; 0 / 0 | 760,694 | 815.6 / 1017.7 | 13.483% |
| Uncertainty-REFINE | temporal | 32.619% / 32.619% | +0.419 [+0.079, +0.876] | 89; 33 / 0 | 760,695 | 816.0 / 1017.7 | 12.360% |
| V5-2026 | combined | 32.705% / 32.705% | -0.322 [-1.097, +0.417] | 91; 63 / 0 | 777,559 | 817.8 / 1017.7 | 12.088% |
| V5-2026 | distance | 33.029% / 33.029% | +0.001 [-0.418, +0.423] | 91; 25 / 0 | 777,518 | 818.2 / 1017.7 | 14.286% |
| V5-2026 | first | 33.028% / 33.028% | +0.000 [+0.000, +0.000] | 91; 0 / 0 | 777,518 | 818.5 / 1017.7 | 15.385% |
| V5-2026 | temporal | 32.804% / 32.804% | -0.223 [-1.050, +0.526] | 91; 65 / 0 | 777,559 | 818.1 / 1017.7 | 13.187% |
| V5-2027 | combined | 32.779% / 32.779% | -0.147 [-0.780, +0.381] | 88; 50 / 0 | 752,045 | 815.3 / 1017.7 | 11.364% |
| V5-2027 | distance | 33.079% / 33.079% | +0.152 [-0.148, +0.494] | 88; 19 / 0 | 752,024 | 815.4 / 1017.7 | 11.364% |
| V5-2027 | first | 32.927% / 32.927% | +0.000 [+0.000, +0.000] | 88; 0 / 0 | 752,024 | 815.8 / 1017.7 | 12.500% |
| V5-2027 | temporal | 32.779% / 32.779% | -0.147 [-0.806, +0.391] | 88; 54 / 0 | 752,045 | 815.9 / 1017.7 | 12.500% |
| V5-2028 | combined | 32.932% / 32.932% | -0.147 [-0.887, +0.475] | 85; 53 / 0 | 726,360 | 814.5 / 1017.7 | 12.941% |
| V5-2028 | distance | 33.131% / 33.131% | +0.051 [-0.470, +0.515] | 85; 21 / 0 | 726,358 | 814.8 / 1017.7 | 14.118% |
| V5-2028 | first | 33.079% / 33.079% | +0.000 [+0.000, +0.000] | 85; 0 / 0 | 726,339 | 814.7 / 1017.7 | 14.118% |
| V5-2028 | temporal | 32.982% / 32.982% | -0.097 [-0.823, +0.524] | 85; 57 / 0 | 726,360 | 815.0 / 1017.7 | 14.118% |
| V6-3-2026 | combined | 32.470% / 32.470% | -0.813 [-2.395, +0.258] | 21; 16 / 0 | 179,580 | 794.0 / 1020.0 | 4.762% |
| V6-3-2026 | distance | 32.722% / 32.722% | -0.561 [-2.134, +0.411] | 21; 11 / 0 | 179,580 | 794.4 / 1020.0 | 14.286% |
| V6-3-2026 | first | 33.283% / 33.283% | +0.000 [+0.000, +0.000] | 21; 0 / 0 | 179,544 | 794.2 / 1020.0 | 23.810% |
| V6-3-2026 | temporal | 32.519% / 32.519% | -0.764 [-2.307, +0.294] | 21; 15 / 0 | 179,562 | 794.0 / 1020.0 | 4.762% |
| V6-3-2027 | combined | 33.180% / 33.180% | -0.102 [-0.388, +0.162] | 18; 12 / 0 | 153,858 | 795.0 / 1020.0 | 27.778% |
| V6-3-2027 | distance | 33.282% / 33.282% | +0.000 [-0.140, +0.150] | 18; 6 / 0 | 153,858 | 794.8 / 1020.0 | 33.333% |
| V6-3-2027 | first | 33.282% / 33.282% | +0.000 [+0.000, +0.000] | 18; 0 / 0 | 153,840 | 794.7 / 1020.0 | 33.333% |
| V6-3-2027 | temporal | 33.180% / 33.180% | -0.102 [-0.388, +0.162] | 18; 9 / 0 | 153,858 | 794.9 / 1020.0 | 27.778% |
| V6-3-2028 | combined | 33.538% / 33.538% | -0.466 [-1.020, -0.047] | 25; 17 / 0 | 213,780 | 796.5 / 1020.0 | 36.000% |
| V6-3-2028 | distance | 33.794% / 33.794% | -0.209 [-0.538, +0.051] | 25; 12 / 0 | 213,780 | 796.5 / 1020.0 | 44.000% |
| V6-3-2028 | first | 34.003% / 34.003% | +0.000 [+0.000, +0.000] | 25; 0 / 0 | 213,780 | 796.5 / 1020.0 | 48.000% |
| V6-3-2028 | temporal | 33.486% / 33.486% | -0.517 [-1.069, -0.105] | 25; 13 / 0 | 213,780 | 796.6 / 1020.0 | 32.000% |

### A: restricted oracle, diagnostic only

| Trigger | First-crossing F1 | Fixed-request oracle F1; requests / bytes | Optional oracle F1; requests / bytes |
|---|---:|---|---|
| Uncertainty-REFINE | 32.200% | 34.434%; 89 / 760,713 | 34.817%; 25 / 213,666 |
| V5-2026 | 33.028% | 34.851%; 91 / 777,518 | 35.182%; 29 / 247,715 |
| V5-2027 | 32.927% | 34.633%; 88 / 752,024 | 35.016%; 27 / 230,662 |
| V5-2028 | 33.079% | 34.837%; 85 / 726,339 | 35.220%; 27 / 230,662 |
| V6-3-2026 | 33.283% | 33.641%; 21 / 179,544 | 33.744%; 5 / 42,718 |
| V6-3-2027 | 33.282% | 33.488%; 18 / 153,876 | 33.643%; 7 / 59,809 |
| V6-3-2028 | 34.003% | 34.056%; 25 / 213,780 | 34.109%; 13 / 111,139 |

![Batch-selection trade-off](ECE-M202A-Project/output/controller_overlooked/train_batch_selection.png)

### B: identical first-crossing positions across alpha

| Trigger | Alpha | Timely / ordinary F1 | Δ vs alpha=1, pp [95% CI] | Requests / PCM bytes | Mean / p95 ms | Δ detection utility | Useful precision |
|---|---:|---|---|---:|---:|---:|---:|
| Uncertainty-REFINE | 0 | 32.881% / 32.881% | +0.681 [-0.214, +1.823] | 89 / 760,694 | 815.0 / 1017.7 | -0.398 | 5.618% |
| Uncertainty-REFINE | 0.25 | 32.931% / 32.931% | +0.731 [-0.003, +1.683] | 89 / 760,694 | 815.6 / 1017.7 | +0.302 | 8.989% |
| Uncertainty-REFINE | 0.5 | 32.733% / 32.733% | +0.533 [-0.119, +1.388] | 89 / 760,694 | 815.2 / 1017.7 | -2.497 | 11.236% |
| Uncertainty-REFINE | 0.75 | 32.607% / 32.607% | +0.408 [-0.156, +1.177] | 89 / 760,694 | 815.2 / 1017.7 | -4.147 | 14.607% |
| Uncertainty-REFINE | 1 | 32.200% / 32.200% | +0.000 [+0.000, +0.000] | 89 / 760,694 | 815.6 / 1017.7 | -9.348 | 13.483% |
| V5-2026 | 0 | 32.831% / 32.831% | -0.196 [-0.966, +0.672] | 91 / 777,518 | 817.1 / 1017.7 | -1.098 | 5.495% |
| V5-2026 | 0.25 | 32.730% / 32.730% | -0.298 [-0.971, +0.387] | 91 / 777,518 | 818.0 / 1017.7 | -2.398 | 5.495% |
| V5-2026 | 0.5 | 32.979% / 32.979% | -0.049 [-0.633, +0.563] | 91 / 777,518 | 818.1 / 1017.7 | +1.101 | 9.890% |
| V5-2026 | 0.75 | 33.130% / 33.130% | +0.102 [-0.218, +0.499] | 91 / 777,518 | 818.6 / 1017.7 | +3.201 | 15.385% |
| V5-2026 | 1 | 33.028% / 33.028% | +0.000 [+0.000, +0.000] | 91 / 777,518 | 818.5 / 1017.7 | +1.901 | 15.385% |
| V5-2027 | 0 | 32.881% / 32.881% | -0.046 [-0.673, +0.604] | 88 / 752,024 | 815.3 / 1017.7 | -0.398 | 4.545% |
| V5-2027 | 0.25 | 32.681% / 32.681% | -0.246 [-0.798, +0.281] | 88 / 752,024 | 815.7 / 1017.7 | -3.098 | 4.545% |
| V5-2027 | 0.5 | 32.829% / 32.829% | -0.098 [-0.561, +0.351] | 88 / 752,024 | 815.9 / 1017.7 | -0.998 | 5.682% |
| V5-2027 | 0.75 | 32.979% / 32.979% | +0.052 [-0.223, +0.381] | 88 / 752,024 | 815.9 / 1017.7 | +1.101 | 10.227% |
| V5-2027 | 1 | 32.927% / 32.927% | +0.000 [+0.000, +0.000] | 88 / 752,024 | 815.8 / 1017.7 | +0.501 | 12.500% |
| V5-2028 | 0 | 33.133% / 33.133% | +0.053 [-0.681, +0.750] | 85 / 726,339 | 814.1 / 1017.7 | +2.902 | 5.882% |
| V5-2028 | 0.25 | 32.932% / 32.932% | -0.147 [-0.762, +0.435] | 85 / 726,339 | 814.7 / 1017.7 | +0.203 | 5.882% |
| V5-2028 | 0.5 | 33.082% / 33.082% | +0.002 [-0.464, +0.488] | 85 / 726,339 | 814.8 / 1017.7 | +2.302 | 8.235% |
| V5-2028 | 0.75 | 33.131% / 33.131% | +0.051 [-0.228, +0.384] | 85 / 726,339 | 814.9 / 1017.7 | +3.101 | 12.941% |
| V5-2028 | 1 | 33.079% / 33.079% | +0.000 [+0.000, +0.000] | 85 / 726,339 | 814.7 / 1017.7 | +2.501 | 14.118% |
| V6-3-2026 | 0 | 32.875% / 32.875% | -0.408 [-1.937, +0.595] | 21 / 179,544 | 793.6 / 1020.0 | -0.099 | 4.762% |
| V6-3-2026 | 0.25 | 33.079% / 33.079% | -0.203 [-1.057, +0.408] | 21 / 179,544 | 793.6 / 1020.0 | +2.501 | 9.524% |
| V6-3-2026 | 0.5 | 33.232% / 33.232% | -0.051 [-0.483, +0.323] | 21 / 179,544 | 793.8 / 1020.0 | +4.501 | 14.286% |
| V6-3-2026 | 0.75 | 33.486% / 33.486% | +0.204 [+0.000, +0.479] | 21 / 179,544 | 793.9 / 1020.0 | +7.901 | 23.810% |
| V6-3-2026 | 1 | 33.283% / 33.283% | +0.000 [+0.000, +0.000] | 21 / 179,544 | 794.2 / 1020.0 | +5.101 | 23.810% |
| V6-3-2027 | 0 | 32.977% / 32.977% | -0.305 [-0.875, +0.205] | 18 / 153,840 | 794.0 / 1020.0 | +1.201 | 11.111% |
| V6-3-2027 | 0.25 | 33.180% / 33.180% | -0.102 [-0.456, +0.265] | 18 / 153,840 | 794.3 / 1020.0 | +4.000 | 22.222% |
| V6-3-2027 | 0.5 | 33.129% / 33.129% | -0.153 [-0.462, +0.118] | 18 / 153,840 | 794.5 / 1020.0 | +3.300 | 16.667% |
| V6-3-2027 | 0.75 | 33.129% / 33.129% | -0.153 [-0.372, +0.050] | 18 / 153,840 | 794.7 / 1020.0 | +3.300 | 22.222% |
| V6-3-2027 | 1 | 33.282% / 33.282% | +0.000 [+0.000, +0.000] | 18 / 153,840 | 794.7 / 1020.0 | +5.400 | 33.333% |
| V6-3-2028 | 0 | 33.537% / 33.537% | -0.467 [-0.846, -0.130] | 25 / 213,780 | 795.9 / 1020.0 | +8.501 | 16.000% |
| V6-3-2028 | 0.25 | 33.639% / 33.639% | -0.364 [-0.676, -0.109] | 25 / 213,780 | 795.9 / 1020.0 | +9.901 | 28.000% |
| V6-3-2028 | 0.5 | 33.639% / 33.639% | -0.364 [-0.673, -0.108] | 25 / 213,780 | 796.1 / 1020.0 | +9.901 | 24.000% |
| V6-3-2028 | 0.75 | 33.742% / 33.742% | -0.261 [-0.493, -0.062] | 25 / 213,780 | 796.5 / 1020.0 | +11.300 | 36.000% |
| V6-3-2028 | 1 | 34.003% / 34.003% | +0.000 [+0.000, +0.000] | 25 / 213,780 | 796.5 / 1020.0 | +14.799 | 48.000% |

### B: all-position opportunities and oracle headroom

| Alpha | Positive / neutral / negative opportunities | Positive utility | Recordings with positive option | Oracle timely / ordinary F1 | Oracle requests / bytes | Oracle mean / p95 ms |
|---|---:|---:|---:|---|---:|---:|
| 0 | 417 / 12,438 / 915 | 417 | 12 / 96 | 34.206% / 34.206% | 12 / 102,584 | 792.8 / 1020.0 |
| 0.25 | 543 / 12,210 / 1,017 | 543 | 26 / 96 | 35.849% / 35.849% | 26 / 222,317 | 795.2 / 1020.0 |
| 0.5 | 659 / 12,026 / 1,085 | 659 | 43 / 96 | 37.959% / 37.959% | 43 / 367,619 | 799.3 / 1020.0 |
| 0.75 | 801 / 11,751 / 1,218 | 801 | 55 / 96 | 39.552% / 39.552% | 55 / 470,146 | 803.9 / 1020.0 |
| 1 | 963 / 11,404 / 1,403 | 963 | 60 / 96 | 39.968% / 39.968% | 60 / 512,864 | 804.0 / 1020.0 |

![Oracle headroom](ECE-M202A-Project/output/controller_overlooked/train_blend_oracle.png)


![Blending comparison](ECE-M202A-Project/output/controller_overlooked/train_blending.png)

[Complete metrics CSV](ECE-M202A-Project/output/controller_overlooked/train_comparison.csv), [summaries including counts, actions, deadline losses and utilities](ECE-M202A-Project/output/controller_overlooked/train_summary.json). All individual seeds are retained.

## Validation results (137 recordings)

Actual no-request backbone: **37.850%** timely / **37.850%** ordinary F1; **792.3/1020.0 ms** mean/p95; zero PCM.

### A: causal policies, exact achieved traffic

| Trigger | Rule | Timely / ordinary F1 | Δ vs first, pp [95% CI] | Requests; moved / canceled | PCM bytes | Mean / p95 ms | Useful precision |
|---|---|---|---|---:|---:|---:|---:|
| Uncertainty-REFINE | combined | 37.892% / 37.892% | +0.091 [-0.530, +0.733] | 132; 69 / 0 | 1,128,103 | 820.8 / 1017.7 | 21.212% |
| Uncertainty-REFINE | first | 37.801% / 37.801% | +0.000 [+0.000, +0.000] | 132; 0 / 0 | 1,128,046 | 819.9 / 1017.7 | 21.212% |
| Uncertainty-REFINE | temporal | 37.805% / 37.805% | +0.003 [-0.726, +0.750] | 132; 70 / 0 | 1,128,105 | 820.6 / 1017.7 | 18.182% |

### A: restricted oracle, diagnostic only

| Trigger | First-crossing F1 | Fixed-request oracle F1; requests / bytes | Optional oracle F1; requests / bytes |
|---|---:|---|---|
| Uncertainty-REFINE | 37.801% | 40.068%; 132 / 1,128,084 | 40.833%; 46 / 392,998 |

![Batch-selection trade-off](ECE-M202A-Project/output/controller_overlooked/validation_batch_selection.png)

### B: identical first-crossing positions across alpha

| Trigger | Alpha | Timely / ordinary F1 | Δ vs alpha=1, pp [95% CI] | Requests / PCM bytes | Mean / p95 ms | Δ detection utility | Useful precision |
|---|---:|---|---|---:|---:|---:|---:|
| Uncertainty-REFINE | 0 | 37.217% / 37.217% | -0.584 [-1.421, +0.330] | 132 / 1,128,046 | 819.8 / 1017.7 | -10.748 | 6.061% |
| Uncertainty-REFINE | 0.25 | 37.396% / 37.396% | -0.406 [-1.211, +0.440] | 132 / 1,128,046 | 819.4 / 1017.7 | -7.849 | 12.879% |
| Uncertainty-REFINE | 1 | 37.801% / 37.801% | +0.000 [+0.000, +0.000] | 132 / 1,128,046 | 819.9 / 1017.7 | -0.950 | 21.212% |

![Blending comparison](ECE-M202A-Project/output/controller_overlooked/validation_blending.png)

[Complete metrics CSV](ECE-M202A-Project/output/controller_overlooked/validation_comparison.csv), [summaries including counts, actions, deadline losses and utilities](ECE-M202A-Project/output/controller_overlooked/validation_summary.json). All individual seeds are retained.

Only alpha=0, 0.25 and 1 were evaluated on validation. Lines in the figure connect measured points; intermediate validation values were not computed.

## Training-only expansion decisions

| Experiment | Trigger family | Configuration | Mean training F1 gain (pp) | Expand? |
|---|---|---|---:|---|
| A | Uncertainty-REFINE | distance | -0.024 | False |
| A | Uncertainty-REFINE | temporal | +0.419 | True |
| A | Uncertainty-REFINE | combined | +0.171 | True |
| B | Uncertainty-REFINE | 0.25 | +0.731 | True |
| B | Uncertainty-REFINE | 0.5 | +0.533 | False |
| B | Uncertainty-REFINE | 0.75 | +0.408 | False |
| A | V5 | distance | +0.068 | False |
| A | V5 | temporal | -0.156 | False |
| A | V5 | combined | -0.205 | False |
| B | V5 | 0.25 | -0.230 | False |
| B | V5 | 0.5 | -0.048 | False |
| B | V5 | 0.75 | +0.069 | False |
| A | V6-3 | distance | -0.257 | False |
| A | V6-3 | temporal | -0.461 | False |
| A | V6-3 | combined | -0.460 | False |
| B | V6-3 | 0.25 | -0.223 | False |
| B | V6-3 | 0.5 | -0.189 | False |
| B | V6-3 | 0.75 | -0.070 | False |

The [selection manifest](ECE-M202A-Project/output/controller_overlooked/validation_selection.json) hashes the completed training summary and declares that no validation metrics entered selection. No coefficients or thresholds were adjusted after this screen.

[Additional diagnostics](ECE-M202A-Project/output/controller_overlooked/additional_diagnostics.json) contain family means and seed sample SD, paired oracle contrasts and each blend’s comparison with the charged alpha=0 control.

## Correctness, preservation and limitations

The audit passed **72,345** outcome recounts, **13,902** alpha=1 saved-outcome comparisons and **2,064** independently reconstructed trigger-time candidate sets. Five focused tests cover received-information bounds, observed temporal revisions, fixed committed thresholds, tie order, pending-target execution and legality cancellation without retargeting. The two-recording pilot passed 56 complete A lookup/replay comparisons before the full diagnostic.

Every generated recording verifies exact V2 no-request history identities, observations, masks and backbone actions. Every A policy runs through full causal replay and agrees with the selected saved outcome. B preserves pre-request actions/times/committed events and rechecks exact positions, crops, byte accounting and scorer counts. Prediction caches for intermediate alphas are isolated and include the protocol/audio identity; original caches and models are not overwritten.

Twenty pilot complete rollouts were independently rerun with the original step-by-step rewards enabled; their accumulated returns and boundary utilities match reconstruction. Four fresh large-CNN crop computations match cached features exactly. The pooled-F1 oracle also agrees with an exhaustive 16-combination joint search on a small fixture.

Preservation hashes passed for **26,229** prior files. No commit or push was performed.

- These are small, stratified training diagnostics and repeatedly used development-validation comparisons, not independent evidence from an untouched population. Existing internal-test findings motivated the questions only; no new test or public evaluation was run.
- Batch selection deliberately preserves trigger timing and limits candidates to the first five currently unreported received frames. It does not search arbitrary future opportunities, revise committed reports, or request multiple crops. An oracle gap does not establish that these simple scores can predict the better target.
- The combined score uses a classwise minimum margin and maximum change, potentially from different classes. Only this fixed simple combination was tested; its result does not rule out other causal candidate scores. No follow-up score tuning was performed.
- Blending tests whether damping the replacement helps this frozen BiGRU. It does not identify whether any disruption originates in compact-model distortion, chunk-local teacher normalization, limited crop context, or backbone response. Alpha=0 separates some scheduling effects from new feature content.
- All nominal runs use unchanged deterministic hardware calibration. The few extra blend arithmetic operations and batch scoring are not newly charged to simulated time. Physical USB jitter, continuous microphone streams, long-run state/budget handling and timing-model uncertainty remain outside these diagnostics.
- Optional and all-position oracles can spend less/more traffic than deployable triggers. Only the fixed-request batch oracle shares the original triggering population. Do not interpret privileged oracle improvements as a causal controller result.
- Family averages summarize separate fixed seeds. Per-seed counts, traffic and paired intervals remain available; no favorable seed replaces a family result. Validation screening and multiple comparisons limit the inferential force of the intervals.

## Artifacts and reproduction

Run from the prepared repository/environment. The CLI’s `train` stage generates diagnostics; it does **not** fit a network. Completed recording shards and intermediate-alpha prediction caches are reused.

```bash
cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project
export MPLCONFIGDIR="$PWD/cache/matplotlib"
export OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
./.conda/bin/python -m controller_overlooked.tests
./.conda/bin/python -u -m controller_overlooked.experiment --stage pilot --workers 2
./.conda/bin/python -u -m controller_overlooked.check_reconstruction
./.conda/bin/python -u -m controller_overlooked.experiment --stage train --workers 4
./.conda/bin/python -u -m controller_overlooked.experiment --stage analyze-train
./.conda/bin/python -u -m controller_overlooked.experiment --stage select
# Only if validation_selection.json contains qualifying configurations:
./.conda/bin/python -u -m controller_overlooked.experiment --stage validation --workers 4
./.conda/bin/python -u -m controller_overlooked.experiment --stage analyze-validation
./.conda/bin/python -u -m controller_overlooked.audit
./.conda/bin/python -u -m controller_overlooked.report
```

- [Protocol](ECE-M202A-Project/output/controller_overlooked/protocol.json), [pilot log](ECE-M202A-Project/output/controller_overlooked/pilot.log), [generation log](ECE-M202A-Project/output/controller_overlooked/train_generation.log), [unit tests](ECE-M202A-Project/output/controller_overlooked/unit_tests.json), [acceptance audit](ECE-M202A-Project/output/controller_overlooked/acceptance_audit.json), [preservation audit](ECE-M202A-Project/output/controller_overlooked/preservation_audit.json).
- `recordings/{train,validation}/*.json.gz`: full outcomes, all trigger-time candidate scores, chosen targets, execution legality/history, and checks.
- `blend_inference/{train,validation}/*.pkl`: new intermediate-alpha prefix predictions. These are locally generated trusted caches.
- `{train,validation}_analysis.json.gz`: selected full trajectories, request diagnostics, oracle selections and paired comparisons; corresponding summaries/CSV/PNG are human-readable views.
