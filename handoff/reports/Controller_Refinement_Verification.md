# Controller refinement verification

**Completed:** fixed-position oracle diagnostic, training-only expansion decision, matched full-rollout training targets, two simple verification rules, one lightweight supervised classifier, complete causal validation replay, timing sensitivity, correctness and preservation checks. Original V1 and every prior controller remain unchanged.

**Finding: selective acceptance has privileged headroom, but the tested causal verifier does not recover a reliable validation improvement.** For uncertainty retrieval, the classifier changes timely boundary F1 by +0.021 [-0.363, +0.460] pp. For the three V6-3 triggers, its mean change is -0.339 [-0.626, -0.102] pp; all three seeds decrease.

The simple hysteresis-distance rule improves uncertainty-trigger F1 by +0.262 [-0.198, +0.818] pp, but harms V6-3. These results do not support adding the learned verifier to the frozen controller. The original V1 should remain preserved, and no additional DDQN reward or architecture sweep was performed.

**Motivation and frozen scope**

V1.1 reproduced the original DDQN exactly and found that lower delay cost traded longer waiting for uncertain accuracy gains, without satisfying the proposed mean-delay limit. The overlooked-directions experiment found that alpha=0 is a charged retrieval control and that partial blending failed its qualifying validation comparison. This experiment asks a different question: after obtaining the same PCM crop and large-CNN feature, can a causal decision avoid accepting a harmful replacement?

The frozen V1 2,000 ms REPORT/WAIT backbone governs every other frame. The uncertainty trigger remains minimum absolute hysteresis margin <0.15. V6-3 uses all three previously selected checkpoints and original 25%-traffic thresholds: 2026=0.17463687062263489, 2027=0.388067826628685, 2028=0.38494651019573212. No trigger, checkpoint, seed, threshold, DSP, normalization of the audio models, feature crop, model weight, scoring rule or communication budget was changed. Each retrieval remains 4,096 samples / 256 ms with the original 9,000-byte cap and calibrated timing.

**Stage 1: restricted acceptance oracle on 96 training recordings**

Each actual frozen-trigger request supplies exactly two alternatives: charged alpha=0 (retain compact) and alpha=1 (accept large). Reuse requires the same canonical V1 history, request frame/crop, pre-request actions and committed events, request bytes, and current-frame retrieval completion time. No request can be moved, canceled, added or refunded by the oracle. After the binary choice, the original backbone continues and later REPORT/WAIT decisions may differ. A separate genuine no-retrieval baseline carries zero PCM cost.

The oracle maximizes the ratio of pooled timely TP/FP/FN with Dinkelbach iteration over these binary choices. It sees complete future outcomes and annotations and is strictly diagnostic. Ties retain the existing oracle convention of lower delay followed by reject when otherwise equal; acceptance counts are not quotas.

Genuine no-retrieval V1: **32.873%**, mean/p95 **789.7/1020.0 ms**, zero PCM.

| Trigger | Acceptance | Timely F1 | Ordinary F1 | Mean/p95 ms | Requests | Accepted | PCM bytes |
|---|---|---|---|---|---|---|---|
| Uncertainty-REFINE | accept | 32.200% | 32.200% | 815.6/1017.7 | 89 | 89 | 760,694 |
| Uncertainty-REFINE | reject | 32.881% | 32.881% | 815.0/1017.7 | 89 | 0 | 760,694 |
| Uncertainty-REFINE | oracle | 33.642% | 33.642% | 814.6/1017.7 | 89 | 26 | 760,694 |
| V6-3-2026 | accept | 33.283% | 33.283% | 794.2/1020.0 | 21 | 21 | 179,544 |
| V6-3-2026 | reject | 32.875% | 32.875% | 793.6/1020.0 | 21 | 0 | 179,544 |
| V6-3-2026 | oracle | 33.692% | 33.692% | 793.9/1020.0 | 21 | 6 | 179,544 |
| V6-3-2027 | accept | 33.282% | 33.282% | 794.7/1020.0 | 18 | 18 | 153,840 |
| V6-3-2027 | reject | 32.977% | 32.977% | 794.0/1020.0 | 18 | 0 | 153,840 |
| V6-3-2027 | oracle | 33.488% | 33.488% | 794.6/1020.0 | 18 | 5 | 153,840 |
| V6-3-2028 | accept | 34.003% | 34.003% | 796.5/1020.0 | 25 | 25 | 213,780 |
| V6-3-2028 | reject | 33.537% | 33.537% | 795.9/1020.0 | 25 | 0 | 213,780 |
| V6-3-2028 | oracle | 34.056% | 34.056% | 796.3/1020.0 | 25 | 10 | 213,780 |

| Trigger | Oracle gain over better constant policy, pp | Positive / neutral / negative accept effects |
|---|---|---|
| Uncertainty-REFINE | 0.761 | 13/61/15 |
| V6-3-2026 | 0.410 | 4/12/5 |
| V6-3-2027 | 0.206 | 5/10/3 |
| V6-3-2028 | 0.053 | 8/16/1 |

Before these results, expansion required ≥0.1 pp oracle headroom over the better constant policy for uncertainty or the three-seed V6-3 mean, with oracle mean/p95 within 850/1,400 ms. Uncertainty supplies **0.761 pp** and V6-3 **0.223 pp mean**; both pass. This is a pragmatic headroom screen, not a statistical claim that the oracle is learnable. Stage 2 was therefore executed.

![Restricted oracle diagnostic](ECE-M202A-Project/output/refinement_verification/stage1_headroom.png)

**Causal post-retrieval observation and execution**

| Slice | Content |
|---|---|
| 0:128 | Original dequantized compact feature |
| 128:256 | Existing large-CNN feature for the identical crop/frame |
| 256:266 | Original Model 2 probabilities at the request-time received prefix |
| 266:276 | Replacement Model 2 probabilities at that same prefix |
| 276:286 | Replacement minus original probabilities |
| 286:347 | Original 61D controller state after retrieval time/bytes are charged, before reporting |

The hook runs when the unchanged environment computes the retrieved replacement, before committing the current frame. It retains the compact prediction that was already computed before the request. Both prediction vectors use exactly the same received feature prefix, even if another batch arrived while PCM was in flight. Newly available packets are subsequently drained through the original environment; they are not used retrospectively to revise the verification decision. This deliberately conservative comparison avoids an unmatched-prefix confound.

Accept propagates the one-frame replacement into subsequent prefix predictions. Reject keeps compact features for all subsequent predictions, while preserving the request marker, PCM bytes, retrieval delay, contention and consumed one-request budget. Every later choice still uses frozen V1. Previously committed reports are never revised. Ground truth and future outcomes enter supervised labels/oracle diagnostics only. Remaining recording duration, unreceived features and later decision states are absent from the verifier input.

**Additional computation and timing accounting**

No second BiGRU pass is required: the compact-prefix output is retained, and the replacement-prefix pass is already part of ordinary REFINE. Fresh model computations on 16 training request states reproduce both cached prefixes within 1e−7; the measured fresh-pass p95 is **1.040 ms**. This is a measured hypothetical recomputation cost, not an additional charge for a computation the implementation does not perform. No extra CNN pass or Nano communication is introduced.

Training-only timing calibration measured feature-assembly p95 0.013281 ms and worst fixed-rule/classifier decision p95 0.008000 ms. Their sum, **0.021281 ms per actual retrieval**, is charged to every Stage-2 acceptance policy and both constant controls. The added work occurs before current-frame reporting and before the original packet drain. It is not charged on no-request recordings. The underlying hardware timings remain unchanged.

Actual validation verification p95 was 0.038619 ms across requests, higher than the training estimate. A separate timing-only sensitivity uses the largest per-rule observed p95, **0.043980 ms**, with the same model, trigger thresholds and acceptance rules. It changes **0** accept/reject timely-count outcomes; maximum additional frame-delay change over the primary charge is 0.022699 ms. No timing result was used to refit or select a controller.

**Matched targets and lightweight fitting**

Training covers the existing 639-recording source-group partition. It uses the union of actual request states from the four frozen triggers, deduplicated by recording and request position. This tests the requested trigger distribution rather than all possible hypothetical acquisition positions. All 137 validation recordings remain separate.

| Partition | Unique request states | Alpha=1 outcomes reused | Alpha=0 outcomes reused | New alpha=0 branches |
|---|---|---|---|---|
| train | 926 | 926 | 137 | 789 |
| validation | 196 | 196 | 132 | 64 |

Only missing rejection branches and the lightweight retimed continuations are generated. Previously saved outcomes remain unchanged; frozen compact/large features and prediction caches are reused. All matched pairs are replayed with the common verification charge before labels are calculated. Adding the primary charge changes no timely counts in either partition, but the actual retimed traces are kept.

Let C=(1601,3507,2018) be the fixed full-training V1 no-request TP/FP/FN reference, and ΔC=C_accept−C_reject. Label accept when F1(C+ΔC)>F1(C), reject when smaller. Exact neutral outcomes have no preferred accuracy decision and are excluded from classifier fitting; they remain in normalization, acceptance rates and all complete-recording evaluations. Latency/communication costs are reported separately, without a new reward coefficient.

There are **926** training request states: **206 positive, 127 negative and 593 neutral**. Training-only mean/SD normalization feeds a **347→1 sigmoid logistic model**, 348 parameters, fixed L2 C=1, no class weighting, LBFGS with tolerance 1e−6 and maximum 2,000 iterations. It converged in 237 iterations. The decision threshold is fixed at 0.5, with exact ties rejected. No validation checkpoint, threshold or architecture search is performed.

The fixed simple rules are: accept if mean Bernoulli prediction entropy decreases; or accept if the minimum distance across classes to the currently committed hysteresis thresholds increases. Both compare same-prefix probabilities, use strict inequalities, and introduce no fitted thresholds. Acceptance is never forced; retrieval decisions precede verification and remain frozen.

**Prediction generalization**

| Partition | Informative / neutral states | Positive prevalence among informative | PR AUC | ROC AUC | Log loss | Positive acceptance precision, all accepted | Positive recall |
|---|---|---|---|---|---|---|---|
| train | 333/593 | 61.862% | 0.972 | 0.956 | 0.299 | 32.877% | 93.204% |
| validation | 65/131 | 73.846% | 0.808 | 0.549 | 0.976 | 24.806% | 66.667% |

PR/ROC metrics above use nonneutral examples only, whereas acceptance precision includes accepted neutral requests. Validation positive prevalence is high, so PR AUC should be read against that baseline. ROC AUC falls from 0.956 to 0.549 and log loss increases sharply: the high training separability does not generalize well. There are only 65 informative validation states, and 333 informative training states for 348 fitted parameters; regularization does not eliminate this uncertainty.

![Prediction generalization](ECE-M202A-Project/output/refinement_verification/prediction_generalization.png)

**Complete-recording validation results**

Boundary F1 pools TP/FP/FN over recordings/classes and scores onset and offset independently, with 200 ms onset and max(200 ms, 20% reference-duration) offset collars. Timely matching additionally requires reporting by the reference boundary plus 2,000 ms. Supplementary event F1 requires both collars after coverage clipping and offline closure of active events, without creating online offset reports. Delay pools frame finalization minus frame end; late frames and boundary matches lost to the deadline remain distinct. PCM costs include existing bidirectional framing; total traffic adds compact payload, modeled feature headers and stream control, excluding USB link-layer overhead.

Genuine no-retrieval V1 achieves **37.850% timely / ordinary F1**, 792.3/1020.0 ms mean/p95 delay, zero PCM, and 2,615,215 modeled compact-stream bytes. Every validation acceptance variant has zero late frames, zero deadline-lost boundary matches and zero invalid requests.

| Frozen trigger | Acceptance | Timely / ordinary F1 | Event micro F1 | Mean/p95 ms | Accepted / requests | PCM bytes | Beneficial acceptance precision |
|---|---|---|---|---|---|---|---|
| Uncertainty-REFINE | accept | 37.801% / 37.801% | 29.981% | 819.9/1017.7 | 132/132 | 1,128,046 | 20.455% |
| Uncertainty-REFINE | reject | 37.217% / 37.217% | 29.008% | 819.8/1017.7 | 0/132 | 1,128,046 | — |
| Uncertainty-REFINE | entropy | 37.605% / 37.605% | 29.537% | 819.6/1017.7 | 75/132 | 1,128,046 | 18.667% |
| Uncertainty-REFINE | margin | 38.063% / 38.063% | 30.097% | 820.0/1017.7 | 98/132 | 1,128,046 | 23.469% |
| Uncertainty-REFINE | classifier | 37.823% / 37.823% | 30.174% | 820.2/1017.7 | 83/132 | 1,128,046 | 24.096% |
| Uncertainty-REFINE | oracle | 38.702% / 38.702% | 30.362% | 819.6/1017.7 | 48/132 | 1,128,046 | 56.250% |
| V6-3-2026 | accept | 38.362% / 38.362% | 29.952% | 797.3/1020.0 | 34/34 | 290,604 | 35.294% |
| V6-3-2026 | reject | 37.681% / 37.681% | 29.615% | 797.2/1020.0 | 0/34 | 290,604 | — |
| V6-3-2026 | entropy | 38.154% / 38.154% | 29.845% | 797.1/1020.0 | 26/34 | 290,604 | 34.615% |
| V6-3-2026 | margin | 38.047% / 38.047% | 29.787% | 797.1/1020.0 | 20/34 | 290,604 | 35.000% |
| V6-3-2026 | classifier | 38.010% / 38.010% | 29.865% | 797.3/1020.0 | 21/34 | 290,604 | 28.571% |
| V6-3-2026 | oracle | 38.384% / 38.384% | 29.981% | 796.9/1020.0 | 16/34 | 290,604 | 75.000% |
| V6-3-2027 | accept | 38.466% / 38.466% | 30.515% | 800.6/1020.0 | 34/34 | 290,454 | 35.294% |
| V6-3-2027 | reject | 38.004% / 38.004% | 30.145% | 800.8/1020.0 | 0/34 | 290,454 | — |
| V6-3-2027 | entropy | 38.310% / 38.310% | 30.485% | 800.6/1020.0 | 22/34 | 290,454 | 45.455% |
| V6-3-2027 | margin | 38.111% / 38.111% | 30.039% | 800.6/1020.0 | 18/34 | 290,454 | 38.889% |
| V6-3-2027 | classifier | 38.154% / 38.154% | 30.262% | 800.9/1020.0 | 28/34 | 290,454 | 28.571% |
| V6-3-2027 | oracle | 38.754% / 38.754% | 30.634% | 800.5/1020.0 | 15/34 | 290,454 | 80.000% |
| V6-3-2028 | accept | 38.229% / 38.229% | 30.145% | 799.7/1020.0 | 34/34 | 290,567 | 29.412% |
| V6-3-2028 | reject | 37.919% / 37.919% | 30.087% | 799.8/1020.0 | 0/34 | 290,567 | — |
| V6-3-2028 | entropy | 38.159% / 38.159% | 30.174% | 799.6/1020.0 | 20/34 | 290,567 | 40.000% |
| V6-3-2028 | margin | 37.962% / 37.962% | 29.923% | 799.6/1020.0 | 18/34 | 290,567 | 33.333% |
| V6-3-2028 | classifier | 37.877% / 37.877% | 29.865% | 799.9/1020.0 | 22/34 | 290,567 | 22.727% |
| V6-3-2028 | oracle | 38.557% / 38.557% | 30.485% | 799.5/1020.0 | 13/34 | 290,567 | 76.923% |

Beneficial acceptance precision uses a positive accept-versus-reject marginal F1 change against the fixed training reference, including neutral accepted requests in its denominator. Useful-request precision relative to genuine no retrieval, total compact-plus-PCM traffic, event macro F1, invalid/late counts and all individual outcomes are also saved in comparison.csv. Acceptance precision and request utility answer different counterfactual questions.

**Three V6-3 triggers and paired comparisons**

| Trigger family | Acceptance | Timely F1 mean ± seed SD | Δ vs accept pp [95% CI] | Δ vs genuine V1 | Mean/p95 ms |
|---|---|---|---|---|---|
| uncertainty | accept | 37.801% | +0.000 [+0.000, +0.000] | -0.048 [-1.113, +0.943] | 819.9/1017.7 |
| uncertainty | reject | 37.217% | -0.584 [-1.421, +0.330] | -0.633 [-1.212, -0.086] | 819.8/1017.7 |
| uncertainty | entropy | 37.605% | -0.197 [-0.841, +0.488] | -0.245 [-0.973, +0.485] | 819.6/1017.7 |
| uncertainty | margin | 38.063% | +0.262 [-0.198, +0.818] | +0.213 [-0.673, +1.088] | 820.0/1017.7 |
| uncertainty | classifier | 37.823% | +0.021 [-0.363, +0.460] | -0.027 [-0.952, +0.895] | 820.2/1017.7 |
| uncertainty | oracle | 38.702% | +0.901 [+0.415, +1.578] | +0.852 [+0.076, +1.715] | 819.6/1017.7 |
| V6-3 | accept | 38.352% ± 0.119 pp | +0.000 [+0.000, +0.000] | +0.502 [-0.059, +1.115] | 799.2/1020.0 |
| V6-3 | reject | 37.868% ± 0.168 pp | -0.484 [-0.890, -0.030] | +0.018 [-0.241, +0.348] | 799.3/1020.0 |
| V6-3 | entropy | 38.208% ± 0.088 pp | -0.144 [-0.295, -0.023] | +0.358 [-0.163, +0.900] | 799.1/1020.0 |
| V6-3 | margin | 38.040% ± 0.075 pp | -0.312 [-0.608, -0.077] | +0.190 [-0.273, +0.665] | 799.1/1020.0 |
| V6-3 | classifier | 38.014% ± 0.139 pp | -0.339 [-0.626, -0.102] | +0.164 [-0.305, +0.661] | 799.4/1020.0 |
| V6-3 | oracle | 38.565% ± 0.185 pp | +0.212 [+0.023, +0.490] | +0.715 [+0.234, +1.306] | 799.0/1020.0 |

Family statistics average three separate V6-trigger policies, not an ensemble or a favorable seed. The verifier is one deterministic fitted logistic model shared across triggers. Intervals use 2,000 paired source-video-group bootstrap draws, seed 2026; the seed mean uses the same resampled recordings for all three policies. They are descriptive after repeated project validation use and are not corrected for multiple comparisons. Oracle intervals summarize a privileged diagnostic and are not evidence of deployable performance.

![Validation paired differences](ECE-M202A-Project/output/refinement_verification/validation_differences.png)

**Training performance and interpretation**

| Trigger | Always accept F1 | Classifier F1 | Oracle F1 |
|---|---|---|---|
| Uncertainty-REFINE | 36.623% | 37.552% | 37.898% |
| V6-3-2026 | 36.874% | 37.098% | 37.232% |
| V6-3-2027 | 37.384% | 37.537% | 37.613% |
| V6-3-2028 | 37.428% | 37.600% | 37.704% |

The classifier recovers substantial training headroom but loses its advantage on validation. In the uncertainty case the learned change is almost zero, while the margin heuristic has a small uncertain positive effect. For V6-3, accepting every retrieved replacement is better than every tested deployable verifier on all three trigger seeds. The post-retrieval oracle still has about 0.90 pp uncertainty headroom and 0.21 pp V6-3 mean headroom, so useful conditional rejection exists; the present observations and classifier do not reliably identify it.

**Causal correctness, preservation and limitations**

The acceptance audit re-scored **2,244** charged complete outcomes and checked **1,644** full causal validation policy replays against their matched saved-outcome lookup. The real retrieval hook is invariant to perturbing labels, remaining horizon and unreceived features/predictions. Zero-overhead accept/reject replays match saved alpha=1/0 outcomes; the finite-choice oracle also matches exhaustive enumeration on a small fixture.

Preservation checks passed for **40,128** prior output/cache file metadata entries and **87** previous source/model/report hashes. Held-out result contents were not opened for preservation checks. No internal-test/public evaluation, controller reward sweep, architecture sweep, commit or push occurred.

- The diagnostic oracle knows future complete outcomes. Deployable verification sees only one current-frame same-prefix comparison, so an oracle gap does not imply a learnable local rule.
- Fitting ignores exact-neutral outcomes and predicts the sign of a training-reference F1 change rather than its magnitude. It does not directly optimize pooled recording F1 or future state effects. No follow-up loss/threshold search was introduced.
- The trigger union is dominated by uncertainty requests and can shift relative to the more selective V6-trigger distribution. Requests shared across triggers are deduplicated for fitting, but trigger-conditioned evaluation remains separate.
- Repeated development use of the 639/137 source-group partitions limits inference. Earlier internal-test reports motivated later project questions; this round does not restore an untouched project benchmark.
- The baseline replay uses full-prefix BiGRU inference, deterministic timing, finite clips, ordered EOF and a one-request budget. A future receiver must retain the compact prefix result and defer current-frame commitment to reproduce this verification hook. No physical Nano test was performed.
- Laptop timing varies. The primary calibration and measured-validation sensitivity both preserve the hardware timing constants; they are not a new physical calibration. A design comparing a newer compact prefix or additional neighboring hypothetical predictions could require extra BiGRU passes and is outside this experiment.

**Decision:** retain the original V1 and existing frozen refinement operation. This experiment establishes limited fixed-traffic oracle headroom but does not justify deploying the learned verifier or automatically starting a more complex controller. The uncertainty-margin rule is a narrow research observation requiring independent confirmation, not a validated replacement. All unsuccessful rules and model results remain saved.

**Artifacts and reproduction**

- [Implementation and commands](ECE-M202A-Project/refinement_verification/README.md), [frozen protocol](ECE-M202A-Project/output/refinement_verification/protocol.json), [Stage-1 reuse matches](ECE-M202A-Project/output/refinement_verification/stage1_matches.json), [conditional expansion decision](ECE-M202A-Project/output/refinement_verification/stage2_decision.json).
- [Training targets](ECE-M202A-Project/output/refinement_verification/training_targets.npz), [training examples](ECE-M202A-Project/output/refinement_verification/training_examples.json), [fitted verifier](ECE-M202A-Project/output/refinement_verification/verifier.npz), [fit log/metrics](ECE-M202A-Project/output/refinement_verification/fit.json).
- [Metrics CSV](ECE-M202A-Project/output/refinement_verification/comparison.csv), [paired statistics](ECE-M202A-Project/output/refinement_verification/comparison.json), [timing calibration](ECE-M202A-Project/output/refinement_verification/timing.json), [timing sensitivity](ECE-M202A-Project/output/refinement_verification/timing_sensitivity_summary.json).
- [Causality tests](ECE-M202A-Project/output/refinement_verification/correctness.json), [acceptance/preservation audit](ECE-M202A-Project/output/refinement_verification/acceptance_audit.json).
- `zero_cost_pairs`, `charged_pairs`, `replays`, and `timing_sensitivity` retain complete branch outcomes, histories, feature inputs, predictions, request accounting and report times. `train_results.json.gz` and `validation_results.json.gz` retain all evaluated policies and oracle choices. Logs and plots remain beside these artifacts.

```bash
cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project
export MPLCONFIGDIR="$PWD/cache/matplotlib"
export OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
./.conda/bin/python -u -m refinement_verification.diagnostic
# Continue only if output/refinement_verification/stage2_decision.json permits:
./.conda/bin/python -u -m refinement_verification.generate --pilot
./.conda/bin/python -u -m refinement_verification.tests
./.conda/bin/python -u -m refinement_verification.generate --partition train
./.conda/bin/python -u -m refinement_verification.calibrate
./.conda/bin/python -u -m refinement_verification.retime --partition train
./.conda/bin/python -u -m refinement_verification.fit
./.conda/bin/python -u -m refinement_verification.generate --partition validation
./.conda/bin/python -u -m refinement_verification.retime --partition validation
./.conda/bin/python -u -m refinement_verification.evaluate --partition train
./.conda/bin/python -u -m refinement_verification.evaluate --partition validation
./.conda/bin/python -u -m refinement_verification.analyze
./.conda/bin/python -u -m refinement_verification.sensitivity
./.conda/bin/python -u -m refinement_verification.audit
./.conda/bin/python -u -m refinement_verification.report
```

Archive this experiment’s output before a fresh full reproduction so every prior run remains available. Per-recording generation and replay shards resume; model/normalization/timing artifacts must be kept together. Do not run a new calibration over old charged shards and mix their timing identities.
