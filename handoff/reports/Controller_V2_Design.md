# Controller V2 — Rollout-supervised, budget-aware refinement

**Project:** ECE M202A / P13 — Deadline-Aware Collaborative Audio Inference  
**Date:** December 4, 2026  
**Branch:** `feasibility-checkpoint`  
**Status:** Proposed implementation specification; no V2 experiments have been executed as part of writing this document.

## 1. Research question and motivation

Can we learn when to spend our single raw-audio retrieval opportunity, **on top of an existing selective-WAIT policy**, and improve timely boundary detection at the same deadline and communication cap?

V1 demonstrated a useful selective-WAIT policy at 2,000 ms, but did not use REFINE on the internal test. The 138-recording internal test produced 39.84% timely boundary F1 versus 38.40% for immediate REPORT, with +1.44 percentage points [0.11, 2.70] paired 95% interval. The learned mean/p95 frame reporting delays were 790.4/1,020 ms, with zero additional PCM bytes. This was a single-seed, exploratory internal comparison. Guarded no-PCM was stronger on validation (38.56% vs 37.85% learned); the test comparison versus guarded no-PCM was inconclusive. Do not claim V1 definitively beats every comparator.

At 2,000 ms, the V1 buffer contained about 2.93 million transitions, but exact nonterminal successor-state support was only 20.23% for WAIT and 6.20% for REFINE. This is a reason to investigate a non-bootstrapped learning method, not proof of why DDQN failed to select REFINE. Prior refinement experiments showed potential from better request positions, although the older 38.73% position-oracle result excluded deadlines/transfer delay. The latest 96-recording oracle also combined WAIT and REFINE, and does not establish REFINE's incremental value over selective WAIT.

**V2 idea:** learn actual simulated action benefits via complete rollouts, with a fixed selective-WAIT backbone and a learned gate deciding whether to spend or preserve the retrieval opportunity. This exploits the current 9,000-byte per-recording budget, which admits at most one 256 ms retrieval under current protocol accounting. Verify this invariant in the source and acceptance tests; if it fails, do not use the one-request trajectory shortcut silently.

Research inspirations, not implementation dependencies or exact reproductions:

- Chang et al., *Learning to Search Better than Your Teacher*, ICML 2015: https://proceedings.mlr.press/v37/changb15.html . Alternative action costs can be evaluated by completing rollouts from a shared state. Our fixed-backbone, single-request setting is a specialized adaptation; we do not claim the paper's guarantees.
- Meng et al., *Active Feature Acquisition by Distilling an Oracle Teacher*, November 2026 preprint: https://arxiv.org/abs/2611.26598 . The abstract describes training a policy from privileged acquisition rankings. We borrow the separation between privileged training outcomes and causal deployment inputs, not its specific architecture or loss. Full implementation not verified.
- ALERT, original V1 inspiration: https://arxiv.org/html/2502.06584v2 . Continue to use separate frozen predictor and decision policy, but replace DDQN bootstrapped targets for V2.

## 2. Fixed system and experiment configuration

Reuse the working `.conda` environment, current frozen model and inference caches, dataset manifests, and current `learned_controller_v1` environment/observations/action execution. Inspect actual code before implementing; the local repository source was not independently executed by the author of this design. Treat saved code/configs and verified V1 tests as authoritative over example names below. Create a separate `learned_controller_v2/` package and `output/controller_v2/` tree. Do not overwrite any V1 artifacts or alter existing audio model weights, DSP, firmware, USB protocol, baseline logic or scorer.

| Item | Fixed setting |
|---|---|
| Deadline | 2,000 ms |
| Audio encoder | Width 0.125 block-five int8 CNN, 56 × 128 input, five useful 128-D outputs |
| Feature cadence | 64 ms audio spacing, 320 ms batches, first modeled host arrival 1,146 ms |
| Detector | Frozen DCASE 2023 BiGRU and heads; ten independent multilabel probabilities |
| REFINE | Existing legal 256 ms PCM crop; frozen large CNN, replace one feature, rerun detector |
| Resource cap | 9,000 charged bytes per recording; approximately one retrieval |
| PCM ring | 2 s retention; enforce existing availability, expiry and acquisition accounting |
| Timing | Existing calibrated V1 replay, including 105.421 ms REFINE and 61.704 ms modeled contention per request; existing BiGRU allowance |
| Decision granularity | Earliest unreported frame; one action finalizes frame, no WAIT then REFINE for same frame |
| Scorer | Existing timely boundary micro-F1 and ordinary boundary F1; fixed emitted coverage, one-to-one matching and original timestamp tolerances |
| Split | Existing 639 train / 137 validation / 138 internal-test recordings, grouped by source; reuse exact manifest and known public overlap exclusion |

No physical Nano needed to generate labels or train. No new deadline sweep, model optimization, new request duration, repeated WAIT per frame or increased byte budget in this experiment. Timing is still a deterministic approximation derived from a short fixture.

## 3. Reference backbone B and primary V2 action space

Use the frozen 2,000 ms V1 checkpoint selected on validation, stored in `output/controller_deadline_sweep/2000/training/best.pt` (verify path/hash), as the initial backbone `B`.

At each decision, B selects the maximum legal V1 Q-value among REPORT and WAIT only, with REPORT tie-break. Explicitly mask REFINE even if V1 would have chosen it. This definition applies on both original and refined feature histories. Do not assume this backbone equals the original V1 three-action policy merely because V1 chose zero REFINE on internal test. Rerun B on train/validation and establish its actual metrics. Preserve unmasked V1 as a separate comparator. Keep guarded no-PCM, the previous validation-preferred policy, as a required strong comparator; it is not the initial gate's backbone.

The learned V2 gate runs before B's decision is executed. Its choices are:

- **DEFER**: execute the legal action B(s), either REPORT or WAIT, finalize that frame, preserve the retrieval opportunity. The gate can reconsider at the next decision.
- **REFINE NOW**: execute existing legal REFINE for the current frame, finalize it, then use B for the remainder of the recording.

DEFER is not a fourth physical action or a new waiting interval. It is an internal choice that resolves to REPORT or WAIT. Only the existing three actions are executed. When REFINE is masked or budget spent, automatically execute B. Do not force a retrieval at EOF; the option to never retrieve is essential. Use the existing frame deadline/PCM validity rules; these are nominal feasibility rules, not a guarantee of the annotated-boundary deadline. Preserve chronology and already committed reports.

With deterministic B and at most one request, every decision before the first retrieval follows the same no-refine trajectory, regardless of the gate. After retrieval, B continues on the actual modified state. This is why we can enumerate all candidate request positions on a single B trajectory without enumerating exponentially many histories, and why no new model needs to bootstrap from sparsely covered post-REFINE states. This is exact for this restricted policy family and deterministic replay, not for unrestricted three-action policies or physical timing jitter.

## 4. Generate supervised training targets

Use existing V1 snapshot/restore, causal observation, masks, reward calculation and frozen caches. Generate a full no-REFINE trajectory with B for each training recording. Save the observation and mask at each decision before action execution. For every REFINE-eligible decision i on that trajectory, restore its exact state, execute REFINE now, then finish the recording using B with REFINE disabled. Save the complete outcome. Use no artificial lookahead, no extra feature replacement, no new audio request rule. Preserve contention, queueing, hysteresis, changed features, timestamps, request costs, and EOF semantics.

Define full-episode utility, using the unchanged V1 reward and training-only rho (load precise saved 2 s value, about 0.349910):

```
U = 2*TP - rho*(2*TP + FP + FN)   # timely counts from original scorer
G = U_final - U_initial
    - 0.02 * sum_i(max(0, frame_finalization_time_i - immediate_REPORT_reference_time_i) / 320)
    - 0.05 * charged_PCM_bytes / 9000
```

`G` must equal the sum of actual V1 per-decision rewards, within numerical tolerance. Use exactly the same eligible references and immediate-REPORT frame reference times for every branch; charge only finalized frame delay and new retrieval bytes once. Do not compute per-frame classification F1 or substitute per-clip F1 for pooled evaluation. Store raw counts, delay sum, bytes, report times and ordinary scoring separately for later diagnostic rescoring. The reward is a surrogate, not a guarantee of maximizing F1.

Let `G0` be full return for the no-REFINE B trajectory; `Gi` be return for the trajectory which follows B until decision i, REFINEs there, and follows B afterwards. Define:

```
g_i = Gi - G0
```

This includes the impact on **all later decisions**, not just whether the current class probability changes. Both trajectories share exactly the same prefix, so using full returns instead of remaining returns yields the same difference. `g_i` may be negative, zero, or positive. Use the actual base policy, not immediate REPORT, for this incremental comparison. A positive `g_i` means the modeled return is better than keeping the backbone without any retrieval.

Store one row per eligible position, including the stable 61-vector, legal mask, causal base action, recording/source ID, frame index, snapshot identity, timing/budget, complete outcome components, `g_i`, and provenance. Keep the no-refine trajectory decision table, including ineligible positions, to reconstruct any gate choice. Ground truth, outcomes, future candidates and full-CNN results are training/scoring information only. Do not pass them into inference.

### 4.1 Integrated diagnostic (not a separate large oracle experiment)

As part of generation on a training-only pilot (12 clips for smoke, existing 96-source stratified training subset for diagnostic), compute the best legal position including the no-refine option. Report separately:

- Fraction of recordings with a positive net `g_i`; fractions and distribution of positive/zero/negative eligible candidates.
- Raw boundary utility gain, ordinary and timely F1, delay and bytes; determine whether cost or accuracy changes explain negative returns.
- Restricted one-retrieval hindsight selection relative to B, using max net return (select none if <=0) and, separately, an explicitly labeled boundary-only selection with real timing enforced. If using per-clip score selection, acknowledge that it is not globally optimal pooled F1. Prefer the net-return selection for learning-target alignment.
- Report paired counts/metrics and the gap between oracle B+REFINE and B alone. This oracle is a privileged diagnostic of this policy family, not a deployed policy.

Do not repeat the old every-tenth-frame REPORT-path oracle. This uses each eligible frame on a different, more relevant baseline and naturally provides supervised data. If there is almost no net headroom beyond B, report it; avoid blindly launching many models. Still save and inspect the targets, and if practical complete a small gate experiment to test the learnability. Do not require a predetermined percentage of REFINE actions or alter rewards to force a positive result.

### 4.2 Efficient generation and correctness

Begin with smoke candidates and measure actual runtime before full generation. Then generate all eligible positions for the 639 training clips, and separate validation branch tables for fast rollout-equivalent validation. Training and validation tables must be physically/logically separate; validation labels never enter fitting. Generation may be expensive: use existing exact feature/prefix/refinement-history caches, shared baseline snapshots, per-recording resumable shards and progress logs; do not accidentally double-charge timing. If full all-position generation is impractical, document the cost, use reproducible within-recording candidate sampling plus all states needed by actual evaluated gate, and clearly restrict any oracle/lookup claims. Never approximate an uncomputed branch as zero or use a stale branch from another history. Avoid holding millions of redundant copies in memory.

For deterministic one-request gate evaluation, the first eligible frame it chooses along the saved B path completely determines the episode: choose that saved REFINE trajectory, otherwise the saved no-refine trajectory. This lookup can make validation and iteration fast. Prove equivalence with actual step-by-step execution on selected recordings/policies, including timing and scoring, and rerun the final validation checkpoints through the complete environment. If using timing noise or changed backbone/action mechanics, regenerate or bypass tables. Account for controller compute overhead separately; the lookup assumes nominal unchanged timing and cannot replace an overhead-aware replay.

## 5. V2-A — Direct marginal-benefit regression (first experiment)

Start with the exact V1 61-dimensional observation and scaling. No extra future horizon, label, or unavailable teacher feature. The fixed backbone uses its unchanged 61 inputs. Train a new MLP:

```
61 -> Linear(128) -> ReLU -> Linear(128) -> ReLU -> Linear(1)
```

Output `g_hat(s)` is predicted net incremental gain of REFINE now versus never retrieving, not a probability. Train with mean squared error on legal positions to estimate expected net gain (no TD target, target network or discount bootstrap). Report target quantiles, MSE, MAE, sign/positive precision and ranking diagnostics, but choose actual policy by validation rollouts. Keep naturally sampled negative and neutral cases. If oversampling rare positive cases for numerical reasons, use inverse sampling weights or report a separate calibrated ablation; do not distort the expected utility silently. Avoid weighting clips by an arbitrary number of duplicated histories. Primary training treats legal candidate decisions equally; disclose per-clip weighting sensitivity if lengths differ materially.

Initial deterministic gate:

```
if legal_REFINE and g_hat(s) > threshold:
    execute REFINE
else:
    execute B(s)
```

A positive threshold makes the gate conservative. Freeze validation candidate grid in advance: 0, 0.02, 0.05, 0.10, 0.20, 0.40, and never retrieve. Threshold units are V1 return units, not probabilities. Select checkpoint and threshold by pooled validation timely F1, tie-break lower mean frame delay then fewer bytes, then more conservative threshold. Keep the no-retrieval backbone as a selection option. Record every evaluated configuration, including negative results. V2-A is a simple test of whether pre-action observations predict real refinement benefit. It may spend the request too early; V2-B addresses that.

## 6. V2-B — Learn the value of preserving the request

A positive marginal gain is not sufficient if spending now prevents a larger gain later. Do not use a future oracle maximum as a runtime input or treat its value as an attainable future policy return.

Use the selected V2-A gate as a **frozen causal continuation policy P**, with B fixed. For each legal candidate i on the same no-refine B path, simulate DEFER at i and then apply P at strictly later decisions, until its first legal request j or recording end. The target can be read from the exact branch table:

```
g_now(i)   = g_i
g_defer(i) = g_j if P first requests at some j > i, otherwise 0
advantage(i) = g_now(i) - g_defer(i)
```

P's choice of j must depend only on observations available at j. The labels determine the realized benefit after that choice, not the choice itself. A useful optional diagnostic is the privileged maximum future `max(0, max_{j>i} g_j)`, but it is not the primary defer target. Use a reverse scan for each trajectory to find the next candidate selected by P after i. No extra audio rollout is needed for this lookup under the proven one-request invariant. Note that P may have requested before i on its ordinary trajectory; here it is explicitly a fresh continuation conditioned on no request yet, so scanning the later B-path observations remains valid.

Train a two-output MLP `61 -> 128 -> 128 -> 2`, predicting `g_now` and `g_defer`, with equally weighted MSE on both outputs. At runtime:

```
if legal_REFINE and (g_hat_now(s) - g_hat_defer(s)) > threshold:
    execute REFINE
else:
    execute B(s)
```

Compare against V2-A and B with the same validation protocol and grid. Use same training seeds and preserve A. The supervised targets represent the expected outcomes relative to a particular causal continuation, not optimal Q-values. The resulting policy changes future decisions; evaluate full recordings. One additional policy-improvement iteration may be tried only as a separately logged validation experiment: freeze selected V2-B as P, regenerate defer targets from the existing branch tables, and retrain. No need for recursive bootstrapping. Avoid repeated uncontrolled validation tuning. Optional source-group out-of-fold continuation predictions on training recordings can test sensitivity to in-sample V2-A overfitting; not required for initial run, and never use validation or test to train the models.

## 7. Training hyperparameters and ablations

| Setting | Initial V2-A/B |
|---|---|
| Framework | PyTorch CPU, prepared environment |
| Inputs | 61 fixed V1 features |
| Hidden layers | 128, 128; ReLU |
| Outputs | A: 1; B: 2 (linear, unconstrained) |
| Optimizer | Adam, LR 1e-4 |
| Batch size | 256 |
| Loss | MSE on simulated return differences |
| Maximum epochs | 30 |
| Checkpoint selection | Full 137-clip validation timely boundary micro-F1 using exact lookup verified against replay; delay and bytes tie-break |
| Early stopping | 5 validation evaluations without improvement |
| Seeds | 2026 initial, then 2027 and 2028 for the promising predeclared V2 configuration(s); report all seeds and dispersion |

These are experimental choices, largely retaining V1 where applicable. Start with two-epoch smoke on 12 training/4 validation clips before full generation/training. Do not treat finite loss or accurate regression alone as proof of policy improvement. Track prediction calibration and decision quality, especially beneficial requests missed, harmful requests made, and position/bytes used. For final selection prefer a fixed seed or a predeclared validation-selected configuration; do not choose a seed using test results.

**Optional targeted input ablation, only after A/B with 61 inputs:** append the current 128-D dequantized compact feature (available before REFINE) and elapsed audio time in seconds from current frame index (not remaining duration or total length). This gives 190 inputs. Use train-only mean/std for the appended compact values if needed, with an epsilon and stored scaler; divide elapsed time by fixed 10 s, not true clip length. Keep 61 original features unchanged. Train identical A/B models on exactly the same labels/partitions. This tests whether probabilities alone conceal useful information about representation quality and future request opportunities. Do not include large-CNN replacement features before retrieval, complete-clip statistics or oracle outcomes. Keep baseline 61 results. This is a separate representation experiment, not a silent replacement of V2.

If raw boundary gains are present but net gains are usually negative, saved costs can support a separately declared validation-only sensitivity of byte coefficient (0, 0.025, 0.05 with 0.05 primary); keep the same 9,000-byte cap and delay coefficient. Report latency/traffic and do not claim that reducing the penalty establishes a better policy unless actual matched metrics support it. Do not force REFINE usage.

## 8. Evaluation and success criteria

Primary question: **does allowing the learned gate to select REFINE improve over the identical frozen selective-WAIT backbone without REFINE?** This is the cleanest attribution of incremental value. Also compare against:

- Immediate REPORT; fixed one-batch WAIT; uncertainty-only REFINE; original adaptive and no-PCM adaptive; guarded no-PCM; original frozen 2 s V1 three-action policy.
- B with no REFINE; B with existing uncertainty-triggered REFINE (optional matched-backbone heuristic, apply same legality and one-request cap, use 0.15 minimum hysteresis margin threshold as documented; record definition before looking at validation).
- B + V2-A; B + V2-B; optional privileged B+best-single-REFINE diagnostic on training (and labeled validation diagnostic if useful, never a deployable competitor).

Use same deadline, split, scorer coverage, audio model, hardware timing, budget. Use the same V1 environment mechanics for direct V2 vs B and other feasible matched comparisons. The legacy runner has different arrival-draining semantics; preserve published results and show any matched-environment reruns separately, with discrepancies explained. Do not change old baselines to make V2 appear better. Ensure no-refine fallback reproduces B exactly in nominal replay. Include measured gate/backbone observation+selection overhead if available and separately replay charging a fixed validation-calibrated cost; do not use test-derived overhead.

Report pooled timely and ordinary boundary micro-F1, timely TP/FP/FN, mean/p95 frame reporting delay, nominal late-frame counts and boundary lost TPs, additional PCM bytes, requests/clip, fraction of clips requesting, REPORT/WAIT/REFINE counts, invalid actions, controller runtime, paired source-group bootstrap differences (2,000 draws, fixed seed) versus B, REPORT and guarded no-PCM. Include useful/harmful request diagnostics from the branch tables. Report changes in ordinary F1 to distinguish timing and prediction effects. Never label frame delay as event-onset latency.

Validation is for choosing thresholds, checkpoint and deciding whether a second iteration or ablation helps. **Do not reopen the 138 internal-test recordings for V2 development or selection.** They have already been evaluated and influenced our research direction, so even a later frozen internal retest is not fresh independent evidence. Keep the reserved public evaluation set untouched until a single final protocol/configuration is frozen; use explicit source grouping/overlap checks and report pretrained-model exposure caveats. If public evaluation requires the dataset adapter noted in the earlier audit, do not disguise it as validation. Public download and final evaluation can be separate future tasks. Report validation-only results for this Codex run. A positive validation difference is preliminary, not a confirmatory generalization claim. Do not promise improvement.

## 9. Optional joint controller experiment (later, not required for the first V2 run)

The previously discussed direct three-action alternative remains useful if the fixed B limits improvement. At a visited state, branch REPORT, WAIT, REFINE and continue each using the same frozen policy; learn two regression targets `G_WAIT - G_REPORT` and `G_REFINE - G_REPORT` with an MLP and legal masks, then choose the best beneficial action. Generate states from causal behavior policies and the new policy in later rounds to handle changed histories. Unlike the fixed-backbone gate, arbitrary WAIT/REPORT changes alter the entire pre-refine path, so do not reuse its one-dimensional candidate table for this joint policy. This is a separate ablation, not needed until the targeted REFINE question is answered. It also allows future investigation of a better WAIT selector if desired.

## 10. Implementation checklist and deliverables

1. Inspect V1 code, tests, configs, manifests, frozen checkpoint hashes and original baseline artifacts. Reuse prepared data/environment, avoid dependency reinstall. Freeze V2 protocol, initial settings and split. Verify B and exact one-request budget invariant.
2. Build separate reusable trajectory generator, branch snapshot/restore, and scorer/return adapters. Run smoke tests on a fixed small training subset and validate same-prefix inputs, labels invisible at inference, expiry, budget, EOF, chronology, deterministic snapshots and causal B action selection. Assert no-refine fallback identity, direct complete-return differences equal step-reward sums, raw cost accounting, candidate index and history cache correctness. Test first/last candidate, illegal action, no eligible positions, ties, exhausted budget, and examples where REFINE changes future B actions.
3. Generate initial pilot tables and diagnostic described above. Save progress, counts, headroom, actual runtime, and positive/negative target distribution. Generate full 639 train and independent 137 validation tables if feasible; do not generate test tables. Use resumable shards with hashes/config. Verify lookup equals full execution for deterministic gates, including defer targets chosen strictly later and no-request fallback.
4. Implement and smoke-train V2-A; train full model, select checkpoint/threshold using validation and preserve no-refine option. Then implement V2-B using actual frozen continuation and existing branch tables; train and compare. Use multiple seeds for promising fixed configuration(s). If no gain or headroom, report clearly and diagnose, do not redesign everything. Only perform optional ablations separately if justified by diagnostics and available resources.
5. Save configurations, code and provenance, raw targets, logs, checkpoints, validation JSON/CSV and plots, diagnostics, exact commands, correctness tests and limitations. Create `Controller_V2_Results.md` describing what was completed, metrics for B/A/B variants and comparison policies, and whether REFINE genuinely improves beyond selective WAIT. Save selected settings before any future external evaluation. Preserve all previous files; do not commit or push automatically. No firmware deployment or audio-model retraining in this task.

**Supporting local documents:** `Controller_V1_Design.md`, `Controller_V1_Results.md`, `Controller_Deadline_Sweep.md`, `Controller_Training_Preparation.md`, and `Controller_Preparation_Results.md`. Results and source details above are grounded in these reports; V2-A/B, choice of backbone, thresholds, hyperparameters and optional ablations are new design decisions. Actual repository interfaces and measured V2 behavior remain to be verified by Codex locally.
