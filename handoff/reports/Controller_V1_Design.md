# Controller V1 — ALERT-inspired learned controller

**Project:** Deadline-Aware Collaborative Audio Inference (ECE M202A / P13)  
**Date:** December 4, 2026  
**Target branch:** `feasibility-checkpoint`  
**Reviewed baseline commit:** `1cf5eaecb47aed4e5705b3ee1d4396b6c5926417`  
**Status:** Agreed initial design; implementation and training pending.

## 1. Objective and scope

Replace the existing rule-based laptop controller with a learned policy that selects **REPORT, LOOKAHEAD (WAIT), or REFINE**. The primary objective is higher **timely boundary micro-F1** under matched deadlines and communication budgets, with reporting delay and PCM traffic as secondary costs.

The research reference is *ALERT: Learning Trigger Functions for Early Classification of Time Series using Deep-RL*:

- Paper: https://arxiv.org/html/2502.06584v2 (especially Sections 3.1–3.6 and Appendix A.3).
- Author-linked implementation: https://github.com/aurelien-renault/ALERT

Adopt ALERT's separation of the pretrained predictor and the decision policy, offline experience generation, and Double DQN training. Our problem differs from ALERT's two-action stopping task: REPORT finalizes a frame rather than the whole recording; WAIT introduces new features; REFINE changes features, uses a shared byte budget, and affects subsequent arrivals and predictions. The design below is our adaptation, not a reproduction of the paper. ALERT source-code inspection remains pending and is not a prerequisite for implementing this specification independently. Do not copy unverified external code.

**Keep fixed:** DSP, rolling normalization, the deployed small int8 CNN (Model 1), the original DCASE large CNN for REFINE, the frozen BiGRU/classification heads (Model 2), and Nano firmware/protocol. Preserve the original controller, baseline policies, and scorer. The learned controller runs on the laptop. Only the new controller's weights are trained.

## 2. Existing system and readiness

The December 4 preparation report confirms that the local `.conda` environment, TensorFlow 2.18.1, frozen model assets, source checkouts, and two local audio corpora are ready. The single-recording and 25-recording desktop replay tests passed. No Nano or USB cable is required for the development and training tasks below.

Use the hardware-calibrated `receiver/replay_controller_eval.py`, not the old `scripts/controller_sim.py`. Inspect `receiver/controller.py`, `receiver/usb_detect.py`, and `receiver/score_usb_traces.py` before implementing a new policy interface. Verify the active checkout and prepared environment rather than reinstalling or recopying resources.

| Existing configuration | Value |
|---|---|
| Small CNN | `models/distill/ds_w0125_window2/student_int8_block5.tflite` |
| Input / useful output | 56 × 128 log-mel values / 5 × 128 feature values (existing valid output slice) |
| Feature spacing / batch interval | 64 ms / 320 ms |
| Modeled first host batch arrival | 1,146 ms |
| Modeled BiGRU allowance | 14 ms first prefix; 2 ms later prefixes |
| PCM retention | 2 s |
| REFINE | 256 ms PCM (4,096 samples), one feature replaced |
| Modeled REFINE cost | 105.421 ms retrieval + host recomputation, per existing timing implementation |
| Modeled contention penalty | 61.704 ms per request, carried to later batches as in existing replay |
| Communication budget | 9,000 application bytes per recording (approximately one retrieval) |
| Evaluated deadlines | 1,000 and 1,200 ms |
| Hysteresis | 0.5 onset / 0.3 offset |

Use the existing timing implementation as the source of truth. Do not charge modeled computation or communication twice. Timing parameters are based on short hardware tests; they do not guarantee sustained real-time performance. The simulator uses nominal frame-end deadlines for action decisions, while the scorer uses annotated boundary deadlines for timely matches.

## 3. State / observation space — 61 dimensions

At each decision, the controller observes the earliest unreported feature frame `i`, using only information currently available to the laptop. All ten DCASE class probabilities are independent multilabel sigmoid scores; do not treat them as a mutually exclusive categorical distribution. The full simulation state includes additional history, but the neural network receives the following fixed-length observation.

Use a stable ordering of the detector's ten classes, recorded in the feature schema and checkpoint metadata. Let `p_i` be the ten probabilities at frame `i` under the current arrived feature prefix and completed refinements. Let `active` be the ten hysteresis flags after the last finalized frame (before processing frame `i`).

### A. Prediction features (50)

| Zero-based indices | Feature | Dim. | Definition |
|---|---|---:|---|
| 0–9 | Current probabilities | 10 | `p_i` |
| 10–19 | Active event states | 10 | `active[c]` in {0, 1} |
| 20–29 | Signed hysteresis margins | 10 | `p_i[c] - (0.3 if active[c] else 0.5)` |
| 30–39 | Previous-frame probability difference | 10 | `p_i - p_(i-1)` if available; otherwise zeros |
| 40–49 | Next-frame probability difference | 10 | `p_(i+1) - p_i` if already available; otherwise zeros |

Compute the probability differences using the same current-prefix BiGRU inference and current refinement history. Do not overwrite previously committed reports merely because a newer inference changes their probabilities. The next audio frame is not necessarily in the future from the laptop's perspective: several feature positions arrive together. It is legal to use its probabilities only once they have actually become available to the controller in simulated time.

### B. Timing and queue features (6)

| Index | Feature | Scaling / definition |
|---|---|---|
| 50 | Frame latency | `(now_ms - frame_end_ms) / 1000` |
| 51 | Nominal deadline slack | `(frame_end_ms + deadline_ms - now_ms) / 1000`, signed |
| 52 | Estimated time until next batch | Causal schedule estimate, in ms / 1000; use nominal 320 ms if no better causal estimate is available |
| 53 | Estimated REFINE duration | Current modeled estimate in ms / 1000; initially 105.421 ms |
| 54 | Position within batch | Zero-based position 0–4 divided by 4 |
| 55 | Arrived but unreported frame count | Count including current frame / 5; may exceed 1 |

Do not use the actual unobserved arrival time, future measured delays, or complete recording length as shortcuts. If the next batch is not expected because EOF is already known, use a documented finite placeholder (initially 0) for its estimated time and mask WAIT. Use the same timestamp convention as the existing controller. The queue is counted using frames genuinely received, not the precomputed full feature array.

### C. Resources and availability (5)

| Index | Feature | Scaling / definition |
|---|---|---|
| 56 | Remaining communication budget | Remaining charged application bytes / 9000 |
| 57 | Remaining PCM lifetime | Estimated ms until oldest required PCM expires / 1000, signed; use 0 if the interval is undefined |
| 58 | PCM interval available | Binary, from existing ring-buffer/request validity rules |
| 59 | Previous-frame probability available | Binary |
| 60 | Next-frame probability available | Binary |

**Total: 50 + 6 + 5 = 61.** Use `float32`, fixed scaling as above, no fitted scaler initially. Do not clip signed margins or slack to [0, 1]. All inputs must be finite. The action mask is supplied separately from the 61-vector. Ground truth, oracle outcomes, unreceived features, future PCM, and full-CNN results before a successful REFINE must never enter observations.

No optional-action-already-taken input is needed in V1 because a learned decision commits to one action and finalizes that frame. The environment still tracks pending work and enforces the restriction.

## 4. Action space and environment contract

Use a fixed discrete mapping:

| ID | Action | Execution |
|---:|---|---|
| 0 | REPORT | Finalize current probabilities immediately via existing event reporter. |
| 1 | LOOKAHEAD / WAIT | Wait for the next feature batch, rerun Model 2 on the enlarged available prefix, then finalize the same frame. |
| 2 | REFINE | Request existing 256 ms PCM interval for this frame; use frozen original CNN to replace one compact feature, rerun Model 2, then finalize the frame. |

Keep chronological reporting and causal hysteresis. Once finalized, a frame is never revised. A successful REFINE modifies the received feature history and consumes the budget; later states and predictions must reflect both. WAIT may also block later already-arrived frames in the reporting queue. After a frame is finalized, advance to the next eligible decision state; advance simulated time to the next arrival if necessary. Every action finalizes exactly one frame, with the existing end-of-stream handling preserved or explicitly reconciled where needed. No WAIT → REFINE, repeated WAIT, or repeated REFINE for a single frame in V1.

**Action masking:** REPORT is always selectable, even if already late (it does not guarantee a timely match). WAIT requires nominal slack >= 335 ms and no known end of stream preventing the operation. REFINE requires nominal slack >= 125 ms, availability of the precise PCM interval, >= 9,000 remaining application-budget bytes under the existing rule, and sufficient bytes to cover the request as accounted for by the environment. Maintain the existing buffer-expiry and transport validity checks. These nominal safety margins are not hard guarantees relative to unknown annotated event times. Do not use the existing confidence threshold or WAIT-first priority as hard masks; the network is supposed to learn those preferences.

Reuse actual replay action semantics and accounting, including arrivals during optional actions, host computation allowances, contention, and EOF. If the existing code differs from the intended V1 contract, retain legacy behavior for baseline runs, implement V1 separately, and document the difference instead of silently changing baseline results. EOF information may only become visible when available under the receiver protocol; resolve a pending WAIT safely if the stream ends. No free future context or terminal time shortcut.

Select the maximum Q among legal actions (tie-break REPORT, then WAIT, then REFINE). Apply masks in data generation, exploratory actions, online selection during evaluation, and Double DQN target selection. No legal-action selection is necessary at a terminal state.

## 5. Reward function

Timely boundary F1, not frame classification accuracy, is the main objective. The metric matches onsets and offsets separately, by class and boundary type, with the existing timestamp tolerances and one-to-one matching. Timely matches additionally require the report to occur no later than the annotated boundary time plus the evaluated deadline. Use the existing coverage and scorer semantics. A correct but late boundary does not receive timely true-positive credit.

### 5.1 Boundary utility

For pooled counts, `F1 = 2TP / (2TP + FP + FN)`.

For each deadline, calculate `rho` once from the immediate-REPORT **training partition** using pooled timely boundary micro-F1. Hold this value fixed during training and validation. Define:

```text
U = 2*TP - rho*(2*TP + FP + FN)
R_boundary = U_after - U_before
```

Use timely counts from the same matching semantics as the existing scorer, not frame-level correctness. For incremental rewards, match the finalized report prefix against the fixed eligible ground-truth boundaries for the whole recording, with future labels accessible only to reward computation. Keep the eligible reference set and coverage fixed across actions; unmatched eligible references are FNs in the prefix score. Recompute matching when required; do not assume matches are immutable if the scorer can reassign them. At episode start the report prefix is empty. At the end, reconcile any scorer/EOF bookkeeping to the exact final counts. Check that the sum of incremental boundary rewards equals `U_final - U_initial`. No double-counting of missed boundaries or terminal penalties. The label set and matching results must not become observation features.

This is an F1-inspired additive surrogate, not a guarantee of maximizing F1. For fixed reference coverage, `U_final = 2*(1-rho)*TP - rho*FP - rho*FN`; the reference count contribution at the start is policy-independent. Use actual pooled timely F1 to select and compare models.

### 5.2 Additional delay and communication costs

Precompute immediate-REPORT reference frame-finalization times on the same recording with the same timing configuration. For each finalized frame:

```text
extra_delay_ms = max(0, finalization_time_ms - report_baseline_time_ms)
C_delay = 0.02 * extra_delay_ms / 320
C_bytes = 0.05 * newly_charged_PCM_application_bytes / 9000
reward = R_boundary - C_delay - C_bytes
```

Charge queueing delay on affected later frames when they are finalized, not twice at both action and later frame. Charge retrieval bytes exactly once when the request is accounted for, including charged protocol overhead under the existing budget convention. Report both budget-accounted bytes and the existing wire-traffic metric if they differ. Do not charge the fixed feature stream to the incremental retrieval penalty. The 0.02 and 0.05 weights are initial experimental choices, not values established by ALERT. Store reward components separately so coefficients can be changed without rerunning frozen-model inference when possible.

## 6. Episode and training-experience generation

One complete audio recording is one episode. Reset per-recording normalization, event reporter, queue, timing, PCM and budget state exactly as in current replay. Keep the full simulator state (including refined features, past reports and pending actions) distinct from the 61-dimensional observation. The observation is a compact, partially observed representation; it is not asserted to be a mathematically sufficient Markov state.

Implement a separate reusable environment/adapter exposing `reset`, observation/mask extraction, `step`, and a reliable snapshot/restore or equivalent branch mechanism. Do not rewrite the frozen encoder, BiGRU or scorer. Preserve baseline results before and after the adapter change. A transition goes from the current decision to the next unreported-frame decision, or to the recording terminal state, and includes the whole chosen action duration.

Generate an offline experience buffer from training recordings. Visit states using immediate REPORT, current adaptive, guarded adaptive, seeded random legal choices, and exploration policies that vary the timing/location of feasible REFINE. Include optional-action histories, not just all-REPORT histories. From each visited state, simulate all legal alternatives from the same snapshot, record the resulting transition, and restore before testing another action. Follow a behavior action to continue a rollout; use diverse continuations to cover later states resulting from WAIT and REFINE. Do not exhaustively enumerate all possible recording histories. One-step branching alone is not proof that all successor-state actions are supported. Track coverage and counts by action, deadline, budget, and post-refinement/queue history; expand targeted rollouts where support is weak.

Save transitions in a reproducible, documented format, including:

- `state` (61), `action` (0/1/2), `reward`, `next_state` (61), `done` (recording terminal), current and next legal-action masks (3 each).
- Recording/source ID, split, deadline, frame index, behavior policy, seed, history identifier, simulated time/action duration, feature-prefix identity, raw boundary-utility components, finalized report times, extra delay, PCM charge and available buffer/budget.
- Frozen model hashes, data/annotation hashes, upstream commit, DSP and timing configuration, observation schema, reward weights, and generator version.

Terminal transitions must not bootstrap; use a finite placeholder for terminal next observation and an empty mask. Save train experiences separately from validation/test. Cache encoded features or teacher chunk features if useful, using exact frozen model/provenance and audio positions. Cache BiGRU results by available prefix **and** refinement history. Never substitute whole-clip predictions for causal prefix predictions.

## 7. Data splits

Use the 915 available real recordings for initial controller development. The synthetic 2,045-recording corpus is available for a later extension, but was used for training the compact encoder. The 692-recording public evaluation audio is reserved for final evaluation after freezing the policy; it is not needed for initial training.

Proposed initial split: approximately 70% train (~640), 15% validation (~137), 15% internal test (~138). Use seed 2026 and group by original source video/recording, keeping every frame, PCM crop, alternative action and trajectory from a source in the same partition. Exclude known development sources shared with public evaluation (including `L3SIlxdLGxI` identified in the audit) when creating the new split. Exact counts may vary; persist names, source groups, hashes and counts in a split manifest. Reuse the same split for the two deadlines and all policies. Fit any later learned transforms using training data only. The real corpus has already informed previous project decisions; internal held-out results are not an untouched external benchmark. Pretrained model source exposure is a separate caveat. The unavailable historical 916th WAV is not a blocker.

Do not use `--limit` as a substitute for a fixed split. The current replay CLI lacks a general split/data-root option; implement a separate adapter/runner as needed. Preserve baseline commands. Validation is for checkpoint selection and later hyperparameter experiments; evaluate the internal test only after the model and settings are frozen.

## 8. Network and training configuration

Use PyTorch in the prepared environment. No changes to the frozen audio models. The controller network is a small MLP, chosen as an initial baseline rather than a laptop resource constraint:

```python
nn.Sequential(
    nn.Linear(61, 128),
    nn.ReLU(),
    nn.Linear(128, 128),
    nn.ReLU(),
    nn.Linear(128, 3),
)
```

Output values are unconstrained Q-values, not action probabilities. No softmax.

| Hyperparameter | V1 |
|---|---|
| Algorithm | Offline Double DQN |
| Optimizer / LR | Adam / 1e-4 |
| Mini-batch size | 256 |
| Loss | Huber (SmoothL1, beta=1) |
| Discount factor | 1.0 (finite recording horizon; explicit delay cost) |
| Target network soft update | tau = 0.003 per optimizer step |
| Max epochs | 30 |
| Validation | One complete validation rollout evaluation per epoch |
| Early stopping | 5 evaluations without primary metric improvement |
| Seed | 2026 |

Initialize target weights from online weights. Sample shuffled offline training transitions. Double DQN target for nonterminal transitions:

```text
a_star = argmax over legal a' of Q_online(s', a')
y = r + gamma * Q_target(s', a_star)
```

For terminal transitions, `y = r`. Optimize Huber loss between `Q_online(s, a)` and `y`; update target with Polyak averaging. Check finite Q-values/loss, mask correctness and action support. A gamma of 1 is intentional for finite episodes, not a guarantee of stable offline value learning; diagnose instability or unsupported-action optimism rather than silently changing the agreed configuration. Save logs, checkpoint(s), optimizer/config metadata, and validation metrics. Select best checkpoint by highest pooled validation timely boundary micro-F1; tie-break lower mean frame delay, then lower retrieval bytes. Report training reward and losses but do not select by loss alone.

Train **first at a 1,200 ms deadline**. Run a small smoke training on training-partition recordings, then the full training partition if correctness checks pass. Repeat the experiment with a separate controller/checkpoint for 1,000 ms after the first pipeline works. Recalculate training `rho` for each deadline. Do not mix the two deadline policies or tune using test data.

## 9. Headroom and evaluation

Before the full training run, perform a small oracle-style experiment on the training partition with the *actual modeled deadlines, PCM request cost, contention, coverage and byte budget*. For example, compare feasible alternative actions using labeled outcomes and a fixed continuation policy; permit skipping unnecessary requests. Compare with immediate REPORT. Clearly label the searched alternatives and continuation policy. This is a privileged diagnostic, not a deployable policy or guaranteed optimum. The earlier 38.73% position-oracle boundary F1 excluded timing costs; it is not a timely-F1 target. A weak headroom result should be reported and investigated, but does not by itself prove learning is impossible.

Evaluate complete recordings with the original scorer and matched model, timing, coverage, deadline, and communication constraints. Include:

1. Immediate REPORT.
2. Fixed LOOKAHEAD one batch.
3. Uncertainty REFINE.
4. Existing adaptive without PCM and adaptive with PCM.
5. Guarded adaptive without PCM (200 ms guard; separate experiment).
6. Learned controller V1.

For each policy and deadline record primary **timely boundary micro-F1**, ordinary boundary F1, pooled TP/FP/FN, mean/p95 frame reporting delay, nominal late-frame counts/rate and boundary-deadline failures as distinct metrics, charged PCM bytes and wire bytes, action counts, request validity, and controller inference time. Measure controller runtime on Mac; the initial replay has fixed timing assumptions, so report whether that overhead is included and provide an overhead-aware replay when supported, without changing legacy baselines. Use paired bootstrap intervals over held-out recordings (source-group resampling if appropriate) for differences against REPORT and guarded adaptive; report seeds and interval settings. Do not equate zero nominal late frames with successful timely event detection.

Existing reference: the 25-recording preparation test at 1.2 s produced REPORT 47.83% and adaptive 40.62% timely boundary F1; the historical 916-recording benchmark had REPORT 35.42%, adaptive 31.47% and guarded no-PCM 35.98%. These are sanity references, not results on the new split. Run new matched baselines on the selected partitions. The desired result is improvement over immediate REPORT under the same deadline and budget, preferably also over guarded adaptive. Report negative or inconclusive results rather than forcing a success claim.

## 10. Implementation order and acceptance checks

1. Verify the current environment with `./.conda/bin/python`, locate the existing working replay, and preserve baseline result artifacts. Create a new controller implementation separate from legacy policy files where possible. Do not change existing weights, firmware, or committed result files.
2. Freeze the split and training configuration. Extract state/mask/action logic and a reusable environment. Check legacy replay equivalence on a fixed recording subset, including matching predictions, counts, timing and bytes. If discrepancies arise, fix or isolate them before training.
3. Test 61-element observations, class ordering, scaling, first/last frame handling, arrival visibility, ring expiry, budget exhaustion, WAIT/REFINE eligibility, chronological reporting, EOF, and action-finalization semantics. Verify snapshot/restore and refined-history effects. Perturb inaccessible future data/labels to test that observations do not leak them. Test reward telescoping and exact scorer agreement. Validate terminal targets and legal-action masking.
4. Run the deadline-aware oracle/headroom diagnostic. Generate and validate a small experience buffer; inspect legal-action coverage and data provenance. Generate the full training buffer only after correctness checks.
5. Smoke-test DDQN training, then execute full offline training at 1.2 s, with validation checkpoint selection. Run the same protocol at 1.0 s when the first pipeline is sound. Keep artifacts for each run separate.
6. Evaluate frozen checkpoints with full held-out rollouts and matched baselines. Save comparative results and limitations. No physical Nano required in this phase; hardware deployment/validation comes later.

Suggested deliverables: controller implementation, environment/experience generator, train/eval entry points, focused tests, split manifest, reward/observation configuration, logs, model checkpoints, evaluation JSON/CSV, and `Controller_V1_Results.md` with commands, status, runtime, metrics, and findings. Use ignored output/cache directories for large generated resources and avoid overwriting committed baselines. Do not commit or push automatically.

## 11. Open limitations and provenance

- The 61-dimensional observation, MLP dimensions, reward coefficients, split and training hyperparameters are agreed starting choices, not experimentally optimized settings. The policy cannot observe ground truth or future outcomes.
- Implementation-specific definitions in this document (including fixed prefix-reward coverage, same-prefix neighbor differences, queue count, tie-breaks, and validation selection) make the prior design executable. They should be checked against the actual source and documented if changed.
- Offline action coverage, reward/scorer alignment, and generalization are the main technical risks. The simulator's fixed hardware timing, contention approximation, per-recording reset, limited feature coverage, and frozen REFINE normalization may constrain performance. Physical validation remains necessary.
- No official ALERT code was inspected locally, no learned controller has been trained yet, and the full 915-recording replay has not been rerun during preparation. This document does not claim measured learned-controller performance.

Supporting project documents: `Project_Progress_feasibility-checkpoint_2026-12-03.md`, `P13-handoff.md`, `Controller_Training_Preparation.md`, and the successful updated `Controller_Preparation_Results.md` dated December 4, 2026. Consult current implementation and committed timing/result files if documentation is stale.
