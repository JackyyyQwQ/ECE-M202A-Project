# Controller V1

Implementation of the parent workspace's `Controller_V1_Design.md`. Only this
package is new; legacy replay/controller/scorer, audio models, DSP, and firmware
are imported unchanged. Run from the repository root with its prepared Python:

```bash
export MPLCONFIGDIR="$PWD/cache/matplotlib"
./.conda/bin/python -u -m learned_controller_v1.run --stage checks
./.conda/bin/python -u -m learned_controller_v1.run --stage smoke --deadlines 1200
./.conda/bin/python -u -m learned_controller_v1.run --stage all --deadlines 1200 1000
```

`all` includes acceptance, training-only rho and restricted oracle, smoke
training, full experience generation, full training, validation selection,
checkpoint freeze, internal-test baselines and learned/overhead evaluations.
Completed stages are reused. Interrupted **experience generation** resumes by
recording. Interrupted training restarts deterministically from seed; it does
not silently resume optimizer steps. Move an incomplete training directory
aside before restarting to retain an unambiguous epoch log. Finished training
is reused. Implementation hashes prevent mixing changed code with frozen runs.

## Interfaces

- `core.Environment.reset()` returns `(observation, mask)`.
- `step(action)` returns `(next_observation, reward, done, next_mask, info)`.
- `snapshot()` / `restore()` copy all mutable episode state, while sharing
  immutable inference-cache arrays. One action finalizes one chronological
  frame. `info` includes boundary-utility increments and resource-cost terms.
- `data.FrozenRuntime` loads frozen models once. `clip(record)` is a context
  manager that flushes cached DSP/int8 features, PCM, chunk-CNN features and
  BiGRU prefix predictions on exit. Keys include prefix and refinement frame.
- `train.Policy(state, mask)` returns the legal maximum-Q action with stable
  REPORT/WAIT/REFINE tie-breaking. Terminal states are never passed to it.

## Reconciliations with legacy replay

Legacy baseline evaluation calls `replay_controller_eval.evaluate_clip`
directly. Acceptance checks also compare an isolated legacy-mode adapter on
three fixed training recordings, six policies and both deadlines, matching
events/probabilities, report times, requests, counts, bytes and scorer results.

V1 drains packets whose modeled arrival is already past at decision boundaries
and after optional work, charging the existing per-batch head allowance once.
Legacy replay consumes the next batch only when needed. Packet availability
estimates use calibrated arrival spacing and already incurred contention, not
future observations. An ordered `PCM STREAM_END` is modeled immediately behind
the final feature packet, as the firmware queues that marker after its feature
stream. EOF becomes visible only when that packet is received; recording length
is not a network input. The exact marker transit time is not hardware-calibrated.
No terminal offset is fabricated and initial/tail coverage remains unchanged.

PCM expiry feature 57 is the conservative continuous-capture estimate
`(request_start + 32000)/16 - now_ms - 100`, in seconds. It can be negative
after a finite fixture stops capturing even when the retained interval is still
physically available; feature 58 and the mask use the original precise
availability rule. Charged application bytes and the existing replay wire-byte
counter are identical here (PCM payload plus ASCII protocol framing).

Legacy action counters count REPORT after WAIT as well as WAIT. V1 counters
have one chosen action per finalized frame; REPLACED_FEATURES is an additional
diagnostic, not an action. Baseline counters are preserved rather than silently
reinterpreted. `boundary_matches_lost_to_deadline` is ordinary TP minus timely
TP, not a claim about a fixed correspondence between Hungarian matchings.

## Data and artifacts

`output/controller_v1/config.json`, `splits.json`, `provenance.json` and
`implementation_hashes.json` freeze configuration, source groups/audio hashes,
frozen inference/DSP/timing/annotation identities, and implementation code.
All derived files live under ignored `output/controller_v1` or
`cache/controller_v1`. The cache uses **trusted local pickle files** created by
this implementation; do not load caches from untrusted parties. Audio hashes
and inference signatures must match before reuse.

Each deadline has its own rho, headroom diagnostic, experience directory,
smoke/full training checkpoints and logs, test freeze, per-recording evaluation
JSONs, paired bootstrap intervals, and CSV comparison. Test labels never select
checkpoints or settings. Synthetic/public audio is unused in V1.

Experience shards are compressed NPZ files, one per training recording.
`metadata.json` gives recording/source/split IDs, schemas, deadline, rho,
reward configuration and provenance hashes. Row arrays include:

- `state,next_state`: float32 `[N,61]`; `mask,next_mask`: bool `[N,3]`.
- `action`: int32; `reward`: float32; `done`: bool. Terminal next vectors and
  masks are zeros. Actions are checked against their current masks.
- `behavior,seed,frame,history,next_history,prefix,next_prefix`: rollout and
  state identities. Behavior IDs index the frozen configuration. A prefix is
  `[received_batch_count, refined_frame]`, with -1 meaning unrefined.
- `before_ms,finalization_ms,duration_ms,extra_delay_ms`, budget before/after,
  PCM interval start/availability/lifetime and charged bytes.
- `counts_before,counts_after`: timely `[TP,FP,FN]`; `boundary_reward`,
  `delay_cost`, `bytes_cost` permit reward-weight reanalysis.

Per-recording JSON sidecars retain behavior-episode returns, requests, reward
telescoping results and action/history coverage. They also count exact
nonterminal successor identities supported by visited decision states. All
legal actions are branched at visited states; this is **not** exhaustive
coverage of all possible histories. Initial seven-continuation smoke data had
weak exact successor support for REFINE. Before full training, generation was
expanded to thirteen continuations: REPORT, current/guarded adaptive, random,
and targeted REFINE at/after frames 0, 10, 30, 50, 70, 90, 100, 120 and 140.
The initial coverage run is retained under `initial_coverage_run`; no test data
informed this expansion. Exact history coverage remains limited and is reported.

The restricted oracle searches one legal WAIT or REFINE at every tenth frame
of a REPORT trajectory, followed by REPORT, plus the no-action candidate.
Labels choose the best candidate per recording. Real deadlines, retrieval
latency, contention and bytes are charged. This is a diagnostic, not an optimum.

The learned policy's reported runtime measures neural selection and masking,
excluding frozen audio inference and observation assembly. Standard comparisons
do not add it to legacy timing. A separate test replay charges the selected
checkpoint's validation p95 selection time at each frame. Legacy baselines are
unchanged. Actual action execution rechecks PCM validity after added overhead;
an expired request falls back to REPORT and increments the invalid counter.
