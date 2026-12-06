# Controller V3

One 190→128→128→3 ReLU MLP ranks REPORT, WAIT and REFINE. Training uses supervised, complete-rollout return comparisons weighted by the absolute return gap; no target network, TD bootstrap or separate refinement gate is used.

The existing V2 190-input feature definition/scaler, V1 environment, 2,000 ms deadline, 9,000-byte cap, reward and frozen audio stack are imported without edits. Data and evaluation are restricted to the original train/validation partitions.

```bash
export MPLCONFIGDIR="$PWD/cache/matplotlib"
./.conda/bin/python -u -m learned_controller_v3.run --stage pilot
./.conda/bin/python -u -m learned_controller_v3.run --stage all --workers 4
./.conda/bin/python scripts/audit_controller_v3.py
./.conda/bin/python scripts/report_controller_v3.py
```

- `core.py`: protocol, causal inputs, ranking network/loss, legal masked selection, replay, preservation.
- `data.py`: exact V2 reuse, missing action branches, post-refinement histories, resumable targets.
- `checks.py`: pairwise loss, masks/ties, exact input reuse and state checks.
- `train.py`: all three seeds, real validation rollouts for every margin/epoch, saved optimizer/checkpoints and ranking diagnostics.
- `diagnostics.py`: same-state counterfactual outcomes on the selected V3 policy's actual trajectory, continuing with that same policy.
- `run.py`: pilot/full orchestration, matched references, overhead and no-refinement ablations, iteration assessment.

`output/controller_v3/targets/{train,validation}` contains per-recording NPZ arrays and compressed full-outcome JSON sidecars. All backbone-path states are included. Post-refinement histories use outcome-independent request-position quartiles and every-tenth-frame sampling plus first/last states. Reused outcomes require matching histories and the exact frozen V1 REPORT/WAIT continuation. Fresh branches are never filled with hypothetical zero returns. Illegal entries are zero placeholders excluded by masks.

Validation cannot use V2's single-request lookup once REPORT/WAIT decisions change. It runs the complete environment at each epoch and margin. Margins subtract from optional-action scores, not return targets; they are score units. Equal-return tolerance is 1e-10. Full fitting retains float64 return targets; the initial smoke used float32 targets before that precision safeguard was added.

Seed 2026 is primary. All seed settings, logs, selected/last weights, nominal/overhead/no-refinement traces and on-policy diagnostics are retained. Diagnostics test every chosen request plus every tenth visited decision; missed-opportunity counts apply to that sampled set. Their continuation is V3, whereas initial training-target continuation is the frozen V1 backbone. These diagnostic outcomes are not silently reused as training labels.

Completed stages are reusable under frozen source/protocol hashes. Existing V1/V2 code and outputs are preserved. Inference caches may be extended. There is no internal-test/public-evaluation stage and no commit/push behavior.
