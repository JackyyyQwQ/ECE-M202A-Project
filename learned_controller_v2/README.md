# Controller V2

This package imports the frozen V1 replay environment and audio runtime. It adds a supervised, one-request refinement gate around the validation-selected 2,000 ms V1 network, restricted to REPORT/WAIT. It does not change the original controller, environment, audio models, DSP, firmware or scorer.

Run from the project directory using the prepared environment:

```bash
export MPLCONFIGDIR="$PWD/cache/matplotlib"
./.conda/bin/python -u -m learned_controller_v2.run --stage pilot
./.conda/bin/python -u -m learned_controller_v2.run --stage all --workers 4
./.conda/bin/python scripts/audit_controller_v2.py
./.conda/bin/python scripts/report_controller_v2.py
```

The `all` stage reuses completed pilot/shards/training runs, checks frozen protocol and source hashes, and generates only training/validation data. Workers own disjoint recordings and write their inference caches and table shards atomically. No test rollout is available in this runner.

- `config.py`: fixed protocol, precise training rho, hashes and preservation audit.
- `policy.py`: masked REPORT/WAIT backbone, one-output A and two-output B regressors, causal gates.
- `tables.py`: snapshot each legal request position on the backbone path; complete REFINE-then-backbone rollouts; exact nominal lookup and direct replay.
- `training.py`: MSE fitting; strict-later continuation targets; validation threshold/checkpoint selection; regression and request-quality diagnostics.
- `checks.py`: causality, resource accounting, snapshots, terminal cases, and lookup/replay equivalence.
- `diagnostics.py`: net-return and boundary-utility hindsight comparisons, with actual timing and costs.
- `run.py`: smoke, parallel generation, full A/B fitting, predeclared seed repeats, final direct validation and overhead replay.

Outputs are in `output/controller_v2/`. Each `tables/{train,validation}/*.npz` contains all backbone decision observations, masks, base actions, timing, resource state, history IDs, eligible frame indices and exact marginal gains. The matching `.json.gz` stores the no-request outcome and every complete candidate outcome (events, counts, per-frame finalization times, actions, reward and cost components). The compressed outcome has the array SHA and protocol SHA. These labels/outcomes are never inference inputs.

`targets_B/{train,validation}` stores the now/defer targets, next selected candidate/frame and frozen continuation predictions. The selected A seed-2026 gate is the continuation for every B seed. The reverse scan uses only that causal gate's later choices; it does not select the best future outcome.

Each training directory retains all epoch/threshold evaluations, the selected and last model/optimizer states, selected lookup results, regression/request diagnostics, final full validation replay, and a separate overhead-charged replay. A `None` threshold means never retrieve. Primary conclusions use seed 2026; extra seeds are dispersion checks under the frozen repeat criterion, not replacements chosen from test performance.

The shortcut requires deterministic timing, an unchanged backbone, and at most one request. If those assumptions change, regenerate the tables or use complete replay. The direct replay check keeps events, counts, F1, actions and timestamps exact; only boundary-error MAE permits a 1e-9 ms tolerance for cross-process summation order. Runtime measurements cover observation assembly plus selection and are separately charged using validation p95.
