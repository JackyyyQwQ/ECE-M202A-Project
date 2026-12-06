# Controller V5: direct recording-level optimization

One 190→128→128→1 ReLU MLP with sigmoid output defines a conditional request
hazard at each legal position. The frozen V1 REPORT/WAIT backbone runs before and
after the sole permitted PCM request. Every possible first-request position and
the never-request case therefore has an exact saved complete outcome in V2.

For hazards h_i, first-request probabilities are h_i product_(j<i)(1-h_j);
never-request probability is product_j(1-h_j). Training uses float64 log survival
and optimizes the ratio of expected pooled timely TP/FP/FN, with either no cost or
0.005 times expected mean wire bytes / 9000. This is not regression, pair ranking,
DDQN, a per-recording F1 average, or an average of minibatch F1 ratios.

The two-pass chunk computation holds parameters fixed, first obtains pooled
totals, then backpropagates each recording chunk against the exact derivatives of
the pooled objective. One Adam update follows the entire training partition.
No model input includes ground truth, outcomes, future features, or clip length.

```bash
export MPLCONFIGDIR="$PWD/cache/matplotlib"
export OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
./.conda/bin/python -u -m learned_controller_v5.run --stage prepare
./.conda/bin/python -u -m learned_controller_v5.run --stage pilot
./.conda/bin/python -u -m learned_controller_v5.run --stage all
./.conda/bin/python scripts/audit_controller_v5.py
./.conda/bin/python scripts/report_controller_v5.py
```

`prepare` compacts and verifies existing saved outcomes and runs the cheap
communication sensitivity diagnostic. It generates no new inference trajectories.
`all` trains both variants with three seeds, then serially evaluates selected
controllers and traffic-matched controls through actual causal replay. Evaluation
can resume with `--stage evaluate` without retraining. Training alone is
`--stage train --variant accuracy` or `--variant communication`.

Validation lookup is exact under the fixed-backbone/single-request construction.
All thresholds of each selected checkpoint are checked on all 137 validation
recordings with actual replay. Full selected event/action/time traces are compared
with V2 source outcomes. Both constrained (mean<=850 ms, p95<=1400 ms) and
unconstrained selections, REFINE-disabled replay, measured CPU-overhead replay,
uncertainty controls and five matched-traffic random retrieval seeds are saved.

Only train/validation partitions are loaded. The original 190 inputs/scaler,
2,000 ms deadline, 9,000-byte masks, models, firmware and DSP remain unchanged.
No additional feature-history experiment is launched automatically.

Outputs are in `output/controller_v5`; the report is `../Controller_V5_Results.md`.
The original source manifest and diagnostic integer-serialization repair are
retained separately; the repair did not change training or require new fits.
Archive the V5 output directory under a new name before a fresh reproduction.
Completed stages are reused; interrupted training logs are never overwritten.
