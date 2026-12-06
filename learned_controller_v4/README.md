# Controller V4: objective alignment

Separate reward-coefficient experiment reusing the exact V3 architecture, causal
features, training-only normalization, ranking loss and saved complete outcomes.
Only delay price varies: 0, 0.0025, 0.005, 0.02. No audio models are trained.

From the project root, using the prepared environment:

```bash
export MPLCONFIGDIR="$PWD/cache/matplotlib"
export OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
./.conda/bin/python -u -m learned_controller_v4.run --stage prepare
./.conda/bin/python -u -m learned_controller_v4.run --stage pilot
./.conda/bin/python -u -m learned_controller_v4.run --stage all
./.conda/bin/python scripts/audit_controller_v4.py
./.conda/bin/python scripts/report_controller_v4.py
```

`prepare` independently reconstructs reward from V3 outcomes and creates four
label sets without inference. `pilot` checks arithmetic, masks, loss and a small
two-epoch fit. `all` executes four coefficient workers, three seeds each, and
compares final policies against saved matched-mechanics validation baselines.
`--stage worker --coefficient 0.005` runs one coefficient; `--stage combine`
rebuilds aggregate comparisons from completed workers. Completed runs are reused;
an incomplete training log raises an error to avoid destroying its provenance.

Each training run saves two checkpoints: highest validation timely boundary F1
under mean <=850 ms and p95 <=1400 ms, and the unconstrained best over the same
observed epochs. The unchanged common margin grid is evaluated through complete
recording replay. Early stopping follows the constrained selector. Each chosen
controller is replayed with REFINE allowed, masked, and with measured p95 CPU
overhead charged. No test or public evaluation partition is used.

`data.py` stores utility/byte and summed-delay components separately from original
outcomes. `train.py` imports V3 loss/network; `common.py` imports the frozen replay.
Original simulator rewards remain visible; V4 adds `v4_return` per episode and
`mean_reward` at the specified coefficient, plus a common `mean_original_reward`
at 0.02. Reward rescoring has no effect on observations or environment mechanics.

Outputs: `output/controller_v4`; report: `../Controller_V4_Results.md`.
Selected model loading:

```python
from learned_controller_v4.common import OUT
from learned_controller_v4.train import load_policy
policy, saved = load_policy(OUT / '0.005' / '2026', 'constrained')
# policy(env) returns 0 REPORT, 1 WAIT, or 2 REFINE with the original legal mask.
```

All prior versions, checkpoints, frozen audio source/models and splits are
verified by hashes. Archive only V4 output to a new sibling path before a fresh
reproduction; never remove previous experiment outputs.
