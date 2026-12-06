# V1.2: frozen DDQN action margins

This separate experiment gates WAIT and REFINE by their own minimum Q advantage
over REPORT, then chooses the original highest legal Q score. No training or
reward changes occur. Only the original train/validation partitions are allowed.

Run from the repository with the prepared `.conda/bin/python` interpreter:

```bash
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/cache/matplotlib"
.conda/bin/python -m learned_controller_v1_2.prepare
.conda/bin/python -m learned_controller_v1_2.run --stage all
.conda/bin/python -m learned_controller_v1_2.analyze
.conda/bin/python -m learned_controller_v1_2.plots
.conda/bin/python -m learned_controller_v1_2.audit
.conda/bin/python -m learned_controller_v1_2.report
```

Outputs are isolated in `output/controller_v1_2`; prior resources are read only.
The grid is sealed from training Q values before validation. Stage A disables
REFINE. Stage B holds WAIT at zero or its Stage-A feasible selection while
sweeping REFINE independently. Every grid point receives full causal replay.
The zero controls are checked against saved V1.1 validation traces.

Use `Policy(spec, wait_margin, refine_margin)` with the original environment;
`None` masks that optional action. A zero pair exactly reproduces the original
masked argmax. No negative margin or forced action is supported by the protocol.
The wrapper uses no labels, future frames, outcome lookup or recording duration.

The parent `Controller_V1_2_Results.md` contains complete findings and limitations.
