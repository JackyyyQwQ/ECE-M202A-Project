# Frozen V1.3 evaluation extension

This package extends the historical final evaluation without editing it. It uses
the existing calibrated environment, audio models, scorers, paired group
bootstrap and selected checkpoints. It never fits a model or selects a threshold.
All output goes to `output/final_frozen_v13_evaluation`.

```bash
OMP_NUM_THREADS=1 .conda/bin/python -m unittest frozen_v13_evaluation.tests public_controller_evaluation.tests
OMP_NUM_THREADS=1 .conda/bin/python -u -m frozen_v13_evaluation.run --stage seal
OMP_NUM_THREADS=1 .conda/bin/python -u -m frozen_v13_evaluation.run --stage internal
OPENBLAS_NUM_THREADS=1 .conda/bin/python -u -m frozen_v13_evaluation.run --stage analyze --population internal
OMP_NUM_THREADS=1 .conda/bin/python -u -m frozen_v13_evaluation.run --stage audit --population internal
MPLCONFIGDIR="$PWD/output/final_frozen_v13_evaluation/matplotlib" .conda/bin/python -m frozen_v13_evaluation.run --stage report --population internal
```

Sealing first reproduces the three complete saved 137-recording validation
trajectories, verifies equivalent-state original/streaming scores and actions,
checks disabled policies and repeatability, validates the eleven old dispatches,
checks supplementary event counts against sed_eval, and exercises the public
data adapter using development audio only. Protected-population entry points
require this seal. Any changed frozen input is rejected.

The internal stage adds nine V1.3 configurations and explicitly copies the thirty
equivalent historical comparator result files, recording their SHA-256 values.
It does not modify historical results or caches. New V1.3 inference caches use
copy-on-write storage. Gzipped decision logs preserve causal vectors, masks,
scores, selected/executed actions and finalization times. Diagnostic extra score
evaluation is excluded from policy CPU and does not affect simulated time.

Public evaluation, after resources are obtained, uses the same sealed protocol:

```bash
.conda/bin/python -u scripts/fetch_public_eval.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$PWD/output/final_frozen_v13_evaluation/matplotlib" .conda/bin/python -u -m frozen_v13_evaluation.run --stage all-public
.conda/bin/python -m frozen_v13_evaluation.run --stage preserve
```

`--stage verify-public` runs the existing archive/audio/annotation/source checks
without inference. The 688 sensitivity filters already-completed 692-population
traces, with no new selection. Public failures are retained separately.

The seal covers this package's Python code, original policy/scoring dependencies,
models and configuration identities. Preserve it and diagnose any mismatch;
never edit the manifest to hide a changed implementation. Interrupted completed
recordings are resumed; outputs remain separated from every earlier experiment.
