# Supported entrypoints

Run from the repository root in the compatible Python environment:

```bash
python scripts/setup_assets.py --bundle /absolute/path/p13-deployment-2026-12-05.tar.gz
python scripts/project.py verify
python scripts/project.py test
python scripts/project.py smoke
python scripts/project.py receive --help
```

`project.py` is a packaging/launch adapter. It verifies `configs/layout.json`, copies
exact frozen inputs into ignored `results/runtime/`, then runs original modules at
their original paths. It does not rewrite imports, select models, change controller
settings or reseal protocols. Do not directly run relocated frozen modules.

- `deployment/`: original fixture smoke, wire verification and trace inspection.
- `firmware/`: original build/recovery/provenance tools; `project.py build` creates a
  fresh workspace and preserves all supplied binaries.
- `evaluation/final/`: sealed three-seed V1.3/internal/public evaluation and scoring.
- `evaluation/shared/`, `public/`, `physical/`: required historical shared scorers,
  public-data adapter and physical audit tools.
- `training/`: original deadline experiment runner, retained to document the exact
  2,000 ms V1 training procedure. Training functions live with the original
  controller modules under `receiver/controllers/`.

`training-help` only inspects original function signatures. No training command is
run during setup or verification. Evaluation/download commands only run when
explicitly invoked. See [README workflows](../README.md#run-and-reproduce) for the exact supported workflows,
external resources and finite prerecorded Nano operation.

## Checkpoint experiments and batch replay

The historical experiment scripts are available at their original paths. See the
[encoder study](../docs/distillation_refine.md) for distillation and export,
the [lookahead sweep](../docs/lookahead_sweep.md) for the detector baseline, and
the [batch replay guide](../firmware/batch/README.md) for paired Nano runs.
