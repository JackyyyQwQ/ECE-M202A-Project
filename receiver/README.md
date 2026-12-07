# Mac receiver and frozen controllers

- `streaming/`: actual-arrival packet scheduler, model/policy adapters and CLI.
- `controllers/v1/`: original 61D DDQN network, inference, environment, experiences,
  training and evaluation functions.
- `controllers/v1_3/`: selected unified controller and original conservative
  complete-rollout fine-tuning implementation; all three Round-1 seeds are retained.
- `controllers/_compat/`: only the V2–V6 files required by transitive imports or the
  original immutable evaluation source seal. No intermediate experiment outputs,
  sweeps or additional model training are included here.
- Original USB parser, detector, PCM probe and calibrated replay modules remain in
  this directory for exact shared mechanics.

Run `python scripts/project.py receive ...`, not a relocated module directly.
The launcher materializes byte-identical source files at their historical paths
under ignored `results/runtime/`, preserving imports, `__file__` roots and frozen
hash checks. The receiver still uses real elapsed time/arrivals and immutable reports.
The launcher materializes frozen paths under ignored `results/runtime/`. See the [reproduction guide](../README.md#run-and-reproduce).
