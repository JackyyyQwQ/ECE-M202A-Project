# Experiment settings

- `frozen/` contains policy protocols, recording splits, seeds and the final evaluation plan.
- `timing/` records timing calibration used by the desktop replay.
- `artifacts/` lists the hashes of externally distributed files.
- `layout.json` and `relocation.json` let the launcher reproduce the original execution paths and verify file identity.
- `environment/` records the tested software environment.

Start with the [reproduction guide](../README.md#2-install-the-frozen-model-and-fixture-assets) to load the frozen configuration.
