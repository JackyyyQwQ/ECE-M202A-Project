# Experiment settings

- `frozen/` contains policy protocols, recording splits, seeds and the final evaluation plan.
- `timing/` records timing calibration used by the desktop replay.
- `artifacts/` lists the filenames, sizes and SHA-256 hashes of the three team-held archives and their members. See [access to original experiment files](../data/README.md#which-original-files-does-a-grader-need).
- `layout.json` and `relocation.json` let the launcher reproduce the original execution paths and verify file identity.
- `environment/` records the tested software environment.

Start with the [reproduction guide](../README.md#2-install-the-frozen-model-and-fixture-assets) to load the frozen configuration.
