# Frozen-controller streaming integration

See [physical integration status](../../PHYSICAL_INTEGRATION_STATUS.md) for verification, build blockers and the hardware operation guide. Controller research is closed.

The existing transport/scheduler now supports `V1.3` (Round 1/full/epoch 1; default seed 2026, retained 2027/2028), `V1-2000`, `V6-3`, `REPORT`, `Fixed-WAIT`, `Guarded-no-PCM`, `Uncertainty-REFINE`, and the separate `forced-REFINE` diagnostic. `--disable-refine` masks retrieval without changing the model. Frozen model hashes are checked against the original parent manifest. No learned weights or detector logic are changed.

```bash
.conda/bin/python -m streaming_integration.run --help
.conda/bin/python -m unittest streaming_integration.tests streaming_integration.test_frozen -v
.conda/bin/python -m streaming_integration.fixture_smoke --output output/physical_integration/recheck-new
.conda/bin/python -m streaming_integration.audit_integration --verify output/physical_integration/integration_manifest.json
```

`fixture_smoke` refuses existing output and reads only existing development fixture headers. It executes real int8/CNN/BiGRU/controller models but simulates packet delivery. It is not a physical or accuracy benchmark. Use a fresh trace and session for each run.

Physical execution requires an explicitly identified application USB port, after verified firmware build/flash. `run --port` timestamps actual received packets; it never substitutes replay arrival times. `run --wav` remains available for prerecorded software checks.

`terminal_build.sh` reuses the existing OrbStack base image, checks the pinned host course revision, builds only the project image extension and records both fixtures. It does not install Docker, run course image setup, reset an existing checkout or flash hardware. `build_fixture.sh` keeps its original firmware flags and adds provenance exports.

Traces retain controller inputs, raw V1/V1.3 scores, selection/execution masks, actual action, fallback reasons, packet/queue timestamps, immutable reports, compute duration and application-protocol byte counts. Failed or partial requests are charged and never retried. Numeric MCU missed-tick and queue-depth telemetry is not available in the frozen stream; PASS implies no missed ticks only for verified firmware. Full-prefix BiGRU cost, indefinite session boundaries, budget resets and counter rollover remain unresolved.
