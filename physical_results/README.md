# Physical evidence review

This package audits saved finite prerecorded Nano sessions and prepares one
development-only adaptive-action demonstration. It does not change any model,
controller, DSP, firmware source or receiver behavior.

From the repository root, using the existing `.conda` environment:

```bash
OMP_NUM_THREADS=1 .conda/bin/python -m physical_results.audit --output output/physical_test_review/audit_new
MPLCONFIGDIR="$PWD/output/physical_test_review/matplotlib" .conda/bin/python -m physical_results.summarize --output output/physical_test_review/figures_new
```

Both commands refuse existing output directories. `audit` checks the currently
saved short/long/adaptive physical sessions against their fixture headers and
the frozen real host models. `summarize` deliberately renders the fixed
`output/physical_test_review/audit/summary.json` snapshot, preserving the original
fourteen-attempt report when later demonstrations are added. Partial-data failures
raise an explicit audit mismatch requiring separate diagnosis; they are not
silently counted as successful or discarded.

`prepare_demo.py` generated the existing adaptive fixture from a validation
recording selected by saved request position and filename only. It checks frozen
model identities and frontend constants and rehearses the actual inference
policy with simulated packet schedules. It refuses to overwrite the existing
fixture or output. Its exact generation command and candidate list are preserved
in `output/physical_test_review/adaptive_demo/manifest.json`. It does not read
accuracy labels or access protected evaluation recordings.

Read the parent `PHYSICAL_TEST_RESULTS.md` for results, evidence limitations,
build/flash/receiver commands and the software-versus-hardware distinction.
Read `FINAL_EVALUATION_PLAN.md` for the remaining frozen quantitative evaluation.
The existing `streaming_integration` build/recovery helpers accept `adaptive` in
addition to `short` and `long`, retaining all firmware flags and safety checks.

No newly generated fixture has been executed on hardware by this review. The
adaptive image build was blocked by sandbox access to the OrbStack Docker socket;
reuse the installed image from normal Mac Terminal. Live microphone and
indefinite operation are explicitly future work.
