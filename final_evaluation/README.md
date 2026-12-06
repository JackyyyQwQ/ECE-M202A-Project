# Frozen final controller evaluation

V6-3 at its original 25% validation retrieval operating point is the primary
learned refinement candidate. All three seeds are retained. V5 uses its original
accuracy-only constrained checkpoints and thresholds, also for all three seeds.
Other policies are immediate REPORT, fixed one-batch WAIT, guarded no-PCM,
uncertainty acquisition at margin 0.15 on the frozen V1 REPORT/WAIT backbone,
and the original V1 2,000 ms checkpoint.

This package contains no training, threshold calibration, or model selection.
It imports prior implementations without changing them. The final protocol,
checkpoint/scaler/source hashes and validation-calibrated overhead costs are
saved before any new internal-test replay. The 138-recording split is unchanged.

All outputs, copy-on-write inference caches, complete traces and logs are under
`output/final_evaluation`. Previous caches and experiments remain untouched.
The public corpus receives a metadata/readiness audit only.

```bash
cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project
export MPLCONFIGDIR="$PWD/cache/matplotlib"
export OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
./.conda/bin/python -u -m final_evaluation.run --stage freeze
./.conda/bin/python -u -m final_evaluation.run --stage test
./.conda/bin/python -u -m final_evaluation.analyze
./.conda/bin/python -u -m final_evaluation.audit
./.conda/bin/python -u -m final_evaluation.report
```

Finished recording traces are reused. Do not delete/reselect checkpoints or
recalibrate thresholds after reading the test results. Reproduction with fresh
timing measurements requires a new preserved output destination; overwriting the
frozen protocol is not supported.

Boundary metrics use the unchanged scorer. Supplementary event F1 clips reference
intervals to replay coverage and closes active predicted intervals at coverage
end offline; those synthetic closures never enter online boundary metrics.
Compact payload and PCM wire bytes are exact under the simulator. FEAT ASCII
header lengths are modeled because actual Nano header timestamps are absent.
Report total communication as a modeled application/protocol total, excluding
USB link-layer and initialization/debug text.

Confidence intervals use 2,000 paired source-video-group resamples. Three-seed
headline results average each seed's metric within every resample; they are not
an ensemble and do not count the same recording three times as independent data.
