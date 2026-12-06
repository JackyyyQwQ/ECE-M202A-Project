# Post-retrieval refinement verification

Separate diagnostic and supervised accept/reject experiment. The original V1 REPORT/WAIT backbone, uncertainty trigger and all three V6-3 triggers remain frozen. The decision is whether to retain the compact feature or accept the existing large-CNN replacement **after paying for retrieval**.

Implementation delegates action constraints, reporting, timing, inference and scoring to the unchanged project environment. `VerificationClip` intercepts the first replacement prediction before the current frame is committed. It compares original/replaced predictions at the same already-computed received prefix. The compact prediction is retained from before retrieval; comparing it adds no BiGRU call. Subsequently arrived packets are drained through the original environment after verification.

The 347 inputs are compact128, large128, compact probabilities10, replacement probabilities10, probability difference10, and the original 61D post-retrieval state. A single training-normalized L2 logistic model (C=1, threshold=0.5) is compared with two fixed entropy/margin rules. Binary targets use full matched accept/reject count differences against the frozen training-only pooled-F1 reference; neutral outcomes do not contribute to fitting. No architecture, reward, class-weight or threshold sweep is used.

From the repository root:

```bash
export MPLCONFIGDIR="$PWD/cache/matplotlib"
export OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
./.conda/bin/python -u -m refinement_verification.diagnostic
# Continue only if stage2_decision.json says proceed=true.
./.conda/bin/python -u -m refinement_verification.generate --pilot
./.conda/bin/python -u -m refinement_verification.tests
./.conda/bin/python -u -m refinement_verification.generate --partition train
./.conda/bin/python -u -m refinement_verification.calibrate
./.conda/bin/python -u -m refinement_verification.retime --partition train
./.conda/bin/python -u -m refinement_verification.fit
./.conda/bin/python -u -m refinement_verification.generate --partition validation
./.conda/bin/python -u -m refinement_verification.retime --partition validation
./.conda/bin/python -u -m refinement_verification.evaluate --partition train
./.conda/bin/python -u -m refinement_verification.evaluate --partition validation
./.conda/bin/python -u -m refinement_verification.analyze
./.conda/bin/python -u -m refinement_verification.sensitivity
./.conda/bin/python -u -m refinement_verification.audit
./.conda/bin/python -u -m refinement_verification.report
```

Per-recording shards are resumable. Timing calibration, model fitting and analysis are reproducible generation stages; archive the output directory before a fresh complete reproduction so old results remain available. Training and validation are allowlisted; internal-test and public populations are unsupported. All prior caches are read-only, with new inference cached only under this experiment.

Artifacts: `output/refinement_verification/{protocol.json,stage1_summary.json,stage2_decision.json,zero_cost_pairs,charged_pairs,training_targets.npz,training_examples.json,training_scaler.npz,verifier.npz,fit.json,timing.json,replays,comparison.csv,comparison.json,timing_sensitivity,acceptance_audit.json}`. Full result bundles include complete events, reporting times, action sequences, request positions/charges and per-recording metrics. The report is `../Controller_Refinement_Verification.md`.
