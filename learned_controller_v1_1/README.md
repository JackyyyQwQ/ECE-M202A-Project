# Controlled V1 / V1.1 DDQN experiment

Original 61→128→128→3 network and all V1 optimizer/masking/replay settings. Only the optimizer seed (2026/2027/2028) and delay coefficient (0.02/0.005) differ. The communication coefficient remains 0.05.

Artifacts live in `output/controller_v1_1`; the report is `../Controller_V1_1_Results.md`. Existing implementations and checkpoints are imported or read, never modified. Runtime enforces the exact training/validation record allowlist and uses copy-on-write inference caches. No internal-test or public replay is supported.

```bash
export MPLCONFIGDIR="$PWD/cache/matplotlib"
export OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
./.conda/bin/python -u -m learned_controller_v1_1.run --stage prepare
./.conda/bin/python -u -m learned_controller_v1_1.audit --smoke
./.conda/bin/python -u -m learned_controller_v1_1.run --stage pilot
./.conda/bin/python -u -m learned_controller_v1_1.run --stage train
./.conda/bin/python -u -m learned_controller_v1_1.evaluate
./.conda/bin/python -u -m learned_controller_v1_1.analyze
./.conda/bin/python -u -m learned_controller_v1_1.audit
./.conda/bin/python -u -m learned_controller_v1_1.report
```

`run --stage all` performs preparation, pilot and all six training runs. Individual full training runs accept `--coefficient` and `--seed`. `evaluate --partition train|validation|both` selects only the development populations. Completed stages reuse artifacts. Interrupted training is rejected to avoid silently combining histories; archive the partial run before a fresh restart. Archive the complete output directory before a fresh whole-experiment reproduction.

The preparation audit reconstructs every reward from integer boundary-count changes, saved incremental delay and exact wire charge. Actual behavior-chain indices and sidecar returns establish telescoping; counterfactual rows are not concatenated into fictitious episodes. The original float32 rewards are reused byte-for-byte; reduced targets are independently calculated in float64 and rounded once. The data-generation seed and 13 original behaviors remain unchanged for all optimizer seeds.

The trainer imports the original network, DDQN target and policy functions and preserves initialization, update and permutation order. Added diagnostics do not consume training RNG or modify gradients. Every epoch is saved. The primary selector and primary-F1 early stopping exactly match V1. A secondary selector imposes mean/p95 ≤850/1400 ms over the same epochs; no feasible checkpoint means no constrained controller, without a new fallback or extended search.

Evaluation imports the unchanged final-evaluation metric adapters. Training and validation selected controllers are replayed with REFINE on and off. All nine frozen comparator configurations are replayed on validation; original V1, immediate REPORT and guarded no-PCM also run on training. Ordinary/timely boundary, supplementary coverage-restricted event scores, pooled reporting delays, actions, deadline misses and compact-plus-PCM communication are retained per recording. Paired validation intervals use source-video groups and all seeds.
