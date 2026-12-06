# V1.3: two rounds of conservative rollout policy iteration

One deployed original 61→128→128→3 MLP. Every seed starts from the frozen original
2,000 ms V1 seed-2026 epoch-2 weights. Complete-return advantage regression and a
fixed KL anchor regularizer replace DDQN bootstrapping. Round 2 refreshes visited
histories and all retained-history targets under each updated frozen policy.

The immutable `output/controller_v1_3/protocol.json` specifies sampling, loss,
optimizer, 96-recording pilots, safety screens and validation-only selection.
No third policy update, reward sweep, architecture sweep or score margins.
Only the existing training/validation populations are accepted.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/cache/matplotlib"
.conda/bin/python -u -m learned_controller_v1_3.run
.conda/bin/python -u -m learned_controller_v1_3.check_refresh
.conda/bin/python -u -m learned_controller_v1_3.evaluate
.conda/bin/python -u -m learned_controller_v1_3.analyze
.conda/bin/python -u -m learned_controller_v1_3.audit
.conda/bin/python -u -m learned_controller_v1_3.plots
.conda/bin/python -u -m learned_controller_v1_3.report
```

Prior artifacts and source remain unchanged. New cache entries are copy-on-write
under this experiment's output directory. Checkpoints retain the original
`online` state-dict format; `Policy(model_at(checkpoint))` uses the unchanged legal
masked argmax. The separate training anchor is not needed at deployment.

The parent `Controller_V1_3_Results.md` documents outcomes, interpretation and
limits. All intermediate and unsuccessful checkpoints are kept.
