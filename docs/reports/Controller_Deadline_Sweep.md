# Controller deadline sensitivity sweep

December 4, 2026 · `feasibility-checkpoint` · deadlines 1,000, 1,200, 1,500 and 2,000 ms

**Completed:** baseline evaluation, an expanded training-only headroom diagnostic, deadline-specific reward calibration, gated separate controller training, validation checkpoint selection, and a single final internal-test evaluation for each new deadline. Prior V1 results/checkpoints remain intact.

**What the experiment shows**

Extending the deadline substantially reduces the penalty for waiting, but that is distinct from learning a better policy. On validation, fixed one-batch WAIT rises from 11.01% at 1,000 ms and 28.61% at 1,200 ms to 36.51% at 1,500 ms, with 36.51% at 2,000 ms. REPORT changes much less.

- **1500 ms learned controller:** test timely F1 38.76% versus REPORT 38.40%; difference +0.36 [-1.10, +1.78] percentage points, an interval spanning zero. Mean/p95 delay is 847.5/1084.0 ms; PCM traffic is 0 bytes across 138 clips.
- **2000 ms learned controller:** test timely F1 39.84% versus REPORT 38.40%; difference +1.44 [+0.11, +2.70] percentage points, a positive paired interval. Mean/p95 delay is 790.4/1020.0 ms; PCM traffic is 0 bytes across 138 clips.

The highest validation timely F1 among the frozen learned configurations was at **2000 ms**. This ranking was fixed before the new test runs. Comparing native-deadline F1 changes the latency requirement as well as the policy; higher F1 at a longer deadline is not automatically a better accuracy/latency trade-off.

**Answer to the deadline question:** the original deadlines constrain useful waiting, and the 2,000 ms experiment produces a promising learned-policy improvement over immediate REPORT on this internal split. The 1,500 ms difference remains inconclusive. This does not establish that 2,000 ms is an optimal deadline or that deadline restriction explains all V1 limitations.

The 2,000 ms controller reports sooner than the 1,500 ms controller on average (790.4 versus 847.5 ms), despite having a looser limit. It waits on 10.48% rather than 15.68% of frames. Both use zero REFINE actions and zero PCM bytes on internal test, so the observed improvement comes from selective waiting, not audio retrieval. Relative to immediate REPORT, the 2,000 ms controller adds about 90.0 ms to mean delay and 192.0 ms to p95 delay. Its ordinary F1 also improves from 38.40% to 39.84%; this gain is not merely the removal of deadline penalties from identical predictions.

**Controlled protocol**

- Unchanged: 61-dimensional observation/scaling, three actions/masks, 61→128→128→3 DDQN network, optimizer/LR/batch/loss/gamma/tau/early stopping, reward formulation/weights, hardware timing, PCM rules, and 9,000-byte per-recording budget. The exact existing V1 code was imported; no V1 source files were edited.
- Reused the frozen audio models, DSP and caches, plus the exact 639/137/138 train/validation/internal-test split. No new split, synthetic training, public evaluation download or audio-model retraining occurred.
- Only the evaluated deadline and its derived observations/action eligibility, training rho, generated trajectories and learned weights changed. The same thirteen behavior policies and original seed scheme were retained; its exploration seed includes the deadline, so individual stochastic trajectories are not identical across settings.
- Baselines at the new deadlines were evaluated on all 137 validation recordings before new training. Checkpoints were selected by full-validation timely F1, with lower delay/bytes as tie-breakers. Both new experiments were frozen together before opening their test evaluations. Old test results were reused, not rerun for tuning.
- The training gate was specified before looking at headroom outcomes: pooled oracle gain >=1 percentage point over REPORT and a paired source-group 95% lower bound >0. No test outcome controlled training, early stopping or settings.
- New deadline checks covered finite 61-vectors, action legality, deeper queues, branch restoration, budget validity and reward telescoping. The prior baseline-equivalence and DDQN correctness checks were retained.

Reward remains the change in U = 2TP − rho(2TP+FP+FN), minus 0.02 × additional frame delay/320 ms and 0.05 × newly charged PCM bytes/9,000. Latency statistics throughout this report are pooled **frame reporting delays**, consistent with V1; they are not mean event-onset detection delays.

Protocol: [frozen sweep configuration](ECE-M202A-Project/output/controller_deadline_sweep/protocol.json); [joint pre-test freeze](ECE-M202A-Project/output/controller_deadline_sweep/pre_test_freeze.json); [previous-result preservation audit](ECE-M202A-Project/output/controller_deadline_sweep/preservation_audit.json); [serialized-transition and partition audit](ECE-M202A-Project/output/controller_deadline_sweep/final_artifact_audit.json).

**Expanded headroom diagnostic: 96 training source groups**

The subset is twelve times the original eight-clip diagnostic. It was sampled with seed 2026 using proportional event-count strata (0–1, 2–3, 4–6, 7+ annotated events), before evaluating model outcomes. The same records were used at all four deadlines. It contains all ten classes and 363 events; mean duration is 9.905 s versus 9.905 s in the full training set. Class frequencies still have sampling variation; this is not an exactly class-balanced sample.

| Event-count stratum | Full training groups | Sample groups |
|---|---:|---:|
| 0–1 | 165 | 25 |
| 2–3 | 183 | 27 |
| 4–6 | 211 | 32 |
| 7+ | 80 | 12 |

The search itself is unchanged: one legal WAIT or REFINE at every tenth REPORT-path frame, then REPORT, with the option to skip the action. Modeled retrieval delay, contention, byte cap, buffer availability and deadlines are charged. Labels choose the best candidate per recording. This is privileged, restricted headroom—not a deployable policy, an exhaustive optimum, or proof a learned model can realize the gain. It does not search sequences of multiple optional actions.

| Deadline | Training rho (639 clips) | Subset REPORT timely F1 | Oracle timely F1 | Oracle − REPORT, paired 95% interval (pp) | New training gate |
|---|---:|---:|---:|---:|---|
| 1000 ms | 0.326795 | 28.76% | 30.96% | +2.21 [+1.21, +3.45] | existing V1 |
| 1200 ms | 0.347577 | 31.33% | 34.89% | +3.55 [+2.31, +4.88] | existing V1 |
| 1500 ms | 0.349274 | 31.47% | 35.03% | +3.56 [+2.36, +4.91] | passed |
| 2000 ms | 0.349910 | 31.62% | 35.03% | +3.42 [+2.22, +4.72] | passed |

Rho was recomputed using the original scorer on saved training-only immediate-REPORT trajectories. REPORT decisions are independent of the deadline, so this exactly recalibrates the reward without repeating frozen inference. It is not borrowed from validation or test. The oracle gain is already substantial at 1,200 ms and does not increase materially in this restricted search at 1,500 or 2,000 ms; the old deadline was therefore not the sole obstacle indicated by the training diagnostic.

**Validation: policy and deadline comparisons**

| Policy | 1,000 ms timely F1 | 1,200 ms | 1,500 ms | 2,000 ms |
|---|---:|---:|---:|---:|
| report | 32.87% | 35.57% | 35.78% | 35.78% |
| lookahead-one-batch | 11.01% | 28.61% | 36.51% | 36.51% |
| uncertainty-refine | 29.53% | 35.81% | 36.13% | 36.13% |
| adaptive-no-pcm | 29.83% | 31.43% | 35.79% | 38.11% |
| adaptive | 28.40% | 32.00% | 36.07% | 38.11% |
| guarded-no-pcm | 32.87% | 36.21% | 37.39% | 38.56% |
| learned | 33.00% | 36.82% | 37.32% | 37.85% |

Old learned rows use their saved best-validation rollouts; new learned rows use the separately trained, validation-selected checkpoints. All six baseline policies were evaluated under each native deadline. The complete validation metrics and paired comparisons are saved, including ordinary F1, mean/p95 delay, bytes and action counts.

Guarded no-PCM still has higher validation timely F1 than learned at both new deadlines: 37.39% versus 37.32% at 1,500 ms, and 38.56% versus 37.85% at 2,000 ms. Thus 2,000 ms is the best validation setting among the learned controllers, while guarded no-PCM remains the validation-preferred policy across all policies. The favorable learned internal-test result is not used to override that selection.

**Pure deadline relaxation, holding decisions fixed (validation only)**

| Frozen trajectory | Scored at 1,000 ms | At 1,200 ms | At 1,500 ms | At 2,000 ms | Ordinary F1 |
|---|---:|---:|---:|---:|---:|
| REPORT | 32.87% | 35.57% | 35.78% | 35.78% | 35.78% |
| learned1000 | 33.00% | 35.85% | 36.06% | 36.06% | 36.06% |
| learned1200 | 32.11% | 36.82% | 37.26% | 37.26% | 37.26% |

These are rescored recorded reports, not policies rerun with a different observation/slack. Predictions, actions, report times and traffic stay fixed. The table separates removal of deadline penalties from improvements due to different context/refinement decisions or retraining.

**New training runs**

| Deadline | Transitions | Epochs / selected epoch | Best validation F1 | First → last TD loss | Maximum absolute Q |
|---|---:|---:|---:|---:|---:|
| 1500 ms | 2,867,894 | 10 / 5 | 37.32% | 0.02730 → 0.06215 | 7.054 |
| 2000 ms | 2,934,098 | 7 / 2 | 37.85% | 0.02746 → 0.05247 | 5.330 |

Each new deadline first passed a two-epoch smoke experiment on 12 training/four validation recordings. Full runs then used all 639 training recordings and all 137 validation recordings after each epoch, maximum 30 epochs and five stale primary-metric evaluations. Q-values/losses were checked for finiteness. No architecture, reward-weight, seed or hyperparameter search was performed after test results.

| Deadline | REPORT / WAIT / REFINE transitions | Exact successor support: REPORT / WAIT / REFINE |
|---|---:|---:|
| 1500 ms | 1,192,035 / 1,089,834 / 586,025 | 97.74% / 20.46% / 6.99% |
| 2000 ms | 1,192,035 / 1,094,016 / 648,047 | 97.63% / 20.23% / 6.20% |

**Final internal test: learned-controller trade-off**

| Deadline | Learned timely / ordinary F1 | REPORT timely F1 | Learned − REPORT, 95% interval (pp) | Mean / p95 delay (ms) | Total PCM bytes | REPORT / WAIT / REFINE (%) |
|---|---:|---:|---:|---:|---:|---:|
| 1000 ms | 35.48% / 38.32% | 35.68% | -0.20 [-0.69, +0.20] | 717.5 / 892.0 | 0 | 96.02 / 3.98 / 0.00 |
| 1200 ms | 37.40% / 38.08% | 38.03% | -0.63 [-2.15, +0.69] | 821.5 / 1020.0 | 341,820 | 84.44 / 15.36 / 0.20 |
| 1500 ms | 38.76% / 38.76% | 38.40% | +0.36 [-1.10, +1.78] | 847.5 / 1084.0 | 0 | 84.32 / 15.68 / 0.00 |
| 2000 ms | 39.84% / 39.84% | 38.40% | +1.44 [+0.11, +2.70] | 790.4 / 1020.0 | 0 | 89.52 / 10.48 / 0.00 |

All test rows cover the same 138 recordings and preserve the same scoring coverage. Confidence intervals use 2,000 paired source-group bootstrap resamples, seed 2026. Native-deadline comparisons include both the relaxed criterion and a changed policy; ordinary F1 helps reveal whether the detector decisions themselves improved. This is a previously used internal test partition, not a new external test.

![Deadline F1 comparisons](ECE-M202A-Project/output/controller_deadline_sweep/deadline_f1.png)

![Learned controller latency and communication](ECE-M202A-Project/output/controller_deadline_sweep/deadline_costs.png)

**All policies at 1500 ms, internal test**

| Policy | Timely / ordinary F1 | Mean / p95 delay (ms) | PCM bytes | REPORT / WAIT / REFINE (%) |
|---|---:|---:|---:|---:|
| report | 38.40% / 38.40% | 700.4 / 828.0 | 0 | 100.00 / 0.00 / 0.00 |
| lookahead-one-batch | 37.50% / 37.61% | 1008.9 / 1148.0 | 0 | 80.69 / 19.31 / 0.00 |
| uncertainty-refine | 38.65% / 38.65% | 755.2 / 889.7 | 1,162,268 | 99.32 / 0.00 / 0.68 |
| adaptive-no-pcm | 34.61% / 37.51% | 812.6 / 1276.0 | 0 | 93.46 / 6.54 / 0.00 |
| adaptive | 34.57% / 37.47% | 829.8 / 1276.0 | 735,921 | 93.16 / 6.41 / 0.43 |
| guarded-no-pcm | 37.28% / 37.83% | 782.5 / 1148.0 | 0 | 94.08 / 5.92 / 0.00 |
| learned | 38.76% / 38.76% | 847.5 / 1084.0 | 0 | 84.32 / 15.68 / 0.00 |
| learned-overhead | 38.76% / 38.76% | 847.6 / 1084.0 | 0 | 84.32 / 15.68 / 0.00 |

The baseline selected by validation was `guarded-no-pcm`. On internal test, learned minus this baseline is +1.48 [-0.52, +3.63] percentage points; learned minus guarded no-PCM is +1.48 [-0.52, +3.63] percentage points. These comparisons did not trigger retraining or checkpoint changes.

**All policies at 2000 ms, internal test**

| Policy | Timely / ordinary F1 | Mean / p95 delay (ms) | PCM bytes | REPORT / WAIT / REFINE (%) |
|---|---:|---:|---:|---:|
| report | 38.40% / 38.40% | 700.4 / 828.0 | 0 | 100.00 / 0.00 / 0.00 |
| lookahead-one-batch | 37.61% / 37.61% | 1008.9 / 1148.0 | 0 | 80.69 / 19.31 / 0.00 |
| uncertainty-refine | 38.65% / 38.65% | 755.2 / 889.7 | 1,162,268 | 99.32 / 0.00 / 0.68 |
| adaptive-no-pcm | 37.35% / 37.69% | 854.8 / 1532.0 | 0 | 92.97 / 7.03 / 0.00 |
| adaptive | 37.37% / 37.71% | 855.0 / 1532.0 | 17,148 | 92.96 / 7.03 / 0.01 |
| guarded-no-pcm | 37.63% / 37.74% | 839.6 / 1404.0 | 0 | 93.11 / 6.89 / 0.00 |
| learned | 39.84% / 39.84% | 790.4 / 1020.0 | 0 | 89.52 / 10.48 / 0.00 |
| learned-overhead | 39.84% / 39.84% | 790.5 / 1020.0 | 0 | 89.52 / 10.48 / 0.00 |

The baseline selected by validation was `guarded-no-pcm`. On internal test, learned minus this baseline is +2.21 [-0.05, +4.54] percentage points; learned minus guarded no-PCM is +2.21 [-0.05, +4.54] percentage points. These comparisons did not trigger retraining or checkpoint changes.

Frequencies are mutually exclusive frame-finalizing choices. Legacy counters count WAIT again inside REPORT, so the derived frequencies subtract that overlap; raw counters remain preserved in JSON. REPLACED_FEATURES is not a separate action. Communication is incremental PCM payload plus protocol framing, with identical charged/wire accounting here; the fixed feature stream is excluded.

The ordinary `learned` replay does not charge measured neural selection time, matching V1. Separate `learned-overhead` rows charge the selected checkpoint’s validation p95 selection time per frame, frozen before test; baseline timing is unchanged. Observation assembly and long-run transport variability are not included.

**Interpretation and limits**

- **Deadline restriction is real for waiting:** a longer deadline turns many otherwise correct delayed boundaries into timely matches. The fixed-WAIT trajectory demonstrates this directly. It is not evidence that waiting improves every recording or that its extra latency is worthwhile.
- **The benefit is not unlimited:** the validation fixed-WAIT curve saturates by 1,500 ms in this run, and restricted training oracle headroom does not grow materially beyond 1,200 ms. The 2,000 ms model must justify any extra latency/traffic through measured gains, rather than being preferred merely because its budget is larger.
- **Learning remains a separate issue:** examine the learned-versus-REPORT intervals and ordinary F1 above. Positive oracle headroom does not guarantee a learned gain. Sparse exact successor support, partial observability, the surrogate reward and gamma=1 bootstrapping remain unchanged risks; finite values alone do not prove convergence.
- **Evidence is comparator-specific:** the 2,000 ms learned-versus-REPORT interval excludes zero, but its interval versus the validation-selected guarded baseline includes zero. The numerical lead over every tested baseline is not a demonstrated improvement over every baseline. Neither new checkpoint exercises REFINE on test, so this sweep does not establish learned benefits from collaborative raw-audio retrieval.
- One seed, a restricted one-action oracle, a finite 96-recording diagnostic sample and historically reused real validation data limit generalization. The oracle uses labels to select candidates, so its bootstrap interval describes diagnostic variation—not deployable-policy performance. Comparisons are exploratory and not multiplicity-adjusted.
- V1 drains already-arrived packets at decision boundaries and after optional work; baseline runs retain the original runner’s packet-consumption behavior. This existing reconciliation was preserved at every deadline, rather than changing baseline logic for this sweep.
- Timing remains the short-hardware-test calibration, including persistent contention, per-recording reset, finite coverage and ordered EOF assumptions. No physical Nano was used. The public evaluation corpus remains reserved. Pretrained audio-model exposure is a separate data-provenance caveat.

**Saved artifacts and reproduction**

- [Protocol](ECE-M202A-Project/output/controller_deadline_sweep/protocol.json), [training subset/class distributions](ECE-M202A-Project/output/controller_deadline_sweep/headroom_subset.json), [correctness checks](ECE-M202A-Project/output/controller_deadline_sweep/new_deadline_checks.json), [joint pre-test freeze](ECE-M202A-Project/output/controller_deadline_sweep/pre_test_freeze.json).
- [Validation-only ranking](ECE-M202A-Project/output/controller_deadline_sweep/validation_deadline_ranking.json), [fixed-trajectory rescoring](ECE-M202A-Project/output/controller_deadline_sweep/validation_fixed_trajectory_rescoring.json), [four-deadline test results/intervals](ECE-M202A-Project/output/controller_deadline_sweep/all_deadlines_test_comparison.json), [all validation/test metrics and normalized action frequencies](ECE-M202A-Project/output/controller_deadline_sweep/all_metrics_and_action_frequencies.csv).
- [Assessment log](ECE-M202A-Project/output/controller_deadline_sweep/assessment.log), [training/evaluation log](ECE-M202A-Project/output/controller_deadline_sweep/pipeline.log), [prior-artifact preservation](ECE-M202A-Project/output/controller_deadline_sweep/preservation_audit.json).
- **1500 ms:** [validation comparison](ECE-M202A-Project/output/controller_deadline_sweep/1500/validation_comparison.json), [oracle](ECE-M202A-Project/output/controller_deadline_sweep/1500/headroom_expanded.json), [training-only rho](ECE-M202A-Project/output/controller_deadline_sweep/1500/rho.json), [test comparison](ECE-M202A-Project/output/controller_deadline_sweep/1500/test_comparison.json), [experience metadata](ECE-M202A-Project/output/controller_deadline_sweep/1500/experiences/metadata.json), [epoch log](ECE-M202A-Project/output/controller_deadline_sweep/1500/training/training.jsonl), [selected checkpoint](ECE-M202A-Project/output/controller_deadline_sweep/1500/training/best.pt), [last checkpoint](ECE-M202A-Project/output/controller_deadline_sweep/1500/training/last.pt).
- **2000 ms:** [validation comparison](ECE-M202A-Project/output/controller_deadline_sweep/2000/validation_comparison.json), [oracle](ECE-M202A-Project/output/controller_deadline_sweep/2000/headroom_expanded.json), [training-only rho](ECE-M202A-Project/output/controller_deadline_sweep/2000/rho.json), [test comparison](ECE-M202A-Project/output/controller_deadline_sweep/2000/test_comparison.json), [experience metadata](ECE-M202A-Project/output/controller_deadline_sweep/2000/experiences/metadata.json), [epoch log](ECE-M202A-Project/output/controller_deadline_sweep/2000/training/training.jsonl), [selected checkpoint](ECE-M202A-Project/output/controller_deadline_sweep/2000/training/best.pt), [last checkpoint](ECE-M202A-Project/output/controller_deadline_sweep/2000/training/last.pt).

Experience shards, behavior-return sidecars, training/optimizer configurations, complete validation/test rollouts and overhead results are stored under `output/controller_deadline_sweep/{1500,2000}/`. The original V1 directories, report and checkpoints were not overwritten. Frozen inference caches were extended for reuse.

```bash
cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project
export MPLCONFIGDIR="$PWD/cache/matplotlib"
./.conda/bin/python -u scripts/controller_deadline_sweep.py --stage assess
./.conda/bin/python -u scripts/controller_deadline_sweep.py --stage all
./.conda/bin/python scripts/audit_controller_deadline_sweep.py
./.conda/bin/python scripts/report_controller_deadline_sweep.py
```

Completed stages are reused and the frozen protocol is checked before reuse. No existing models, DSP, firmware, V1 controller code or original baseline logic was changed. No commit or push was performed.
