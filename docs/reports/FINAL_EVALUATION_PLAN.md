# Frozen final evaluation plan — prerecorded physical system

December 5, 2026. This plan preserves the final V1.3 design decision and all historical conclusions. No controller development, fitting, threshold calibration or protected-population evaluation was performed during this preparation.

**Primary proposed controller: V1.3 Round 1, seed 2026, selected full-training epoch 1.** Retain all three Round-1 seeds. The final implementation is finite prerecorded replay on the physical Nano with a Mac controller. Live microphone acquisition and indefinite continuous operation are future work. The hardware evidence and separate action-coverage demonstration are documented in [PHYSICAL_TEST_RESULTS.md](PHYSICAL_TEST_RESULTS.md).

## What is complete and what is missing

| Requirement | Current evidence / remaining work |
|---|---|
| Physical REPORT, Fixed-WAIT, V1, V1.3, V1.3 off, forced REFINE | Thirteen successful saved short/long sessions and one preserved no-data failure; independent recount and model parity passed. Only one source recording and seed 2026 were physically tested. |
| Autonomous V1.3 retrieval on Nano | Not yet demonstrated. New validation fixture produces legal REFINE using frozen seed 2026 in software; compile, flash and capture it using the commands in the physical report. |
| Historical internal quantitative evaluation | Complete for the original eleven policies, including V1, V5 and V6-3. Preserve `Controller_Final_Evaluation.md` and its sealed results. That study designated V6-3 as primary at the time and did not establish a significant accuracy gain. |
| Selected V1.3 internal quantitative evaluation | The existing final evaluation predates V1.3. Evaluate all three frozen Round-1 seeds once, enabled/disabled and with declared overhead sensitivity, under the same scoring and simulator mechanics. Do not treat the already-used internal partition as a fresh confirmatory benchmark. |
| Reserved public corpus | `data/raw/dcase2019_public_eval/{DESED_public_eval.tar.gz,manifest.json,public.tsv}` are absent at this review. Only filesystem existence/size was checked; no public waveform or annotation contents were opened. Prior fetch failed on DNS. |
| Public evaluation adapter | Existing archive/coverage/provenance and scoring adapter is prepared for the historical eleven-policy protocol. It does **not** automatically include V1.3. A separate sealed protocol/dispatch extension and development-only parity preflight are needed before public inference. |
| Public primary/sensitivity results | Outstanding: all 692 official clips and the fixed 688-clip overlap-exclusion view, paired intervals, full on/off comparisons and plots. |

The machine-readable [plan](ECE-M202A-Project/output/physical_test_review/final_evaluation_plan.json) and [checksum](ECE-M202A-Project/output/physical_test_review/final_evaluation_plan.sha256) record the exact legacy protocol, added checkpoint identities, validation-derived overhead charges and readiness status. This is a **plan**, not a claim that the existing runner already implements the extension or that any final evaluation has run. Preserve the original manifest/protocol files; write the executable extension and new results separately, for example under `output/final_frozen_v13_evaluation/`.

## Models and policy identities fixed before evaluation

| Policy | Frozen configuration |
|---|---|
| V1.3 primary | Round 1, seed 2026, `output/controller_v1_3/round1/full/2026/best_constrained.pt`, full-training epoch 1 |
| V1.3 variability | Same selection for seeds 2027 and 2028; report every seed, equal-weight metric mean and sample SD |
| Original V1 comparator | `output/controller_deadline_sweep/2000/training/best.pt`, original seed 2026 epoch 2; use explicit REFINE-disabled V1 as the learned no-retrieval comparison; retain original enabled V1 for historical continuity |
| Immediate REPORT | Existing immediate legal reporting behavior |
| Fixed WAIT | Existing one-next-batch WAIT per finalized frame when legal; no new fixed wait length |
| Guarded no-PCM | Existing frozen guarded baseline and 200 ms guard |
| Uncertainty REFINE | Existing threshold 0.15 and V1 REPORT/WAIT backbone; no traffic recalibration |
| V5 accuracy-only | All three existing constrained validation-selected epoch-25 checkpoints, threshold 0.001 for every seed |
| V6-3 refinement comparator | All three existing checkpoints and 25%-validation-traffic operating points; thresholds 0.1746368706226349, 0.388067826628685 and 0.3849465101957321 for seeds 2026/2027/2028 |

V1.3 checkpoint SHA-256 values:

```text
2026 d8f0624ae62f6079e4a318aae37bbf342844a6dd59ba6d015f18ee4e67c4929f
2027 17eb90716e513d6fb75ce2bb308e5aa73ccb4a296c24d7b1ad254d5db7d3993e
2028 7176474b986c398bc5ecba006eb07630c6764f7dd78d3dd2afeb87ae6e539b31
```

All are fine-tuning seeds initialized from the same original V1 checkpoint, not independent DDQN training replications. No ensemble or favorable-seed selection is permitted. Every comparator checkpoint/scaler hash and threshold is copied exactly from the old protocol, SHA-256 `ace44bdd57b3f90ee59c0ed20cd48ad80eb68c7de6d694fe04d20a638f19ff41`. The old protocol's historical V6-primary designation remains intact; the separate extension records the subsequent user-approved V1.3 designation before V1.3 evaluation.

V1.3 retains the 61→128→128→3 ReLU MLP, frozen `online` weights, original observation scaling, original legality masks and REPORT/WAIT/REFINE masked-argmax tie order. No additional gate, threshold or action margin is introduced. Frozen DSP, normalization, compact INT8 CNN, large CNN, BiGRU, hysteresis and alpha=1 replacement are unchanged.

## Evaluation mechanics and REFINE-disabled comparisons

Preserve the **2,000 ms deadline, 9,000-byte additional PCM cap, 4,096-sample crop, source-group partitions and hardware-calibrated desktop replay**. Use the same complete chronological causal simulator mechanics as the final evaluation, including post-computation legality checks, one-request restrictions, no retroactive report changes and EOF/coverage conventions. Do not substitute the older controller simulator or the simulated-packet receiver smoke test.

The replay timing identity remains first arrival 1,146 ms, batch interval 320 ms, next-batch contention 61.704 ms, refinement 105.421 ms, first-head compute 14 ms and later-head compute 2 ms. The new physical measurements are reported separately; they do not retune the frozen simulator to produce more favorable results.

Primary execution uses the historical nominal compute-accounting convention. Also report its existing controller-overhead sensitivity: preserve all eleven legacy validation-p95 charges. For the added V1.3 configurations, the saved epoch-1 validation decision-time arrays give **0.024625, 0.024625 and 0.024750 ms** for seeds 2026/2027/2028. These were extracted and recorded before evaluation, without new timing trials or performance-based selection. Retain the underlying array-file hashes in the plan. Physical controller timings are a different measurement, with actual scheduling and instrumentation; do not mix them into these charges retrospectively.

Run each V1.3 seed with REFINE enabled and disabled, holding checkpoint, observation construction, REPORT/WAIT logic and timing definition fixed. Disable only the REFINE action. The resulting complete trajectories may differ beyond the request point; the comparison estimates the effect of enabling retrieval for the full policy, not a locally isolated feature-substitution effect. Retain the analogous old V1, uncertainty, V5 and V6 disabled comparisons. Do not assume disabled traces coincide until equivalence is verified. Existing exact-equivalent baseline trajectories may be reused with recorded evidence; no need to regenerate expensive inference caches unnecessarily.

For each protected population, the full comparison includes fourteen enabled configurations: the historical eleven plus three V1.3 seeds. Eleven applicable REFINE-disabled variants comprise the historical eight plus three V1.3 seeds. Include enabled-policy overhead sensitivities as in the original protocol. Preserve complete per-recording actions, legal masks, finalization times, event reports, request positions and bytes, rather than storing only aggregates.

## Populations, provenance and access order

1. **Before any protected-data inference**, seal the separate extended executable protocol and output root. Verify all frozen checkpoint/scaler/model/split and implementation identities. Preflight only on existing training/validation recordings: exact observation/mask/action parity, complete report/request equivalence, scoring/event-matching checks, deterministic repeatability and REFINE-on/off handling. Use development examples for code correctness only; no policy or threshold selection remains open. If a correctness bug changes the declared evaluation mechanics, document it and resolve it before population access.
2. **Internal 138-recording partition:** preserve the existing 639/137/138 source-group split. Reuse the historical comparator evaluation when equivalent; add the frozen V1.3 results once. Report historical test exposure explicitly. Do not tune after observing the result or select a seed/checkpoint based on it. The action-selected adaptive demo belongs to validation and is not part of this quantitative population.
3. **Public resources:** use the existing `scripts/fetch_public_eval.py` when external evaluation is authorized. Verify the official archive before decoding/scoring. No fetching or public inference was done in this review.
4. **Public primary:** evaluate every one of the **692** official recordings with the same frozen configurations, including shorter clips with their actual usable coverage. Do not drop a clip because of its label, duration or result. Integrity or annotation inconsistencies must be diagnosed explicitly, not handled by favorable exclusions.
5. **Public sensitivity:** filter the same completed frozen traces to **688** using only the predeclared four exclusions below. Recompute metrics and intervals; do not reselect thresholds or rerun a different policy.

The official archive identity from the existing fetch script is `DESED_public_eval.tar.gz`, **889,698,336 bytes**, MD5 **`c1bf328257523f7e93244f3c1b160eb4`**, from Zenodo record 4560759. The historical readiness audit pins metadata commit `90d35b6191a5d8de05bca816ebc1a836e4a83a00`, annotation SHA-256 `da3f978674311b6a7a86224a58ebab9e45d66c1d0b32ad3bd6c126cb4af76f5d`, 692 unique filenames, 2,765 annotation rows and 677 source-video groups. These counts are from the previous report, not new public-data inspection here.

Before public scoring, require archive size/checksum; exact file membership; each WAV's size/SHA-256 and finite decoding; sample rate, channels, duration and feature coverage; valid class/time annotations and equality with pinned official metadata; and source overlap checks against all controller partitions. Preserve the existing channel averaging, 16 kHz resampling/int16 conversion and incomplete-final-batch convention. The adapter's existing annotation-duration checks remain in force. Record archive SHA-256 too. The fixed sensitivity exclusions are:

```text
AaeemnJDijQ_250_260.wav
W7GdMZgJy64_480_490.wav
WP8aI1IXNCQ_0_5.wav
aBA1eEsIktM_19_29.wav
```

These reflect known published 2019 weak/unlabeled source overlaps. The prior audit found no public-source overlap with the frozen controller partitions after excluding source `L3SIlxdLGxI` before splitting. It cannot prove absence from all pretrained 2023 or synthetic-source exposures. The audio reference models were previously evaluated on this public corpus; it is reserved for frozen controller evaluation, not globally untouched project data. The 688 view does not erase that limitation.

## Metrics, confidence intervals and interpretation

Primary accuracy is pooled **timely boundary F1**, with ordinary boundary F1 alongside it. Retain the existing one-to-one, same-class matching and collars: onset 200 ms, offset max(200 ms, 20% of reference event duration). Timely matches additionally satisfy the unchanged reference-boundary reporting deadline. Count boundary matches lost to lateness separately from frames whose own reporting delay exceeds 2,000 ms.

Supplementary event micro F1 and unweighted ten-class macro F1 use the existing complete-event matching: both onset and offset collars must pass. Clip reference intervals to replay coverage and close still-active predictions at coverage end offline, exactly as in the historical final evaluation. Those closures do not generate online reports or alter primary boundary counts. This is not directly comparable with full-duration public-detector event scores, and no timely-event metric is invented.

For every configuration/population report:

- Timely and ordinary boundary TP/FP/FN/F1; supplementary event F1; mean/p95/max frame-report delay; deadline misses and invalid requests.
- Total application-protocol traffic including compact features, separate payload/header components and additional PCM; request count/rate and REPORT/WAIT/REFINE counts/fractions. Feature-header totals in replay remain estimates; captured hardware byte totals are separate exact application-log counts and include startup only when explicitly stated.
- Useful-request precision using the existing definition: a strictly positive change in pooled population timely F1 when that recording's request is retained rather than replaced by its same-controller REFINE-disabled outcome, keeping all other recordings fixed. Also retain the existing frozen training-reference usefulness label as a separate diagnostic. Preserve individual count deltas and zero-request denominators as undefined, not zero precision. Report overall on/off F1 and latency/traffic differences as the main refinement-effect evidence.
- Controller CPU mean/p95 and the frozen overhead sensitivity; every seed and family mean±sample SD. A family mean is an equal-weight mean of separate policies' metrics, not an ensemble.

Predeclare the primary seed-2026 contrasts as V1.3 versus **V1 with REFINE disabled**, and V1.3 **REFINE enabled versus disabled**. Family-average and other baseline comparisons are secondary. Use 2,000 paired source-video-group bootstrap draws, seed 2026, shared across policies. Pool boundary/event counts within each resample before computing F1; recompute latency quantiles from the weighted frame population. Recompute family metrics within each resample. Use 677 public source groups, rather than treating 692 clips as independent; group counts for the sensitivity subset follow its retained source identities. Keep source-group uncertainty separate from three-seed fine-tuning variability.

Report 95% percentile paired intervals and absolute metrics. The historical internal study and development selection limit confirmatory claims. Multiple secondary contrasts are not independent significance tests; retain intervals without claiming statistically significant superiority unsupported by a predeclared analysis. No result will trigger retraining, threshold changes, a seed switch or a new controller.

Display accuracy–mean-delay, accuracy–p95-delay and accuracy–PCM/total-traffic plots with the proposed **850/1,400 ms** reference lines, all seeds and on/off pairs. Report unconstrained results as well as which frozen points meet those limits. Do not perform post-test traffic matching, threshold sweeps or select a favorable point from the plots. The 25% V6 label refers to its validation operating point; test/public request rates may change.

## Completion sequence and commands

The immediate physical task is to build and capture the already prepared adaptive fixture. Exact build, checksum, board/port identification, flashing and receiver commands are in `PHYSICAL_TEST_RESULTS.md`. Preserve the failed startup attempt. For the finite-system handoff, take fresh runs with explicit binary/config hashes, flash transcript, port/board identity and wire/trace logs. If additional repeatability trials are desired, predeclare three fresh sessions each for REPORT, V1.3 enabled and V1.3 disabled on the original long fixture, retaining every outcome; do not alter the policy to obtain a desired action. This is hardware reliability/timing evidence, not an accuracy dataset.

When proceeding with the separately authorized public evaluation, the existing resource-fetch command is:

```bash
cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project
.conda/bin/python -u scripts/fetch_public_eval.py
```

Do **not** interpret the old `public_controller_evaluation.run --stage all` as a V1.3 evaluation: it seals and dispatches the historical eleven-policy protocol. The remaining software work is the separate frozen V1.3 dispatch/protocol extension, development-only parity checks, and a new output namespace for subsequent internal/public execution. Publish exact executable commands after that adapter exists; this document does not present an unimplemented command as runnable. Reuse existing inference caches and the verified public resource adapter where identities match, preserving old outputs and seals.

Archive the new protocol/checksums, environment identities, dataset integrity/access records, all recording-level traces, on/off counterfactuals, bootstrap draws, aggregate CSV/JSON tables, plots and an independent result-recount report. Report public resource/coverage failures explicitly if they remain blockers. A completed hardware demo must remain distinct from a completed public accuracy evaluation.

The agreed project scope can conclude with the finite prerecorded Nano–Mac system. The unresolved engineering work for live capture and indefinite operation—PDM input, full-prefix BiGRU growth, session/event-state boundaries, PCM budget reset policy, counter rollover and clock resynchronization—remains future work, with no silent changes to frozen models or semantics.
