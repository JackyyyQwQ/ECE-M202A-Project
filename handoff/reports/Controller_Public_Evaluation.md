# Controller public evaluation

**Status: blocked by the dataset download; no public controller scores have been produced.**

This experiment preserves the final evaluation freeze. V6-3 at its existing 25% validation-traffic operating point is the primary learned refinement candidate. There is no retraining, threshold calibration, seed selection, reward change or controller development.

Internal protocol SHA-256: `ace44bdd57b3f90ee59c0ed20cd48ad80eb68c7de6d694fe04d20a638f19ff41`. The nested frozen protocol and all referenced checkpoint/scaler/model hashes are checked before execution. The primary population is all **692** official recordings; the predeclared sensitivity population contains **688**.

## Resource status and provenance

The existing `scripts/fetch_public_eval.py` was executed unchanged. The attempt failed during DNS resolution of `zenodo.org` (`[Errno 8] nodename nor servname provided, or not known`); a separate curl check also failed to resolve the host. The error is retained in `output/public_controller_evaluation/download.log`.

Official source: [DESED public evaluation archive, Zenodo record 4560759](https://zenodo.org/records/4560759). Expected archive: `DESED_public_eval.tar.gz`, **889,698,336 bytes**, MD5 **`c1bf328257523f7e93244f3c1b160eb4`**. The source describes real Creative Commons YouTube recordings.

Locally available official metadata has **692 filenames, 2,765 annotation rows and 677 source-video groups**. Metadata commit: `90d35b6191a5d8de05bca816ebc1a836e4a83a00`; SHA-256: `da3f978674311b6a7a86224a58ebab9e45d66c1d0b32ad3bd6c126cb4af76f5d`. These metadata checks do not establish audio integrity.

No public source overlaps any frozen controller partition. The source `L3SIlxdLGxI` was removed before controller splitting. The 688-recording sensitivity excludes exactly:

- `AaeemnJDijQ_250_260.wav`
- `W7GdMZgJy64_480_490.wav`
- `WP8aI1IXNCQ_0_5.wav`
- `aBA1eEsIktM_19_29.wav`

These four clips overlap published 2019 weak/unlabeled source lists. The available lists do not establish complete 2023 checkpoint or synthetic-source exposure. Reference audio detectors were previously evaluated on this corpus; it is reserved for frozen controller evaluation, not globally untouched project data. Excluding four known overlaps does not prove unseen pretrained-model exposure.

## Adapter and integrity checks

The new `public_controller_evaluation` package changes only audio/annotation/cache locations. It delegates feature extraction, frozen models, controller decisions, full causal rollouts and scoring to the existing final evaluation implementation. All generated caches/results live under `output/public_controller_evaluation`. The adapter smoke test passed **22 exact validation recording-policy comparisons** (two recordings × eleven policies), comparing events, requests, actions, finalization times and PCM bytes with saved final-preflight traces. This is not a public evaluation.

Before public inference the adapter verifies archive size/MD5; manifest provenance and exact unique 692-file membership; every extracted WAV SHA-256 and byte size; complete finite waveform decoding; sample rates, channel counts and durations; valid event classes/intervals; semantic equality to pinned official annotations; and source separation. An annotation extending ≥50 ms beyond decoded audio causes an explicit stop for diagnosis; shorter duration discrepancies are retained and reported. No clip or annotation is silently discarded.

The frozen encoder retains its existing channel averaging, 16 kHz resampling, int16 conversion, DSP and incomplete-final-batch convention. Coverage per recording is saved and must agree across every policy. The public source can contain a shorter clip; coverage is determined from actual decoded audio, never a forced ten-second duration.

**Unfinished:** archive/audio/annotation-pair verification, all 692 recording rollouts, the 688 sensitivity, confidence intervals and external-performance plots. No substitute internal or synthetic scores are labeled as public results. The pipeline and its result recount/report generation are prepared, but public-specific execution remains untested until the archive is available.

## Fixed evaluation methodology

All eleven configurations are unchanged: immediate REPORT; one-batch Fixed WAIT; Guarded no-PCM with its 200 ms guard; Uncertainty-REFINE with its <0.15 hysteresis-margin rule on the V1 REPORT/WAIT backbone; V1-2000 with its normal legal actions; V5 accuracy-only seeds 2026/2027/2028; and V6-3 seeds 2026/2027/2028. The deadline remains 2,000 ms and the additional PCM cap is 9,000 protocol bytes per recording.

| Controller | Seed | Frozen threshold | Checkpoint SHA-256 |
|---|---:|---:|---|
| V5-2026 | 2026 | 0.001 | `0c283f725f6d04a4857d8047a338c6533a8227638a5a06d8a401551337d4a942` |
| V5-2027 | 2027 | 0.001 | `d7e46050536e0d59568cba50eaceaf4e4139cf9d5f070569507274993c21e344` |
| V5-2028 | 2028 | 0.001 | `1f4d93a3a7e1f3a0a07e5be7975d1d86c460072c387787a7c3a21931cd9dfe5c` |
| V6-3-2026 | 2026 | 0.17463687062263489 | `a3e3792f22ed7eae5a35ea77b884c138019de65ae1c7764d8d0f5d27d3c98ca9` |
| V6-3-2027 | 2027 | 0.388067826628685 | `b1e2957ba84e71560bc63b89eb3f04ed0de8398fd14300ea0d036fee6329f8ca` |
| V6-3-2028 | 2028 | 0.38494651019573212 | `17d56fb58986c339cb834e0324de0111dd58d7e530a8904b60fa9642cce13946` |

Each population uses pooled micro timely/ordinary boundary F1. Onsets match within 200 ms; offsets within max(200 ms, 20% reference-event duration). Timely matching additionally requires reporting by the reference boundary plus 2,000 ms. Matching and endpoint treatment are exactly the frozen implementation. Supplemental event F1 requires both collars and uses the frozen offline closure-at-coverage-end convention; no artificial closing boundary is emitted online.

Frame delay is finalization time minus frame end; mean/p95 pool frames. Deadline misses include late frames and boundary matches lost to deadline. The proposed 850/1,400 ms mean/p95 limits are reported without filtering or retuning. Total communication includes compact int8 payload, modeled feature headers/stream markers and PCM request/data/end framing. USB transaction overhead, operating-system traffic and startup logs are excluded.

Every policy has a nominal and frozen-validation-p95-overhead replay. Each of the eight REFINE-capable configurations also has a REFINE-disabled replay. Measured controller overhead is reported but never used to change the predeclared charges. Useful-request precision compares each selected request with the same controller disabled, holding other recordings fixed in that population’s pooled counts; a training-reference diagnostic is also retained.

Paired percentile 95% intervals use 2,000 source-group bootstrap draws with seed 2026 and joint resampling across policies. Seed-family means are equal-weight means of three separate policy metrics, not ensembles or selected seeds. The 688 sensitivity filters the same completed traces and recomputes pooled scores/intervals; it does not change decisions. The reused analyzer calls its population directory `test` and its gain field `pooled_test_f1_gain`; here those refer exclusively to the indicated public population, not the internal test partition.

## Limitations and reproduction

Public data cannot resolve the prior pretrained-model provenance uncertainty. Replay timing remains hardware-calibrated simulation and does not establish real USB reliability or physical latency. Observation distributions, retrieval fractions and accuracy may shift; frozen thresholds must remain unchanged. No statistically favorable seed or population will replace the predeclared primary result.

Preservation audit passed for **26,179** prior files, including V1–V6 artifacts, final evaluation, frozen models, original firmware and receiver. No commit or push was performed.

Run in Mac Terminal with working network access, from the repository root. The existing downloader resumes completed range files; the evaluator reuses completed recording traces and isolated inference caches.

```bash
cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project
export MPLCONFIGDIR="$PWD/cache/matplotlib"
export OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
./.conda/bin/python -u scripts/fetch_public_eval.py
./.conda/bin/python -u -m public_controller_evaluation.run --stage verify
./.conda/bin/python -u -m public_controller_evaluation.run --stage all
```

`all` runs frozen policies, both population analyses, the independent recount and this report. Individual stages are `seal`, `verify`, `smoke`, `evaluate`, `analyze`, `audit`, `report`. Do not bypass failed integrity checks or substitute a partial population.

Artifacts: `output/public_controller_evaluation/{protocol.json,adapter_smoke.json,resource_status.json,download.log,preservation_audit.json}`; after successful evaluation also `dataset_verified.json`, `public_access.json`, `coverage.json`, `acceptance_audit.json`, full traces under `public692`, and both population analysis folders.
