# Controller final evaluation

Frozen controller comparison · 138 internal-test recordings · 2,000 ms deadline · 9,000-byte PCM cap

**Controller development is concluded. No V7, retraining, new threshold calibration, seed selection or hyperparameter tuning was performed.** V6-3 at its original 25% validation retrieval operating point was designated the primary learned refinement candidate before new test results were accessed. All three V6-3 and V5 accuracy-only seeds are reported.

**Primary finding:** V6-3 averages **39.83%** timely boundary F1, versus **39.84%** for V1 without refinement. The paired three-seed-mean difference is **-0.007 [-0.232, +0.239] percentage points**. This evaluation does not establish an accuracy benefit from the primary learned refinement gate.

V5 accuracy-only averages **39.48%**, below V1. V6-3 uses much less PCM than V5, but adds traffic and about 4.4 ms mean reporting delay relative to the no-refinement backbone without a demonstrated timely-F1 gain. The guarded heuristic exceeds the proposed p95 latency limit on this test population; its configuration is retained unchanged.

**Status and interpretation**

All 11 frozen policies, eight REFINE-disabled comparisons and 11 overhead sensitivity replays completed: 4,140 full recording-policy runs. The internal test partition was previously evaluated in V1 and the deadline sweep. It is held out from V2–V6 fitting, but it is not a historically untouched project benchmark. The public corpus was inspected for readiness only and was neither downloaded nor evaluated.

**Review of development evidence**

V1 established the hardware-calibrated causal environment and learned selective WAIT; the deadline sweep selected its 2,000 ms checkpoint using validation. V2 exposed substantial privileged single-request headroom but weak benefit regression. V3 favored REPORT under the original delay-heavy surrogate. V4 improved reward alignment without establishing robust refinement gains. V5 optimized complete-recording expected counts and obtained small high-traffic validation gains. V6 tested richer causal observations; temporal predictions helped at low validation traffic, but no representation passed its joint predictability/performance screen. Those findings motivated this frozen comparison rather than further development.

**Freeze and policy identities**

The final protocol was sealed at **2026-12-05T05:17:42.814420+00:00**. New internal-test access began at **2026-12-05T05:19:11.460374+00:00**. Protocol SHA-256: `ace44bdd57b3f90ee59c0ed20cd48ad80eb68c7de6d694fe04d20a638f19ff41`. Checkpoint, scaler, split, inference-model and replay provenance is linked below. Validation preflight verifies exact event/request/action/report-time equivalence for all six selected V5/V6 policies; it does not search thresholds.

| Policy | Frozen decision rule / selection |
|---|---|
| Immediate REPORT | Finalize with currently available Model 2 probabilities. |
| Fixed WAIT | Existing one-batch lookahead; flush the final available batch at observed EOF. |
| Guarded no-PCM | Existing adaptive no-PCM rule with the unchanged 200 ms guard. |
| Uncertainty-based REFINE | First legal minimum absolute hysteresis margin <0.15; otherwise the frozen V1 REPORT/WAIT backbone. This is the established V2/V5 backbone heuristic, not the legacy immediate-REPORT fallback. |
| V1-2000 | Original validation-selected DDQN checkpoint, normal three-action legal masking. Its explicit REFINE-disabled variant is also evaluated. |
| V5 | Original accuracy-only, constrained validation-selected checkpoint and threshold for each seed. No V6 traffic recalibration is used. |
| V6-3 | Original BCE classifier and original 25% validation-traffic threshold for each seed; first legal threshold crossing, then frozen V1 continuation. |

| Model | Seed | Selected epoch | Threshold | Checkpoint SHA-256 |
|---|---:|---:|---:|---|
| V5-2026 | 2026 | 25 | 0.001 | `0c283f725f6d04a4857d8047a338c6533a8227638a5a06d8a401551337d4a942` |
| V5-2027 | 2027 | 25 | 0.001 | `d7e46050536e0d59568cba50eaceaf4e4139cf9d5f070569507274993c21e344` |
| V5-2028 | 2028 | 25 | 0.001 | `1f4d93a3a7e1f3a0a07e5be7975d1d86c460072c387787a7c3a21931cd9dfe5c` |
| V6-3-2026 | 2026 | 1 | 0.17463687062263489 | `a3e3792f22ed7eae5a35ea77b884c138019de65ae1c7764d8d0f5d27d3c98ca9` |
| V6-3-2027 | 2027 | 9 | 0.388067826628685 | `b1e2957ba84e71560bc63b89eb3f04ed0de8398fd14300ea0d036fee6329f8ca` |
| V6-3-2028 | 2028 | 16 | 0.38494651019573212 | `17d56fb58986c339cb834e0324de0111dd58d7e530a8904b60fa9642cce13946` |

V1 checkpoint SHA-256: `bdcbdc934fad1b73dfc0b74d727413009d4d046829cc54ebe4a4396b402aa0a6`. V5 retains 190 inputs; V6-3 retains 341 inputs, including masked already-observed temporal predictions. Training-only normalization is reused byte-for-byte. Ground truth, unreceived features, branch outcomes and remaining recording length are not inputs.

All policies use the unchanged V1 arrival-draining environment, frozen audio models, hysteresis, feature/PCM timing, finite PCM buffer, one-request legality and 9,000-byte cap. Fixed and guarded policies call the existing baseline action function. No older simulator outputs are mixed into the new comparison. The physical Nano remains disconnected.

**Population and metrics**

The original source-group split remains 639 training, 137 validation and 138 internal-test recordings. The test partition has **138 source-video groups**, **19,895 finalized frames**, and identical replay coverage for every policy. Audio and annotation hashes and source separation are verified. Source `L3SIlxdLGxI` remains excluded for public-source overlap. Historical use of the real development collection for audio-model and project decisions remains an exposure caveat.

- **Boundary F1:** pool TP/FP/FN across recordings and classes. Each onset and offset is independently matched, within 200 ms for onsets and max(200 ms, 20% of reference event duration) for offsets. Ordinary F1 uses audio timestamps. Timely F1 additionally requires host report time ≤ reference boundary time +2,000 ms. Both boundaries need not match for one boundary TP.
- **Supplementary event F1:** pair predicted onset/offset transitions into events and require both collars in an optimal same-class event match. Reference intervals are clipped to the replay coverage; still-active predicted intervals are closed at coverage end offline. These closures never create online offset reports or change the primary boundary metrics. Report event micro F1 and unweighted ten-class macro F1; this coverage-restricted metric is not directly comparable with full-recording public-detector scores. No timely-event claim is made.
- **Latency:** host finalization time minus audio frame end, pooled over all frames. This is frame reporting latency, not event-onset detection latency. Report mean/p95, frames exceeding 2,000 ms, and ordinary boundary TPs lost to the timely matcher separately.
- **Communication:** exact int8 compact payload plus modeled feature headers/stream markers plus exact additional PCM framing. Feature-header timestamps are not saved by the simulator, so total protocol bytes are an estimate. The 9,000-byte per-recording cap applies to optional PCM, not the always-on compact stream.
- **Useful-request precision:** a request is useful when removing it, substituting that recording’s same-controller REFINE-disabled outcome while holding all other recordings fixed, strictly lowers pooled timely F1. This is retrospective evaluation, not an inference input or test-driven selection. A second diagnostic uses V6’s unchanged training-reference count totals.

**Internal-test performance**

| Policy | Timely F1 | Ordinary F1 | Event micro / macro F1 | Mean / p95 ms | Meets 850/1400? |
|---|---:|---:|---:|---:|---|
| REPORT | 38.40% | 38.40% | 29.14% / 13.41% | 700.4 / 828.0 | yes |
| Fixed-WAIT | 37.61% | 37.61% | 27.27% / 14.10% | 1008.9 / 1148.0 | no |
| Guarded-no-PCM | 37.63% | 37.74% | 27.92% / 14.04% | 839.6 / 1404.0 | no |
| Uncertainty-REFINE | 39.29% | 39.29% | 30.22% / 13.82% | 819.2 / 1017.7 | yes |
| V1-2000 | 39.84% | 39.84% | 29.90% / 13.71% | 790.4 / 1020.0 | yes |
| V5-2026 | 39.35% | 39.35% | 30.12% / 14.04% | 817.3 / 1017.7 | yes |
| V5-2027 | 39.52% | 39.52% | 30.34% / 14.17% | 815.2 / 1017.7 | yes |
| V5-2028 | 39.56% | 39.56% | 30.37% / 14.28% | 814.0 / 1017.7 | yes |
| V6-3-2026 | 39.88% | 39.88% | 30.18% / 13.77% | 794.0 / 1020.0 | yes |
| V6-3-2027 | 39.88% | 39.88% | 30.10% / 13.76% | 794.6 / 1020.0 | yes |
| V6-3-2028 | 39.74% | 39.74% | 30.03% / 13.76% | 795.9 / 1020.0 | yes |

| Family | Timely F1 mean ± seed SD | Source-group 95% interval for mean F1 | Mean delay across seeds | Mean PCM bytes / recording |
|---|---:|---:|---:|---:|
| V5-mean | 39.48% ± 0.115 pp | [34.48%, 44.29%] | 815.5 ms | 7884.2 |
| V6-3-mean | 39.83% ± 0.082 pp | [34.76%, 44.60%] | 794.8 ms | 1631.1 |

Seed SD describes variation across the three fixed trained models. The confidence interval describes resampling of source groups conditional on those models. The family means are not an ensemble, and the same recordings are not counted three times as independent observations.

![Frozen test trade-offs](ECE-M202A-Project/output/final_evaluation/accuracy_latency_communication.png)

**Paired uncertainty and predeclared primary contrast**

Intervals use 2,000 paired source-video-group bootstrap draws, seed 2026, with the same draws for every policy. Counts are pooled inside each resample before calculating F1. Frame latency quantiles are recomputed from the full weighted frame distribution. Family comparisons average the three per-seed metrics inside each resample. The primary contrast is V6-3’s equal-weight mean versus the REFINE-disabled backbone. All other contrasts are secondary, unadjusted for multiplicity; intervals should not be read as many independent significance tests.

| Policy / family | Δ timely F1 vs backbone, pp [95% CI] | vs immediate REPORT | vs guarded no-PCM | vs uncertainty |
|---|---:|---:|---:|---:|
| V1-2000 | +0.00 [+0.00, +0.00] | +1.44 [+0.11, +2.70] | +2.21 [-0.05, +4.54] | +0.55 [-0.59, +1.68] |
| V5-2026 | -0.49 [-1.55, +0.59] | +0.94 [-0.36, +2.25] | +1.71 [-0.41, +3.89] | +0.06 [-1.11, +1.25] |
| V5-2027 | -0.31 [-1.23, +0.66] | +1.12 [-0.08, +2.32] | +1.89 [-0.29, +4.11] | +0.24 [-0.95, +1.40] |
| V5-2028 | -0.28 [-1.18, +0.68] | +1.16 [-0.03, +2.36] | +1.93 [-0.20, +4.13] | +0.28 [-0.92, +1.46] |
| V5-mean | -0.36 [-1.30, +0.60] | +1.07 [-0.14, +2.29] | +1.85 [-0.29, +4.02] | +0.19 [-0.96, +1.33] |
| V6-3-2026 | +0.04 [-0.39, +0.51] | +1.48 [+0.14, +2.79] | +2.25 [-0.08, +4.53] | +0.59 [-0.67, +1.79] |
| V6-3-2027 | +0.04 [-0.24, +0.33] | +1.48 [+0.15, +2.73] | +2.25 [-0.03, +4.57] | +0.59 [-0.59, +1.72] |
| V6-3-2028 | -0.10 [-0.47, +0.24] | +1.33 [-0.06, +2.68] | +2.10 [-0.17, +4.37] | +0.45 [-0.65, +1.54] |
| V6-3-mean | -0.01 [-0.23, +0.24] | +1.43 [+0.08, +2.70] | +2.20 [-0.08, +4.48] | +0.55 [-0.61, +1.64] |

| Primary V6-3 mean minus backbone | Difference [paired 95% CI] |
|---|---:|
| Timely F1, pp | -0.01 [-0.23, +0.24] |
| Ordinary F1, pp | -0.01 [-0.23, +0.24] |
| Supplementary event micro F1, pp | +0.21 [-0.14, +0.65] |
| Mean frame delay, ms | +4.41 [+2.86, +6.07] |
| p95 frame delay, ms | +0.00 [+0.00, +0.00] |
| Additional PCM bytes / recording | +1631.15 [+1217.41, +2064.33] |
| Total modeled bytes / recording | +1631.15 [+1217.41, +2064.33] |

Deterministic replay can give degenerate p95 intervals because many frames share identical calibrated delays. These intervals do not include hardware timing uncertainty, training-data uncertainty or model-selection uncertainty. All ordinary/event F1 and latency/traffic contrasts, including V6-3 mean versus V5 mean, are retained in the machine-readable comparison.

**Communication and request quality**

Every policy sends **2,546,560 compact payload bytes** (128 int8 values per frame), **106,433 modeled FEAT header bytes**, and **4,278 PCM STREAM/END marker bytes**, totaling **2,657,271 baseline protocol bytes**. Each actual request adds 8,192 PCM payload bytes plus the existing READ / PCM DATA / PCM END framing. The table uses bytes, not bits.

| Policy | Requests / 138 | Request rate | Additional PCM wire bytes | Total modeled protocol bytes | Useful / requested | Useful precision |
|---|---:|---:|---:|---:|---:|---:|
| REPORT | 0 | 0.00% | 0 | 2,657,271 | — | — |
| Fixed-WAIT | 0 | 0.00% | 0 | 2,657,271 | — | — |
| Guarded-no-PCM | 0 | 0.00% | 0 | 2,657,271 | — | — |
| Uncertainty-REFINE | 134 | 97.10% | 1,145,253 | 3,802,524 | 22/134 | 16.42% |
| V1-2000 | 0 | 0.00% | 0 | 2,657,271 | — | — |
| V5-2026 | 130 | 94.20% | 1,110,653 | 3,767,924 | 14/130 | 10.77% |
| V5-2027 | 127 | 92.03% | 1,085,232 | 3,742,503 | 12/127 | 9.45% |
| V5-2028 | 125 | 90.58% | 1,068,161 | 3,725,432 | 12/125 | 9.60% |
| V6-3-2026 | 26 | 18.84% | 222,298 | 2,879,569 | 4/26 | 15.38% |
| V6-3-2027 | 22 | 15.94% | 188,002 | 2,845,273 | 5/22 | 22.73% |
| V6-3-2028 | 31 | 22.46% | 264,996 | 2,922,267 | 5/31 | 16.13% |

V6-3’s 25% label names its previously calibrated validation operating point. Test requesting rates are allowed to shift; no test traffic matching or threshold adjustment was performed. V5 likewise keeps threshold 0.001 for every seed. Comparisons between V5, V6 and uncertainty therefore represent frozen operating points with different traffic, not newly traffic-matched test policies.

Feature header lengths are estimated from the existing first-arrival calibration minus the six-ms transport allowance, 320-ms batch spacing and continuous-capture sample count. No new board timestamp or jitter measurement is available. USB link-layer overhead, startup/debug/model banners and offline fixture WAV upload are excluded. The compact stream is counted for the entire replay even after a request. These accounting additions do not change modeled timing, policies or legality.

![Communication breakdown](ECE-M202A-Project/output/final_evaluation/communication_breakdown.png)

**REFINE-disabled isolation and deadline behavior**

Disabling acquisition keeps every checkpoint, threshold and REPORT/WAIT decision rule unchanged. All V5, V6 and uncertainty disabled traces exactly equal the masked V1 backbone. Unmasked V1 also makes no requests on this test partition. Thus the following differences isolate acquisition and its effects on subsequent backbone decisions.

| Policy | REFINE on / off timely F1 | On−off difference, pp [95% CI] | Mean delay on / off, ms |
|---|---:|---:|---:|
| Uncertainty-REFINE | 39.29% / 39.84% | -0.55 [-1.68, +0.59] | 819.2 / 790.4 |
| V1-2000 | 39.84% / 39.84% | +0.00 [+0.00, +0.00] | 790.4 / 790.4 |
| V5-2026 | 39.35% / 39.84% | -0.49 [-1.55, +0.59] | 817.3 / 790.4 |
| V5-2027 | 39.52% / 39.84% | -0.31 [-1.23, +0.66] | 815.2 / 790.4 |
| V5-2028 | 39.56% / 39.84% | -0.28 [-1.18, +0.68] | 814.0 / 790.4 |
| V6-3-2026 | 39.88% / 39.84% | +0.04 [-0.39, +0.51] | 794.0 / 790.4 |
| V6-3-2027 | 39.88% / 39.84% | +0.04 [-0.24, +0.33] | 794.6 / 790.4 |
| V6-3-2028 | 39.74% / 39.84% | -0.10 [-0.47, +0.24] | 795.9 / 790.4 |

![Paired refinement contribution](ECE-M202A-Project/output/final_evaluation/paired_refinement.png)

| Policy | REPORT / WAIT / REFINE frames | Nominal late frames | Boundary TPs lost to deadline |
|---|---:|---:|---:|
| REPORT | 19895 / 0 / 0 | 0 | 0 |
| Fixed-WAIT | 16054 / 3841 / 0 | 0 | 0 |
| Guarded-no-PCM | 18525 / 1370 / 0 | 0 | 1 |
| Uncertainty-REFINE | 18111 / 1650 / 134 | 0 | 0 |
| V1-2000 | 17810 / 2085 / 0 | 0 | 0 |
| V5-2026 | 18155 / 1610 / 130 | 0 | 0 |
| V5-2027 | 18145 / 1623 / 127 | 0 | 0 |
| V5-2028 | 18155 / 1615 / 125 | 0 | 0 |
| V6-3-2026 | 17862 / 2007 / 26 | 0 | 0 |
| V6-3-2027 | 17882 / 1991 / 22 | 0 | 0 |
| V6-3-2028 | 17892 / 1972 / 31 | 0 | 0 |

All policies have zero nominal frame deadline misses and zero invalid requests. Guarded no-PCM loses one otherwise matched boundary to the reference-based timely deadline, despite zero late frames measured against frame end. Its p95 is 1,404 ms and therefore fails the proposed 1,400-ms aggregate limit; Fixed WAIT fails the 850-ms mean limit. Neither policy is dropped or retuned. Every learned candidate meets both proposed aggregate limits.

**Controller overhead**

The timed region includes observation/feature construction and action selection, including the gate and backbone when called. It excludes audio-model inference already represented by the frozen hardware timing model and excludes offline scoring. A separate replay charges each policy’s validation-preflight p95 cost on every decision. Those charges were sealed before test; observed test runtimes do not alter them. Costs are laptop-specific and are not USB/OS jitter bounds.

| Policy | Test controller mean / p95, ms | Frozen validation p95 charge, ms | Charged mean / p95 delay, ms | Charged timely F1 |
|---|---:|---:|---:|---:|
| REPORT | 0.0020 / 0.0022 | 0.0022 | 700.4 / 828.0 | 38.40% |
| Fixed-WAIT | 0.0020 / 0.0022 | 0.0023 | 1008.9 / 1148.0 | 37.61% |
| Guarded-no-PCM | 0.0021 / 0.0022 | 0.0024 | 839.6 / 1404.0 | 37.63% |
| Uncertainty-REFINE | 0.0291 / 0.0328 | 0.0303 | 819.3 / 1017.7 | 39.29% |
| V1-2000 | 0.0282 / 0.0296 | 0.0301 | 790.5 / 1020.0 | 39.84% |
| V5-2026 | 0.0321 / 0.0488 | 0.0497 | 817.5 / 1017.8 | 39.35% |
| V5-2027 | 0.0326 / 0.0488 | 0.0493 | 815.4 / 1017.8 | 39.52% |
| V5-2028 | 0.0327 / 0.0491 | 0.0497 | 814.2 / 1017.8 | 39.56% |
| V6-3-2026 | 0.0700 / 0.0815 | 0.0828 | 794.3 / 1020.0 | 39.88% |
| V6-3-2027 | 0.0697 / 0.0815 | 0.0826 | 794.8 / 1020.0 | 39.88% |
| V6-3-2028 | 0.0677 / 0.0815 | 0.0828 | 796.1 / 1020.0 | 39.74% |

Charging overhead changes no policy’s pooled timely F1 in this run. It does not restore feasibility for the two latency-infeasible fixed baselines. Nominal and charged traces, exact runtimes and invalid-request counts are retained.

**Validation-to-test shift and limitations**

![Validation to test shift](ECE-M202A-Project/output/final_evaluation/validation_to_test.png)

V5’s small validation accuracy gain does not carry over to internal test. V6-3’s low-traffic validation gain becomes approximately zero on average; useful-request precision is also lower. The result is reported as evidence against a demonstrated refinement advantage at these frozen settings, not as proof that useful refinement is impossible. Higher supplementary event F1 does not override the declared timely-boundary primary endpoint.

- The internal split is small and was used in earlier V1/deadline reports; the real corpus also informed historical detector/feature development. Source-group partitioning protects the current controller split, but does not certify absence of pretrained-model or project-level exposure.
- Repeated validation use selected the families, checkpoints and thresholds before this evaluation. No new test-based selection was made. Three seeds quantify optimization variability conditional on this development process, not full training-data uncertainty.
- Deterministic timing, per-recording resets, ordered EOF, finite observed coverage, one usable PCM request, and frozen audio models limit deployment realism. No physical Nano, packet-loss or sustained-load experiment was performed.
- Event F1 uses an explicitly different offline coverage/closure convention from boundary scoring. It should not be compared directly with the repository’s full-recording public detector event F1.
- Compact-feature headers are modeled, so total traffic is not an exact captured physical-wire count. Additional PCM protocol bytes and compact payload are exact within the replay contract.
- The uncertainty policy uses the same learned REPORT/WAIT backbone as the refinement gates. It is a heuristic acquisition comparator, not an entirely nonlearned end-to-end baseline. Guarded no-PCM and the fixed policies provide the latter comparisons.

**Reserved public corpus readiness — no evaluation performed**

Official metadata contains **692 recordings**, **2765 strong event rows** and **677 source-video groups**, pinned to metadata checkout `90d35b6191a5d8de05bca816ebc1a836e4a83a00`. Its SHA-256 is `da3f978674311b6a7a86224a58ebab9e45d66c1d0b32ad3bd6c126cb4af76f5d`. The [official Zenodo record](https://zenodo.org/records/4560759) lists `DESED_public_eval.tar.gz` (889.7 MB), MD5 `c1bf328257523f7e93244f3c1b160eb4`; the repository downloader records 889,698,336 bytes. The source describes real YouTube clips with Creative Commons licenses. Only the metadata/landing page was inspected in this task.

Availability checks found no complete public WAV directory, manifest or archive in the current repo, the two known sibling repositories, or the inspected Audio_Data location. No public waveform was opened. Public-controller evaluation is blocked until the resources and adapter below are prepared.

| Provenance check | Finding |
|---|---|
| Public source overlap with controller train / validation / internal test | None in all three frozen partitions. |
| Public-related source excluded before controller splitting | `L3SIlxdLGxI`; development clip `YL3SIlxdLGxI_340.000_350.000.wav` stays excluded. |
| Published 2019 weak-training overlap | `AaeemnJDijQ` (one public clip). |
| Published 2019 unlabeled-training overlap | `W7GdMZgJy64`, `WP8aI1IXNCQ`, `aBA1eEsIktM` (three public clips). |
| Earlier project use | Official 2019/2023 reference detectors were already compared on this public corpus. It is reserved for frozen controller evaluation, not globally untouched data. |
| Frozen-model training provenance | The available 2019 lists do not fully reconstruct the 2023 checkpoint’s exposure or synthetic-source provenance. No stronger non-overlap claim is justified. |

Before public evaluation: obtain and verify the official archive; verify all extracted hashes, audio formats, lengths, annotations and usable coverage; add a separate public data-root/annotation adapter without altering models or controller logic; preserve all 692 clips as the primary population and the predeclared 688-clip no-known-2019-overlap sensitivity population. Source groups, not filenames, must remain the bootstrap unit. The 688-clip view removes known overlaps only and is not proof of unseen pretrained audio.

The same checkpoints, thresholds, endpoint definitions and overhead charges are designated for that future public comparison. No public traffic/F1 calibration, seed selection or fallback to an older controller simulator is permitted. This task stops at readiness; it does not authorize or execute public scoring.

The existing download command is shown for subsequent resource preparation, but was **not run**:

```bash
./.conda/bin/python scripts/fetch_public_eval.py
```

**Checks, artifacts and reproduction**

The final audit passed 4,140 complete recording-policy recounts, audio/annotation hashes, identical coverage, chronological finalization, exact PCM framing, source separation and protocol-before-test ordering. Event matching was checked against sed_eval on 1,507 validation preflight outcomes. Fifteen explicit resampled-population checks confirm the grouped-bootstrap F1 and latency calculations. Preservation hashes confirm 20,147 previous files unchanged, including prior inference caches.

Two preflight assertions were corrected before the freeze: sed_eval’s overall error-rate FP/FN subtract substitutions, so event-F1 verification must use class-wise counts; in-memory request tuples must be normalized to their saved JSON list representation for exact trace comparison. Neither correction changed scoring, policies, models or thresholds. Both diagnostic logs are retained.

- [Frozen protocol](ECE-M202A-Project/output/final_evaluation/protocol.json), [protocol checksum](ECE-M202A-Project/output/final_evaluation/protocol.sha256), [test access and exact population](ECE-M202A-Project/output/final_evaluation/test_access.json).
- [Full comparison and paired intervals](ECE-M202A-Project/output/final_evaluation/comparison.json), [metrics CSV](ECE-M202A-Project/output/final_evaluation/comparison.csv), [bootstrap draws](ECE-M202A-Project/output/final_evaluation/bootstrap_draws.npz), [bootstrap statistics](ECE-M202A-Project/output/final_evaluation/bootstrap_statistics.npz).
- [Public readiness and overlap audit](ECE-M202A-Project/output/final_evaluation/public_readiness.json), [correctness audit](ECE-M202A-Project/output/final_evaluation/acceptance_audit.json), [preservation audit](ECE-M202A-Project/output/final_evaluation/preservation_audit.json).
- [Implementation and usage](ECE-M202A-Project/final_evaluation/README.md). `output/final_evaluation/test/{policy}/{nominal,nominal_overhead,no_refine}` contains full aggregate and per-recording traces. `request_diagnostics` retains each selected request’s counterfactual count/F1 changes. `cache` contains isolated copies/extensions; original cache files remain unchanged.
- [Freeze log](ECE-M202A-Project/output/final_evaluation/freeze.log), [test log](ECE-M202A-Project/output/final_evaluation/test.log), [analysis log](ECE-M202A-Project/output/final_evaluation/analysis.log), [audit log](ECE-M202A-Project/output/final_evaluation/audit.log).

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

Completed traces are reused; the sealed protocol rejects changed inputs. Preserve the final output rather than overwriting it for a fresh reproduction. No previous experiment, audio model, DSP, firmware or baseline-controller source was modified. No commit or push was performed.
