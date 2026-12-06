# Final physical results — prerecorded Nano–Mac system

December 5, 2026. **Physical implementation is concluded for finite prerecorded audio replay.** The frozen V1.3 Round-1 seed-2026 controller has now autonomously selected and successfully executed REFINE on the physical Nano. Its explicit REFINE-disabled comparison issued no request. Live microphone acquisition and indefinite continuous operation are future work.

This report adds the two adaptive hardware sessions and independently rechecks all sixteen saved attempts. The original [fourteen-attempt report](PHYSICAL_TEST_RESULTS.md), its figures, machine-readable audit, failed run and all original evidence are preserved byte-for-byte. Its SHA-256 is `39c0bce468c65f23f68d28704b7b007d183269fed819f30c2dc547a713300ae5`. Historical statements that autonomous physical refinement was still pending remain accurate descriptions of that earlier snapshot.

## Completed physical demonstration

The new directories are:

- `ECE-M202A-Project/output/physical_runs/adaptive-v13.XSnYI9`
- `ECE-M202A-Project/output/physical_runs/adaptive-v13-off.AraocU`

Both contain `SerialTransport` / `LiveClock` traces, captured packet payloads, console logs, saved wire-verification results and intended firmware/configuration checksums. The review reparsed the wire logs, recomputed measurements and independently reconstructed the model observations and decisions; it did not merely accept the saved verifier's `pass` field. No additional board session was executed by this audit.

The new [audit](ECE-M202A-Project/output/physical_final_review/audit/summary.json) and [artifact checks](ECE-M202A-Project/output/physical_final_review/adaptive_artifact_verification.json) pass. All **900 finalized frames** in fifteen successful sessions reproduce their causal observations, frozen detector predictions and immutable hysteresis event reports exactly. All **425 V1/V1.3 decisions** reproduce the frozen raw controller scores and masked argmax exactly. The original no-data failure remains included as a failure, with no latency estimate.

## Adaptive REFINE-on/off results

| Metric | V1.3 REFINE enabled | Same V1.3 REFINE disabled |
|---|---:|---:|
| Completion | PASS | PASS |
| Feature batches / finalized frames | 5 / 25 | 5 / 25 |
| REPORT / WAIT / REFINE | 21 / 3 / 1 | 23 / 2 / 0 |
| Requests / additional PCM protocol bytes | 1 / 8,536 | 0 / 0 |
| Mean reporting delay | 861.059 ms | 792.890 ms |
| p95 reporting delay | 1,080.726 ms | 1,022.475 ms |
| Maximum reporting delay | 1,133.333 ms | 1,086.492 ms |
| Nominal / conservative deadline misses | 0 / 0 | 0 / 0 |
| Dropped feature batches / WAIT timeouts | 0 / 0 | 0 / 0 |
| Execution safety fallbacks | 0 | 0 |
| Maximum INT8 feature error | 0 LSB | 0 LSB |
| Retrieved PCM correctness | Exact 4,096 samples | No request; not applicable |
| Total captured application bytes | 12,096 | 3,560 |
| Controller CPU mean / p95 / max | 0.349 / 0.368 / 4.384 ms | 0.189 / 0.477 / 0.748 ms |
| Host packet queue high-water mark | 1 | 1 |
| Max feature-packet queue residence | 5.636 ms | 0.576 ms |

Both runs satisfy the actual **2,000 ms per-frame reporting deadline** and the **9,000-byte optional PCM budget**. The enabled run's mean is **11.059 ms above the proposed 850 ms reference limit**, while its p95 is below 1,400 ms. The disabled run meets both reference limits. This distinction is retained; the 850/1,400 limits are evaluation criteria, not modified controller legality. The enabled-minus-disabled mean difference is **68.169 ms**, and the p95 difference is **58.251 ms**. These are two separate physical executions, not an estimate from repeated paired trials.

Delays use actual host reporting times aligned to receipt of `PCM STREAM`, minus the corresponding frame end. The conservative board-aligned estimates give means 861.060/792.891 ms, p95 1,080.728/1,022.476 ms and maxima 1,133.336/1,086.494 ms, again with no misses. One-way startup/USB alignment uncertainty remains; these are not externally synchronized hard real-time bounds.

### Autonomous action and legality

Both sessions load canonical checkpoint `output/controller_v1_3/round1/full/2026/best_constrained.pt`, epoch 1, SHA-256:

`d8f0624ae62f6079e4a318aae37bbf342844a6dd59ba6d015f18ee4e67c4929f`

Its identity matches the original freeze manifest, whose unchanged SHA-256 is `739b53376cbeea9b911a223608511e4f36eb6aa4c6737c28784feec4c602a2a6`. No forced-REFINE policy, action margin, retrained gate or threshold was used.

At frame 0 in the enabled run, only the first five-feature packet had arrived. Observation construction occurred at host elapsed **1,153.394 ms**. The raw REPORT/WAIT/REFINE scores were **−0.683447 / −0.687577 / −0.659537**. The original masked argmax selected REFINE. Selection and execution masks were both `[true, true, true]`, and the executed action was 2, matching the selection. Available deadline slack at observation was approximately **1,166.607 ms**, conservative PCM lifetime **878.607 ms**, PCM-available flag true and all **9,000 bytes** unspent. Legality remained valid after controller computation.

In the disabled run, frame-0 scores were **−0.680416 / −0.684700 / −0.656765**. The REFINE score remained highest, but both selection and execution masks were `[true, true, false]`; the unchanged legal argmax selected and executed REPORT. The small raw-score difference reflects actual elapsed-time observation differences between sessions, not different model weights. The audit checks the same frozen network separately at each session's equivalent observed state.

Every frame's selected/executed action, selection/execution masks, already-received feature count, observation scalars and controller scores were checked. Maximum observation, detector-probability and controller-score reconstruction errors are **0.0**. No later packet, annotation or ground-truth-derived quantity was used in the reconstructed inference state. The stream commits frames chronologically; recomputation does not revise prior event reports.

### Retrieval and replacement

The enabled session issued request ID 1 for **first sample 2,048, count 4,096**, corresponding to frame 0's existing 256 ms crop. The PCM response completed with `OK`. Every sample and chunk offset matches the generated fixture exactly; there was no duplicate request, partial acceptance or retry.

| Measured operation | Duration |
|---|---:|
| Engine request RTT | 83.915 ms |
| Independently timed READ-to-PCM-END wire receipt | 83.807 ms |
| Host replacement plus recomputation | 15.267 ms |
| Large CNN call | 14.443 ms |
| BiGRU recomputation on the received prefix | 0.771 ms |
| Retrieval plus host work | **99.182 ms** |

The host total includes orchestration overhead, explaining the difference from the sum of model calls. The same frozen normalization, large-CNN feature and alpha=1 replacement were used. Frame 0 was committed at host elapsed **1,257.061 ms**, a frame-end delay of **937.061 ms**. The reconstructed replaced-feature BiGRU probabilities exactly match the physical trace. The disabled session never calls the large CNN; its initial frame reports at 1,149.377 ms, a delay of 829.377 ms.

Both sessions send 3,200 feature payload bytes, 128 FEAT header bytes, 31 stream-marker bytes and 201 startup/banner bytes. The request adds 8,192 PCM payload bytes plus 344 bytes of READ/DATA/END framing, totaling **8,536** bidirectional protocol bytes. USB link-layer framing, flashing and offline fixture upload are excluded. The 9,000-byte limit applies to additional PCM, not the always-on compact stream. The disabled run's zero request count is independently confirmed from the wire log.

### Production timing and queue behavior

With REFINE enabled, firmware feature-ready gaps are **383, 312, 313, 316 ms**, and complete-packet arrival gaps are **382.881, 311.801, 312.836, 316.301 ms**. Without REFINE, ready gaps are **320, 321, 320, 323 ms**, and arrival gaps **320.283, 320.389, 320.507, 323.356 ms**. The delayed next batch followed by catch-up is consistent with the previously observed retrieval contention. There is no missing batch or growing host queue in these finite sessions.

Host queue high-water counts packet objects, not MCU feature queue depth. Numerical producer missed-tick counts and MCU queue high-water marks are not transmitted by the frozen stream. `PASS` implies zero producer missed ticks under the inspected firmware's end-of-stream self-check, but no independent numerical telemetry is inferred. The first enabled controller call took 4.384 ms; the trace preserves that actual delay, and the request remained legal afterward.

## Complete saved hardware population

There are now **16 attempts, 15 successful completions and one no-data startup timeout**, spanning two validation source recordings. The original short/long fixtures are nested prefixes of one source; the adaptive fixture is a prefix of the second source. The three successful PCM transfers consist of two forced diagnostics and one autonomous V1.3 request. Failed runs are not discarded or assigned zero latency.

| Run | Policy | Mean / p95 / max delay ms | REPORT / WAIT / REFINE | PCM bytes |
|---|---|---:|---:|---:|
| `adaptive-v13-off.AraocU` | V1.3 off | 792.89 / 1022.48 / 1086.49 | 23 / 2 / 0 | 0 |
| `adaptive-v13.XSnYI9` | V1.3 | 861.06 / 1080.73 / 1133.33 | 21 / 3 / 1 | 8,536 |
| `long-refine.oMNmHV` | forced-REFINE | 727.04 / 867.23 / 930.86 | 99 / 0 / 1 | 8,536 |
| `long-report.LAKUzw` | REPORT | 707.94 / 838.49 / 846.01 | 100 / 0 / 0 | 0 |
| `long-report.wa8hWR` | REPORT | 706.44 / 838.51 / 844.53 | 100 / 0 / 0 | 0 |
| `long-v1.rB5PHc` | V1-2000 | 753.10 / 959.83 / 968.87 | 93 / 7 / 0 | 0 |
| `long-v13-off.8hHdmx` | V1.3 off | 813.36 / 968.06 / 1148.73 | 85 / 15 / 0 | 0 |
| `long-v13.iZVN2D` | V1.3 | 813.78 / 967.81 / 1148.56 | 85 / 15 / 0 | 0 |
| `long-wait.QCVoor` | Fixed-WAIT | 1012.51 / 1157.99 / 1165.25 | 81 / 19 / 0 | 0 |
| `short-refine.62sHvV` | forced-REFINE | 763.87 / 889.99 / 932.99 | 24 / 0 / 1 | 8,536 |
| `short-report.fkpO7Z` | REPORT | 703.58 / 832.37 / 834.59 | 25 / 0 / 0 | 0 |
| `short-v1.P34Ydl` | V1-2000 | 729.27 / 882.26 / 957.56 | 24 / 1 / 0 | 0 |
| `short-v13-off.PXCkls` | V1.3 off | FAILED; no data | 0 / 0 / 0 | 0 |
| `short-v13-off.davUNR` | V1.3 off | 792.50 / 1071.86 / 1148.22 | 23 / 2 / 0 | 0 |
| `short-v13.40KvYf` | V1.3 | 792.47 / 1071.35 / 1147.78 | 23 / 2 / 0 | 0 |
| `short-wait.LRkdD4` | Fixed-WAIT | 959.91 / 1150.37 / 1154.38 | 21 / 4 / 0 | 0 |

All successful runs have zero dropped batches and zero nominal/conservative frame deadline misses. Only long REPORT has two repeats in the original population; most modes have a single session. These counts are descriptive hardware evidence, not an independent reliability or accuracy study. The preserved [earlier report](PHYSICAL_TEST_RESULTS.md) contains full per-run generation/arrival/queue statistics and the original software comparison.

## Fixture and deployment identity

The adaptive recording is `Y-8ju6V8B5Oc_40.000_50.000.wav`, from validation. It was selected by **earliest saved legal request frame, then lexicographic filename**, among existing saved seed-2026 requests. No accuracy improvement, F1, reward or usefulness was used for selection. The fixture contains 35,584 PCM samples / 2.224 s and five feature batches. Its unchanged header SHA-256 is:

`049676cfa3f221657d31d930e40ea4a72e611529bf3f015b7beb1987e491df25`

The now-compiled adaptive firmware is **299,712 bytes**, SHA-256:

`2c00a05663ce77bd2db2cb1eb4f876d6a0cc07a4083fe44f5ac8e0e9bfb65cdb`

Configuration SHA-256: `52037f48faeb8a8d4372867c1ad2281fc2262fae801610c93de88d1e860d2129`. Both sessions' intended-firmware files match the preserved binary/configuration. Exported binary, ELF and configuration checksums pass. Linker values confirm **31.54% FLASH** and **78.12% static RAM** (204,776 of 262,144 bytes); these are not runtime stack/heap peaks.

The two run folders do not include application-port identity, startup UTC files or a complete flash transcript/readback. Matching intended binary/configuration hashes, physical serial traces, startup banners and exact feature/PCM payloads support the deployment identity; they are not cryptographic attestation of the board's flash contents. This limitation is recorded without requiring another physical experiment to reopen the concluded implementation.

## Relationship to software and quantitative evaluation

The earlier adaptive software CLI rehearsal also selected 21 REPORT / 3 WAIT / 1 REFINE and verified the same bytes. Its mean delay was 805.394 ms versus the observed physical 861.059 ms. Its simulated packet schedule and roughly 53.8 ms synthetic PCM response do not reproduce measured USB retrieval/producer contention; do not label that rehearsal as a hardware timing measurement or retune the controller from the difference. The frozen research evaluator remains a third, distinct calibrated replay implementation with its previously declared timing parameters.

The enabled physical run emits one event boundary and the disabled run three; this is verified detector behavior, not evidence that either is more accurate. The adaptive example was selected for action coverage and has no new accuracy score in this report. It is excluded from internal-test/public quantitative claims. No statistically significant accuracy improvement follows from these two physical sessions.

Final quantitative evaluation follows the unchanged [FINAL_EVALUATION_PLAN.md](FINAL_EVALUATION_PLAN.md) through a separately sealed `frozen_v13_evaluation` package. Its internal/public findings are reported separately. Physical completion does not depend on obtaining public data, and external accuracy results do not change the deployed controller.

## Reproduction and preserved scope

To independently audit the current saved hardware logs again, choose a fresh output directory:

```bash
cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project
OMP_NUM_THREADS=1 .conda/bin/python -m physical_results.audit \
  --output output/physical_final_review/audit_repeat
(cd output/hardware_integration/build/adaptive && shasum -a 256 -c SHA256SUMS)
.conda/bin/python -m streaming_integration.verify_wire \
  output/physical_runs/adaptive-v13.XSnYI9/wire.jsonl \
  --fixture output/hardware_integration/fixtures/adaptive/pcm_fixture.h
.conda/bin/python -m streaming_integration.verify_wire \
  output/physical_runs/adaptive-v13-off.AraocU/wire.jsonl \
  --fixture output/hardware_integration/fixtures/adaptive/pcm_fixture.h
```

The original build/flashing/receiver commands remain in the earlier physical report. This audit changed no firmware, receiver, controller or model behavior, and did not reflash a board. Original reports, artifacts and failed runs are preserved. No commit or push was performed.

The completed implementation is finite prerecorded audio replay on Nano → compact INT8 feature batches over USB → Mac frozen BiGRU and V1.3 → optional PCM retrieval, large-CNN replacement and chronological immutable reports. **Microphone acquisition and indefinite operation are outside the final implementation scope.** Future work retains the documented full-prefix BiGRU growth, continuous session boundaries/event-state resets, PCM-budget reset policy, 32-bit sample/timestamp and request-ID rollover, clock resynchronization and additional numerical producer/queue telemetry issues. None is silently resolved by changing the frozen detector or controller.
