# Physical Nano prerecorded replay results

December 5, 2026. Final implementation scope: finite prerecorded PCM replay on the Arduino Nano 33 BLE Sense, with frozen audio models and the selected V1.3 Round-1 controller on the Mac. Microphone acquisition and indefinite continuous operation are future work.

**Thirteen of fourteen saved hardware attempts completed successfully.** All 850 finalized frames passed the independent feature, observation, detector-output and event-order checks. No successful session dropped a feature batch or exceeded the 2,000 ms reporting deadline. The unsuccessful attempt timed out before receiving any data; it remains in the results. **V1.3 did not autonomously select REFINE in these physical experiments.** Both completed retrievals were forced-REFINE diagnostics. A separate development fixture now produces autonomous REFINE in software; its physical demonstration is pending.

This report audits existing physical evidence. No board was used for a new session during this review. It does not establish statistically significant accuracy improvement, live microphone operation or continuous-operation reliability.

## Evidence and independent verification

All fourteen directories under `ECE-M202A-Project/output/physical_runs/` were inspected, including failures. The independent audit reads each `trace.json` and `wire.jsonl`, rather than accepting its saved summary or `wire_verification.json` as proof. Recomputed results are in [audit/summary.json](ECE-M202A-Project/output/physical_test_review/audit/summary.json); [runs.csv](ECE-M202A-Project/output/physical_test_review/figures/runs.csv) provides a flat export. The implementation is [physical_results/audit.py](ECE-M202A-Project/physical_results/audit.py).

The audit verifies:

- `SerialTransport`, `LiveClock` and physical-source designations; the unchanged deadline and PCM budget; start/end markers; batch sample indices, frame coverage and chronological reports.
- Every captured INT8 feature payload against the generated firmware reference, and every retrieved little-endian PCM sample against the fixture. It independently recounts payloads, recorded ASCII header lengths, commands and completion packets, accommodating the captured CR/LF expansion without changing byte accounting.
- All **850** 61-dimensional observations from already-received prefixes, actual decision timestamps, committed hysteresis state and resource availability. It checks legality, receipt-before-use and selected/executed actions. It never substitutes nominal arrival times for physical timestamps.
- The real frozen BiGRU probabilities and post-retrieval CNN replacement, and the resulting immutable event sequence. For the **375** V1/V1.3 decisions, it additionally reloads the manifest-bound checkpoint and verifies raw scores and original masked argmax.

Maximum observation, detector-probability and controller-score differences were **0.0** in this environment; the declared tolerance was 2e-6. All fourteen audits passed, with the no-data attempt classified separately as a consistent failure. Feature equality was **0 INT8 LSB**, within the existing ±1 tolerance. Both requested 4,096-sample PCM crops matched exactly. Runs without a request provide no independent evidence about PCM transfer correctness.

The saved traces are application-level parsed wire logs, not an independent USB analyzer capture. They cannot recover bytes lost before logging. Six long-run folders also contain console and saved verifier outputs; the independent audit covers folders without those supplementary files. The historical folders do not consistently preserve a flashed-binary hash, actual port identity and flash transcript. The currently preserved binary/configuration hashes plus matching feature payloads and model banners corroborate the firmware configuration, but cannot cryptographically prove which binary was flashed for every historical run.

## Population and reporting-delay definition

Both original fixtures are nested prefixes of the same validation recording, `YzY_7jujh3t4_300.000_310.000.wav`: short contains **35,584 samples / 2.224 s**, five feature batches and 25 report frames; long contains **112,384 samples / 7.024 s**, twenty batches and 100 report frames. These are two fixture lengths, not independent accuracy populations. Every physical learned-controller run uses seed 2026. V6-3, guarded and uncertainty policies have software checks but no physical session in this saved population.

For frame i, the audited delay is `host_report_ms - (audio_sample + 1024)/16`, with host time aligned to receipt of `PCM STREAM`. The p95 is the NumPy 95th percentile over that run's finalized frames; maximum is also reported. These are frame-report delays, not event-onset detection delays. Board-ready-based conservative delays were independently checked too; they also have zero deadline misses. The origin includes an unresolved one-way USB/start-marker alignment uncertainty, so neither estimate is an absolute hardware deadline guarantee.

`LOOKAHEAD` in stored traces is WAIT in this report. Action counts count the selected/executed decision for each finalized frame: a WAIT or REFINE decision eventually reports that frame, but is not counted again as a separate REPORT action.

| Run | Policy | Batches / frames | Mean / p95 / max delay (ms) | REPORT / WAIT / REFINE | PCM bytes | Total app bytes |
|---|---|---:|---:|---:|---:|---:|
| `short-refine.62sHvV` | forced-REFINE | 5 / 25 | 763.87 / 889.99 / 932.99 | 24 / 0 / 1 | 8,536 | 12,096 |
| `short-report.fkpO7Z` | REPORT | 5 / 25 | 703.58 / 832.37 / 834.59 | 25 / 0 / 0 | 0 | 3,560 |
| `short-v1.P34Ydl` | V1-2000 | 5 / 25 | 729.27 / 882.26 / 957.56 | 24 / 1 / 0 | 0 | 3,560 |
| `short-v13-off.PXCkls` | V1.3 off | 0 / 0 | FAILED; no samples | 0 / 0 / 0 | 0 | 0 |
| `short-v13-off.davUNR` | V1.3 off | 5 / 25 | 792.50 / 1071.86 / 1148.22 | 23 / 2 / 0 | 0 | 3,560 |
| `short-v13.40KvYf` | V1.3 | 5 / 25 | 792.47 / 1071.35 / 1147.78 | 23 / 2 / 0 | 0 | 3,560 |
| `short-wait.LRkdD4` | Fixed-WAIT | 5 / 25 | 959.91 / 1150.37 / 1154.38 | 21 / 4 / 0 | 0 | 3,560 |
| `long-refine.oMNmHV` | forced-REFINE | 20 / 100 | 727.04 / 867.23 / 930.86 | 99 / 0 / 1 | 8,536 | 22,091 |
| `long-report.LAKUzw` | REPORT | 20 / 100 | 707.94 / 838.49 / 846.01 | 100 / 0 / 0 | 0 | 13,555 |
| `long-report.wa8hWR` | REPORT | 20 / 100 | 706.44 / 838.51 / 844.53 | 100 / 0 / 0 | 0 | 13,555 |
| `long-v1.rB5PHc` | V1-2000 | 20 / 100 | 753.10 / 959.83 / 968.87 | 93 / 7 / 0 | 0 | 13,555 |
| `long-v13-off.8hHdmx` | V1.3 off | 20 / 100 | 813.36 / 968.06 / 1148.73 | 85 / 15 / 0 | 0 | 13,555 |
| `long-v13.iZVN2D` | V1.3 | 20 / 100 | 813.78 / 967.81 / 1148.56 | 85 / 15 / 0 | 0 | 13,555 |
| `long-wait.QCVoor` | Fixed-WAIT | 20 / 100 | 1012.51 / 1157.99 / 1165.25 | 81 / 19 / 0 | 0 | 13,555 |

The primary V1.3 means are **792.47 ms short / 813.78 ms long**, with p95 **1,071.35 / 967.81 ms**. Both satisfy the proposed 850/1,400 ms reference limits on these fixtures. Fixed-WAIT exceeds the proposed mean limit, though it satisfies the actual 2,000 ms frame deadline. The proposed mean/p95 limits are evaluation criteria, not altered legality masks. V1.3 on/off has the same action sequence here because the enabled controller never requests PCM; small timing differences are separate host executions, not an accuracy or refinement benefit.

The failed `short-v13-off.PXCkls` contains `OSError("TimeoutError('Timed out waiting for Nano USB data')")`, an empty wire log and zero frames. There is no startup marker or evidence identifying whether reset, port selection or USB state caused it. Its latency, deadline behavior and feature correctness are **unmeasured**, not zero or successful. Completion is 6/7 short attempts and 7/7 long attempts, or 13/14 overall. These descriptive counts are not a reliability estimate from independent trials.

![Physical reporting delays](ECE-M202A-Project/output/physical_test_review/figures/physical_delays.png)

## Feature production, arrival, queues and host work

Generation gaps below are differences between firmware `ready_ms` values, not direct per-block CNN execution times. Arrival gaps use complete-packet receipt timestamps from the Mac. Per-run p95 values and full gap sequences are retained in the audit JSON.

| Run | Generation gap mean / min–max (ms) | Arrival gap mean / min–max (ms) | Host queue HWM | Max feature queue residence (ms) | Controller mean / p95 (ms) |
|---|---:|---:|---:|---:|---:|
| `short-refine.62sHvV` | 330.750 / 312.000–383.000 | 330.893 / 311.580–382.830 | 3 | 4.840 | 0.050 / 0.110 |
| `short-report.fkpO7Z` | 321.250 / 320.000–323.000 | 321.123 / 320.365–323.287 | 5 | 5.018 | 0.063 / 0.156 |
| `short-v1.P34Ydl` | 321.000 / 320.000–323.000 | 321.119 / 320.201–323.582 | 1 | 0.637 | 0.329 / 0.441 |
| `short-v13-off.davUNR` | 321.000 / 320.000–323.000 | 321.105 / 320.209–323.417 | 1 | 3.353 | 0.324 / 0.560 |
| `short-v13.40KvYf` | 321.000 / 320.000–323.000 | 321.008 / 319.991–321.955 | 1 | 0.620 | 0.175 / 0.399 |
| `short-wait.LRkdD4` | 321.000 / 320.000–323.000 | 321.118 / 320.277–323.280 | 1 | 0.476 | 0.078 / 0.134 |
| `long-refine.oMNmHV` | 320.579 / 312.000–384.000 | 320.544 / 311.982–383.620 | 3 | 0.570 | 0.033 / 0.082 |
| `long-report.LAKUzw` | 320.526 / 320.000–323.000 | 320.572 / 320.250–323.302 | 1 | 3.855 | 0.060 / 0.156 |
| `long-report.wa8hWR` | 320.579 / 320.000–323.000 | 320.561 / 320.196–323.347 | 1 | 0.633 | 0.045 / 0.114 |
| `long-v1.rB5PHc` | 320.579 / 320.000–323.000 | 320.568 / 320.090–323.407 | 1 | 0.651 | 0.169 / 0.374 |
| `long-v13-off.8hHdmx` | 320.579 / 320.000–323.000 | 320.574 / 320.315–323.329 | 1 | 0.555 | 0.119 / 0.287 |
| `long-v13.iZVN2D` | 320.526 / 320.000–322.000 | 320.571 / 320.057–323.404 | 1 | 0.587 | 0.138 / 0.348 |
| `long-wait.QCVoor` | 320.579 / 320.000–323.000 | 320.567 / 320.293–323.355 | 1 | 0.496 | 0.047 / 0.110 |

Unrequested batches arrive approximately every **320.5–321.1 ms**. The forced request delays the following generation gap to **383 ms short / 384 ms long**, and the corresponding arrival gap to **382.83 / 383.62 ms**. Subsequent approximately 312–313 ms gaps catch up; the long fixture returns to roughly 320 ms. This is visible contention rather than a missing batch. First batches arrive near the historical 1,146 ms calibration; ready timestamps precede arrival by roughly 5–7 ms under the chosen stream-origin alignment.

All thirteen successful traces have **zero dropped batches, zero nominal/conservative late frames, zero WAIT timeouts and zero execution safety fallbacks**. The host queue high-water mark counts all packet kinds, including startup and PCM packets; it is not the MCU feature queue depth. The largest measured feature-packet queue residence is **5.018 ms**. There is no accumulating host queue in these short sessions. The frozen stream does not transmit numerical producer missed-tick counts or MCU queue high-water marks. Its verified `PASS` condition implies zero missed producer ticks, conditional on the inspected firmware, but this is not independent numeric telemetry and the failed run supplies none.

Controller timings include observation/policy selection as instrumented by the receiver. V1.3 enabled mean/p95 are **0.175/0.399 ms short** and **0.138/0.348 ms long**. These physical-host timings should not replace the original research replay's fixed allowances. All BiGRU/CNN call measurements are preserved in each trace and summarized in the audit. Full-prefix BiGRU work increases with received history; these finite runs do not establish bounded cost for indefinite streams.

![Observed feature arrival gaps](ECE-M202A-Project/output/physical_test_review/figures/feature_arrival_gaps.png)

## PCM retrieval, refinement and communication

Both forced requests use frame 0, first PCM sample 2,048, count 4,096 and request ID 1, and end with `OK`. No retry occurs.

| Physical run | Engine retrieval RTT (ms) | Host replacement + recomputation (ms) | Large CNN (ms) | BiGRU after replacement (ms) | Retrieval + host work (ms) |
|---|---:|---:|---:|---:|---:|
| Short forced REFINE | 83.078 | 17.136 | 16.219 | 0.862 | 100.214 |
| Long forced REFINE | 84.298 | 17.392 | 16.738 | 0.603 | 101.690 |

The host total includes orchestration overhead, so the two model-call columns need not sum exactly to it. The wire log independently supplies command-to-PCM-END receipt times; these are retained alongside engine RTT in the audit. Both requests stayed below 9,000 bytes. No physical failed or incomplete PCM request was present; that path has software tests only.

| Application-level byte component | Short, no request | Long, no request | Added by one observed request |
|---|---:|---:|---:|
| INT8 feature payload | 3,200 | 12,800 | 0 |
| FEAT headers in addition to payload | 128 | 523 | 0 |
| Stream start/end markers | 31 | 31 | 0 |
| PCM payload | 0 | 0 | 8,192 |
| READ / PCM DATA / PCM END framing | 0 | 0 | 344 |
| Startup/model/debug banners | 201 | 201 | 0 |
| **Total captured application bytes** | **3,560** | **13,555** | **8,536** |

Thus total application bytes are **12,096 short forced / 22,091 long forced**. The additional PCM charge includes the 17-byte outgoing READ command and all reply framing. The cap applies to optional PCM, not total feature traffic. USB link-layer overhead, offline fixture generation/upload and flashing are excluded. The no-data failed attempt has zero logged bytes, not proof that no USB traffic occurred outside the capture. Research evaluation totals exclude startup banners and estimate feature-header sizes; compare those with the **stream-protocol** totals, 3,359/13,354 without requests, rather than silently mixing definitions.

## Physical results versus desktop software

The paired entries below use the earlier real-model **simulated-packet smoke tests**, `output/physical_integration/fixture_smoke/summary.json`, for the same fixture/policy/seed/mode. Their action counts match every successful physical session. Smoke tests use a virtual packet clock and measured host CPU; they are not physical measurements or the hardware-calibrated research evaluation.

| Run | Software mean / p95 (ms) | Physical mean / p95 (ms) | Mean difference (ms) |
|---|---:|---:|---:|
| `short-refine.62sHvV` | 709.57 / 826.66 | 763.87 / 889.99 | +54.30 |
| `short-report.fkpO7Z` | 698.53 / 826.53 | 703.58 / 832.37 | +5.05 |
| `short-v1.P34Ydl` | 724.16 / 877.68 | 729.27 / 882.26 | +5.11 |
| `short-v13-off.davUNR` | 788.15 / 1069.55 | 792.50 / 1071.86 | +4.35 |
| `short-v13.40KvYf` | 788.15 / 1069.54 | 792.47 / 1071.35 | +4.32 |
| `short-wait.LRkdD4` | 954.54 / 1146.50 | 959.91 / 1150.37 | +5.37 |
| `long-refine.oMNmHV` | 702.06 / 827.97 | 727.04 / 867.23 | +24.98 |
| `long-report.LAKUzw` | 699.31 / 827.85 | 707.94 / 838.49 | +8.63 |
| `long-report.wa8hWR` | 699.31 / 827.85 | 706.44 / 838.51 | +7.12 |
| `long-v1.rB5PHc` | 744.19 / 954.78 | 753.10 / 959.83 | +8.91 |
| `long-v13-off.8hHdmx` | 804.96 / 955.96 | 813.36 / 968.06 | +8.40 |
| `long-v13.iZVN2D` | 804.99 / 956.06 | 813.78 / 967.81 | +8.78 |
| `long-wait.QCVoor` | 1003.39 / 1147.75 | 1012.51 / 1157.99 | +9.12 |

Nonretrieval physical means are roughly 4–9 ms higher. Forced-REFINE differences are larger because the software packet helper does not reproduce the physical stream contention and delivers PCM on a synthetic schedule. In particular, its roughly 53 ms synthetic PCM response must not be reported as measured Nano retrieval RTT. The frozen research replay separately models **105.421 ms** total refinement and **61.704 ms** next-batch contention; the physical results above are broadly compatible with those calibrated scales, but two requests are insufficient for a new distribution estimate. No timing calibration, model or policy was changed using these results.

![Physical versus software mean delay](ECE-M202A-Project/output/physical_test_review/figures/physical_vs_software.png)

## Separate autonomous-REFINE demonstration

No V1.3 physical trace contains REFINE, so an additional fixture was selected from existing **validation** development data. Selection read only filenames and saved request positions in seed-2026 epoch-1 validation traces. It sorted the 59 recordings with requests by earliest legal request frame, then lexicographic filename. No F1, reward, usefulness or accuracy improvement was consulted.

Selected recording: **`Y-8ju6V8B5Oc_40.000_50.000.wav`**. The saved complete-recording controller requests at frame 0, PCM first sample 2,048. The new five-batch fixture contains 35,584 samples / 2.224 s:

`ECE-M202A-Project/output/hardware_integration/fixtures/adaptive/pcm_fixture.h`

Fixture SHA-256: `049676cfa3f221657d31d930e40ea4a72e611529bf3f015b7beb1987e491df25`.

The existing fixture generator and frozen TFLite model were reused, with no model export. Hamming/mel constants were checked byte-for-byte against the old fixture. The [selection and rehearsal manifest](ECE-M202A-Project/output/physical_test_review/adaptive_demo/manifest.json) includes all candidate request positions, source/checkpoint/model hashes, generation command and simulated traces.

| Software-only rehearsal | REPORT / WAIT / REFINE | PCM protocol bytes | Outcome |
|---|---:|---:|---|
| Nominal synthetic packet arrivals, real frozen host models | 21 / 3 / 1 | 8,536 | Legal autonomous frame-0 REFINE, exact PCM |
| Existing short hardware arrival timestamps reused as a simulated schedule | 21 / 3 / 1 | 8,536 | Legal autonomous frame-0 REFINE, exact PCM |
| Same controller with REFINE disabled | 23 / 2 / 0 | 0 | No request |
| Independent `streaming_integration.run --wav` entry point, including real TFLite encoding | 21 / 3 / 1 | 8,536 | Pass, all 25 frames, zero deadline misses |

The CLI's first raw REPORT/WAIT/REFINE scores were approximately **−0.67872 / −0.68316 / −0.65523**, with all three actions legal. The model chose REFINE by its unchanged masked argmax. Reusing another recording's arrival schedule is explicitly a simulation; it does not recreate hardware contention for this new waveform. Actual hardware timing can change the decision, so physical autonomous REFINE remains unverified. Keep any non-REFINE physical result rather than altering thresholds or forcing the learned action.

This example is selected for **action coverage** and excluded from quantitative accuracy claims. No accuracy annotations were loaded for the demonstration. A forced-REFINE run cannot substitute for its autonomous-action evidence.

## Build and hardware demonstration commands

All commands below run from normal Mac Terminal. The only existing source edits in this review allow the fixture name `adaptive` in `build_fixture.sh` and `resume_fixture_export.sh`; all firmware flags, binary/configuration checks and provenance handling remain unchanged. No firmware source or receiver/controller behavior was edited.

Existing short and long binaries are preserved:

| Fixture | Binary size / linker FLASH used | FLASH of 928 KiB | Linker static RAM / 256 KiB | Binary SHA-256 |
|---|---:|---:|---:|---|
| Short | 299,712 B | 31.54% | 204,776 B / 78.12% | `19149979adebae172442c24383992f3e6ebb745458d5507fe1320bc9e02856b6` |
| Long | 501,312 B | 52.75% | 204,776 B / 78.12% | `fec0edd11e3e1b893685dd2ce7db002ad62a0103e9f736d6ab0faa705f10619f` |

Memory figures are confirmed from `_flash_used` and `_image_ram_size` in the preserved linker maps; they are not runtime stack/heap high-water measurements. The selectively cloned Zephyr workspace has a partial West freeze, with installed revisions and absent projects explicitly recorded. Required-module checks passed in the saved provenance. No extra modules need downloading.

The attempted adaptive build stopped at Docker image inspection with `permission denied ... /Users/weizz/.orbstack/run/docker.sock`. No adaptive binary was produced, and neither existing binary changed. This environment does not offer a usable Docker permission escalation. Reuse the installed OrbStack image in normal Terminal:

```bash
cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project
export COURSE_ZEPHYR_DIR="$PWD/../course-software-83a3ac6/zephyr"
export P13_FIRMWARE_IMAGE=sha256:09ba74d0f58117703fd75e1e3fdf8db2f2a971abd2d06537f5ded8b7b6ab81f5
git -C "$COURSE_ZEPHYR_DIR/.." rev-parse HEAD
docker image inspect "$P13_FIRMWARE_IMAGE" --format '{{.Id}} {{.Architecture}}'
bash streaming_integration/build_fixture.sh adaptive
```

The course revision must remain `83a3ac6ccf585b2b647d3d6c654b616de8c29cb8`. The expected existing project image is the SHA above; base course image remains installed separately. If the adaptive binary was successfully exported and only provenance needs recovery, use `bash streaming_integration/resume_fixture_export.sh adaptive`; do not rerun the compiler over an existing binary. Before flashing, require:

```bash
(cd output/hardware_integration/build/adaptive && shasum -a 256 -c SHA256SUMS)
```

Connect the Nano and close other serial monitors. Inspect `system_profiler SPUSBDataType` and `find /dev -maxdepth 1 -name 'cu.usb*' -print`. **Double-tap RESET**, then inspect them again to identify this board's bootloader port. Do not reuse a guessed application port for flashing. The existing host BOSSA utility is under the course homework directory; the following function stops if a version, checksum, configuration or port check fails:

```bash
p13_flash_adaptive() (
  set -eu
  export P13_BOSSAC=/Users/weizz/UCLA/2026_Fall/M202/HW/programming3/A3-Part2/bin/bossac
  "$P13_BOSSAC" --version
  (cd output/hardware_integration/build/adaptive && shasum -a 256 -c SHA256SUMS)
  grep -qx 'CONFIG_FLASH_LOAD_OFFSET=0x10000' output/hardware_integration/build/adaptive/.config
  grep -qx 'CONFIG_TENSORFLOW_LITE_MICRO_CMSIS_NN_KERNELS=y' output/hardware_integration/build/adaptive/.config
  printf 'Paste the verified Nano BOOTLOADER port: '
  read -r P13_BOOT_PORT
  test -c "$P13_BOOT_PORT"
  "$P13_BOSSAC" -p "$P13_BOOT_PORT" -R -w -v -b output/hardware_integration/build/adaptive/zephyr.bin
)
p13_flash_adaptive
```

After the board re-enumerates, identify the **application** port afresh. If the existing BOSSA executable cannot run, use the established BOSSA recovery procedure in `PHYSICAL_INTEGRATION_STATUS.md`; do not flash with an unverified substitute. Set the verified application port once, then create a fresh session for each run:

```bash
find /dev -maxdepth 1 -name 'cu.usb*' -print
printf 'Paste the verified Nano APPLICATION port: '
read -r P13_PORT
export P13_PORT

p13_adaptive_run() (
  set -eu
  test -c "$P13_PORT"
  (cd output/hardware_integration/build/adaptive && shasum -a 256 -c SHA256SUMS)
  p13_run_dir=$(mktemp -d "$PWD/output/physical_runs/adaptive-v13.XXXXXX")
  printf 'Saving this attempt in: %s\n' "$p13_run_dir"
  shasum -a 256 output/hardware_integration/build/adaptive/zephyr.bin \
    output/hardware_integration/build/adaptive/.config > "$p13_run_dir/intended-firmware.sha256"
  printf '%s\n' "$P13_PORT" > "$p13_run_dir/application-port.txt"
  date -u > "$p13_run_dir/start-utc.txt"
  .conda/bin/python -u -m streaming_integration.run \
    --port "$P13_PORT" --policy V1.3 --seed 2026 "$@" \
    --expected-batches 5 --clip Y-8ju6V8B5Oc_40.000_50.000.wav \
    --trace "$p13_run_dir/trace.json" --wire-log "$p13_run_dir/wire.jsonl" \
    > "$p13_run_dir/console.log" 2>&1
  .conda/bin/python -m streaming_integration.verify_wire "$p13_run_dir/wire.jsonl" \
    --fixture output/hardware_integration/fixtures/adaptive/pcm_fixture.h \
    > "$p13_run_dir/wire_verification.json"
  printf 'Saved session: %s\n' "$p13_run_dir"
)
```

**Single-tap RESET before each command below** to start a fresh finite prerecorded session; do not double-tap for ordinary runs. Allow the command to complete before the next reset:

```bash
p13_adaptive_run
# Single-tap RESET again before the disabled comparison:
p13_adaptive_run --disable-refine
```

Expected demonstration evidence is five batches/25 frames; autonomous `selected_action=2` with legal selection/execution masks; one matching READ/PCM-END transaction; exact 4,096-sample PCM and feature references; unchanged checkpoint identity; chronological reports and actual timings. Inspect `trace.json` and preserve the full run even if no REFINE occurs. Save the flashing console output with the run archive as additional deployment provenance. This review does not claim those commands have been executed on hardware for the new fixture.

## Reproduction, preservation and remaining evaluation

The independent audit and rendering can be repeated into new directories without overwriting this evidence:

```bash
cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project
OMP_NUM_THREADS=1 .conda/bin/python -m physical_results.audit \
  --output output/physical_test_review/audit_repeat
MPLCONFIGDIR="$PWD/output/physical_test_review/matplotlib" \
  .conda/bin/python -m physical_results.summarize \
  --output output/physical_test_review/figures_repeat
```

The renderer uses the original audit snapshot by design, keeping this fourteen-attempt report fixed. `physical_results.prepare_demo` records the reproducible fixture-generation procedure and refuses to overwrite the existing header/output. To repeat a software smoke test, use a fresh trace path with `streaming_integration.run --wav output/physical_test_review/adaptive_demo/adaptive.wav --policy V1.3 --seed 2026 --expected-batches 5 --trace <new-path>`.

Before this work, hashes were recorded for 102 existing physical logs, build/provenance artifacts, helper scripts and the integration status report. The two helper scripts and status report have saved pre-edit copies. [preservation_after.json](ECE-M202A-Project/output/physical_test_review/preservation_after.json) records the final comparison and hashes of new evidence; all old physical runs and existing binaries are preserved. Original freeze manifests, models, experiment results and controller conclusions remain unchanged. New source/output files are untracked/ignored and must be included explicitly in the project handoff. Nothing was committed or pushed.

The frozen final quantitative evaluation plan is [FINAL_EVALUATION_PLAN.md](FINAL_EVALUATION_PLAN.md), with a separate [machine-readable plan](ECE-M202A-Project/output/physical_test_review/final_evaluation_plan.json). The old internal evaluation predates V1.3; the reserved public archive, manifest and extracted annotation file are still absent. Neither protected population was accessed here. Complete V1.3 REFINE-on/off quantitative comparisons and external results remain outstanding; tiny action-selected hardware fixtures do not replace them.

The physical completion milestone is the adaptive Nano demonstration plus reproducible finite-session operation. Live microphone/PDM input, indefinitely growing full-prefix BiGRU computation/history, continuous session segmentation and budget resets, and 32-bit sample/timestamp or request-ID rollover remain documented future work. They are not prerequisites for the agreed finite prerecorded final implementation.
