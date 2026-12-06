# Physical integration status

December 5, 2026 · frozen V1.3 Round 1 · controller development remains closed

> **Current final scope and hardware evidence, December 5:** the project now concludes with **finite prerecorded replay on the physical Nano**. Live microphone acquisition and indefinite operation are future work. [PHYSICAL_TEST_RESULTS.md](PHYSICAL_TEST_RESULTS.md) supersedes the historical readiness statements below: both short and long firmware binaries exist, and the saved physical logs contain **13 successful sessions and one preserved no-data startup failure**. The independent audit matched all feature bytes, both forced PCM transfers, all 850 frame observations/detector outputs and 375 learned-controller decisions. V1.3 meets the proposed latency limits on both original fixtures, but has not yet autonomously requested PCM on the board. The new `adaptive` validation fixture produces legal V1.3 REFINE in software; its physical build/demo is pending. Exact commands, current binary hashes and evidence limitations are in that report. [FINAL_EVALUATION_PLAN.md](FINAL_EVALUATION_PLAN.md) records the remaining frozen quantitative work, including public resources and V1.3 on/off comparisons. The original freeze and experimental conclusions are preserved.

The sections below retain the initial integration and subsequent build-recovery history. In particular, their earlier statements about missing course sources, an unbuilt long fixture, no physical tests, and live capture as the next milestone **are historical, not the current status**. The pinned host checkout is now available and successful builds/runs were supplied subsequently; this review itself did not flash or run a board. Docker access from the sandbox remains blocked, so the additional fixture must be built in normal Mac Terminal using the already installed image.

> **Terminal-build follow-up:** the short firmware has compiled successfully and its exported binary is verified (299,712 bytes; FLASH 31.54%, RAM 78.12%). Only its provenance export failed. Section 8 records the first repair; **Section 9 contains the current selective-workspace fallback** after `--active-only` also encountered an uncloned project. Earlier build-blocked statements document the initial integration session, not the latest short-build status.

**The Mac receiver now executes the selected V1.3 controller, and hardware-free verification passes. Firmware compilation, flashing and physical Nano testing remain blocked.** The sandbox cannot access OrbStack's Docker socket, the located host course installation lacks the required pinned common source, and no Nano USB serial port was detected. No physical testing is claimed.

The primary policy remains Round 1, seed 2026, full-training epoch 1. Seeds 2027/2028, original V1, V6-3 and the rule comparators are retained. No model was trained or exported; no reward, threshold, network, DSP, firmware source or historical experimental conclusion was changed. No internal-test or reserved-public recording was opened. No commit or push was made.

## 1. Preservation and identities

Before edits, the original manifest SHA-256 was verified:

`739b53376cbeea9b911a223608511e4f36eb6aa4c6737c28784feec4c602a2a6`

All **325 original artifact hashes matched**. The original `FINAL_DESIGN_FREEZE.{md,json,sha256}` and `PHYSICAL_IMPLEMENTATION_HANDOFF.md` remain unchanged. The Git revision remains `1cf5eaecb47aed4e5705b3ee1d4396b6c5926417`, branch `feasibility-checkpoint`. Tracked files remain unchanged; the integration package was already untracked, so Git HEAD alone does not identify this executable system.

The verified recovery archive is [frozen_recovery.tar.gz](ECE-M202A-Project/output/physical_integration/frozen_recovery.tar.gz), **34,478,486 bytes**, SHA-256:

`eb744e042036fc77d232396671b38ac6d17bf22c4678d347d9af0f54684b864d`

Its 569 files include all manifest-listed sources/models/configurations/reports, both fixture headers, environment lock files, and the clean DCASE upstream checkout with self-contained Git objects. Every archived member was checked against its source. A separate temporary checkout was then restored from the archive: all 325 original hashes and all 15 model-load check groups passed again. [recovery_check.json](ECE-M202A-Project/output/physical_integration/recovery_check.json) and `recovery_load_checks.json` record that successful recovery. Large datasets, inference caches, experience buffers and the installed Conda tree were not duplicated. [preservation.json](ECE-M202A-Project/output/physical_integration/preservation.json) records the pre-change Git status and verification.

The integration has a separate [integration_manifest.json](ECE-M202A-Project/output/physical_integration/integration_manifest.json) and SHA-256 sidecar. It records current file identities, original-to-integrated hashes, the unchanged original manifest identity and blockers. [integration_changes.patch](ECE-M202A-Project/output/physical_integration/integration_changes.patch) preserves the exact changes to four existing files. **321 of the 325 original artifacts remain byte-identical; the four authorized changes are listed below.** The archive retains all four original versions. Running the old whole-tree freeze check directly on the integrated tree should report those source differences; do not rewrite its manifest to suppress them.

### Changed and added files

Paths are relative to `ECE-M202A-Project`.

| File | Integration change |
|---|---|
| `streaming_integration/engine.py` | Select frozen V1.3/original V1; REFINE-off mask; capture selection/execution masks, raw scores and timing; retain failed decisions; count failed/partial request bytes; record clock origin and host queue delay |
| `streaming_integration/run.py` | Expose V1.3/all seeds, guarded/uncertainty comparators and `--disable-refine`; verify frozen audio artifacts before opening the stream |
| `streaming_integration/transport.py` | Meter actual POSIX reads and partial READ writes; retain incomplete-response byte accounting; cancel/join the reader before closing a session; same binary protocol and actual-arrival scheduler |
| `streaming_integration/build_fixture.sh` | Same firmware flags; additionally export ELF/map, DTS/CMake configuration, Zephyr/compiler/module revisions and binary checksums |
| `streaming_integration/policies.py` (new) | Manifest-bound inference-only loading of the single frozen `online` network; original masked argmax |
| `streaming_integration/test_frozen.py` (new) | Fifteen focused integration/parity/failure tests |
| `streaming_integration/fixture_smoke.py` (new) | Real-model checks using only the existing development fixture headers; separate traces/wire logs; no protected corpus access |
| `streaming_integration/terminal_build.sh` (new) | Normal-Mac-Terminal build procedure using the existing base image and a verified pinned course checkout |
| `streaming_integration/audit_integration.py` (new) | Verify archive/original preservation and seal/check separate integration identities |
| `streaming_integration/README.md` (new) | Entry points and evidence boundaries |

All previous controller implementations, checkpoint files, experiment outputs/reports, `receiver/`, `final_evaluation/`, audio model code and firmware source are preserved. New evidence is under `output/physical_integration/`. These ignored outputs and untracked sources must be transferred explicitly to teammates; a Git clone alone is insufficient.

## 2. Executable system and frozen semantics

```mermaid
flowchart LR
    A[Nano prerecorded PCM] --> B[32,000-sample ring]
    B --> C[Frozen DSP and compact int8 CNN]
    C --> D[USB: five 128D features per packet]
    D --> E[Mac binary reader and timestamped queue]
    E --> F[Frozen full-prefix BiGRU and sigmoid head]
    F --> G[61D observation and V1.3 masked argmax]
    G -->|REPORT| H[Chronological immutable event commits]
    G -->|WAIT| E
    G -->|REFINE| I[4096-sample READ request]
    I --> B
    B --> J[Mac large CNN, one feature replacement]
    J --> F
```

The controller runs exclusively on the Mac. The primary canonical checkpoint is:

`output/controller_v1_3/round1/full/2026/best_constrained.pt`

SHA-256: `d8f0624ae62f6079e4a318aae37bbf342844a6dd59ba6d015f18ee4e67c4929f`.

The adapter verifies the original manifest's identity, looks up the checkpoint hash in it, checks the selected seed/epoch/network metadata, and strictly loads `online` into the original **61→128→128→3** network. CPU float32, ReLU hidden layers, evaluation mode, 24,835 parameters; one deployed controller network. No fitted scaler, score margin, softmax selection, gate or V1 fallback is introduced for V1.3. Equal legal scores retain **REPORT, WAIT, REFINE** tie order.

The exact original `Environment.observation` assembly is reused. All 61 entries/scales are documented in [FINAL_DESIGN_FREEZE.md](FINAL_DESIGN_FREEZE.md). It uses the currently received prefix, committed hysteresis state and current elapsed/resource estimates. V1.3 does not receive raw feature history, labels, future packets, remaining recording duration or branch outcomes. V6-3 retains its original causal history/scalers/validation thresholds through the unchanged policy factory.

| Contract | Preserved value |
|---|---|
| Reporting deadline / optional PCM budget | 2,000 ms /9,000 application-protocol bytes per session |
| Request | Current frame's aligned 4,096-sample PCM crop; one attempted request maximum |
| Refinement | Existing crop normalization/large CNN; alpha=1 replacement of exactly one feature; full-prefix BiGRU recomputation |
| WAIT legality | Slack ≥335 ms, EOF not observed |
| REFINE legality | Slack ≥125 ms, crop conservatively available, remaining budget ≥9,000 and exact request cost; no previous attempt; representable request ID |
| Detection | Existing ten-class sigmoid/hysteresis, on ≥0.5 and off <0.3; no new EOF report |
| Reporting | Each selected action finalizes the earliest unreported frame; no changes to earlier committed reports |

`--disable-refine` masks REFINE for both V1 and V1.3 (also supported for other modes). It does not change the loaded network or force a different optional action. The usual physical legality recheck occurs after controller computation and draining newly received packets. An expired selected action falls back to REPORT, with the selected action, rechecked mask and executed action all retained in the trace.

Live USB uses monotonic time and timestamps packets after complete parsing. The observations' clock is the existing conservative maximum of host elapsed time and the latest board-ready clock advanced by actual host time. The next-arrival field is a **causal estimate from the last received packet**, never a future packet's timestamp. WAIT is satisfied by a new packet that arrives during selection. Feature packets interleaved with PCM are processed while retrieving. Actual CNN/head/controller computation consumes actual wall time; desktop compute allowances are not added to it.

The finite prerecorded transport still simulates packet arrival/PCM delivery and advances its virtual clock by measured compute. It is intentionally distinct from both hardware and the calibrated controller-research replay, including its different contention treatment. Do not use its latency numbers to revise controller conclusions.

READ, PCM DATA and PCM END charges include failures. A partial command write is charged even when transmission then fails. Raw received-byte counters and incomplete-PCM counters survive parser/transport errors; bytes with unclassifiable broken headers are separately exposed. Complete queued PCM packets are included even if a later transport error prevents the engine consuming them. An unsuccessful/incomplete transfer cannot install a replacement or retry. USB link-layer framing is outside application-byte accounting.

## 3. Software verification completed

| Check | Result / evidence |
|---|---|
| Original sealed load verification | **15 groups passed**, including all V1.3 seeds, comparator assets, both CNN paths, BiGRU, int8 invocation and embedded-array identity; [prechange_load_checks.json](ECE-M202A-Project/output/physical_integration/prechange_load_checks.json) |
| Package consistency | `pip check` passed in the existing `.conda`; no environment installation/recreation |
| Existing receiver integration tests | All **17 passed** |
| New focused integration tests | All **15 passed**; combined [software_tests_sealed.log](ECE-M202A-Project/output/physical_integration/software_tests_sealed.log) contains 32 successful tests |
| Existing repository tests | All **14 passed**; synthetic inputs, including existing random-model gradient sanity checks, with no fitting or saved-weight modification |
| Native PCM ring | Compiled using Apple clang 21.0.0 with `-Wall -Wextra -Werror`; wraparound, availability, chunk expiry and completion passed |
| Build-helper syntax | `bash -n` passed; this does not establish successful Docker/Zephyr compilation |
| Real-model fixture runs | **32/32 passed**: 16 policy/seed/mode combinations on each short and long fixture |
| Controller parity on real-model fixture states | **1,000 states**, exact raw-score and selected-action equality with the original inference implementation at identical observation/mask |
| Independent entry-point checks | `run --wav` V1.3 short, V1.3 REFINE-off long and forced-REFINE short passed; separate CLI logs/traces |

The new tests also compare scores/actions/determinism over **400 synthetic observation/mask cases**, including original V1 and all three V1.3 seeds; verify original V1.3 inference parity; reject changed checkpoint bytes; and check tie order. The observation test independently assembles every field and compares the original environment at matched causal resources. It checks first/last batch positions, hysteresis flags, EOF and post-request budget/masks. This is equivalent-state parity, not a claim that simulated and physical schedules are identical.

Transport/scheduler tests cover actual arrival shifts, packets arriving during selection and PCM retrieval, REPORT/WAIT/REFINE execution, deadline rechecks, expired/overwritten PCM, partial writes, truncated/incomplete replies, failed-request charges, one attempt, dropped batches, missing/failed EOF, transport failure and unchanged committed events. Perturbing private unreceived features/PCM cannot change the current observation or action. The existing 200-packet/1,000-frame test uses fake audio models and is not sustained-throughput evidence.

### Real-model development fixtures

The existing fixture headers come from `YzY_7jujh3t4_300.000_310.000.wav`, confirmed in the **validation** partition. The smoke suite reads these headers, not the corpus waveform or annotations, writes isolated temporary fixture WAVs under its new output directory, and runs the frozen TFLite frontend/compact encoder, real BiGRU, controller and—when requested—large CNN. Both reconstructed compact outputs match the header references **exactly (0 LSB maximum error)**. The existing ±1 LSB wire acceptance tolerance remains unchanged.

| Fixture | PCM samples /duration | Received batches /frames | Primary V1.3 actions | Forced-REFINE path |
|---|---|---|---|---|
| Short | 35,584 /2.224 s | 5 /25 | 23 REPORT, 2 WAIT, 0 REFINE | 1 request; 8,536 protocol bytes; exact 4,096 PCM samples |
| Long | 112,384 /7.024 s | 20 /100 | 85 REPORT, 15 WAIT, 0 REFINE | 1 request; 8,536 protocol bytes; exact 4,096 PCM samples |

All three V1.3 seeds had those action counts on these fixtures; REFINE-off runs sent zero PCM. The frozen learned policy was **not forced to retrieve**. The uncertainty comparator exercised an additional adaptive retrieval path. Every simulated wire log passed ordering, int8-reference, request/PCM-content and budget verification. No nominal or conservative frame deadline miss occurred in these software fixture runs.

For orientation only, the primary simulated short/long mean frame delays were approximately **788/805 ms**, p95 **1,070/956 ms**. Immediate REPORT was approximately 699 ms mean; fixed WAIT approximately 955/1,003 ms. These include measured Mac compute but **synthetic arrivals**, and are neither new accuracy experiments nor physical latency results. No F1 or statistical superiority claim is made from these short fixtures. Full per-mode results: [fixture_smoke/summary.json](ECE-M202A-Project/output/physical_integration/fixture_smoke/summary.json).

## 4. OrbStack, course source and firmware build status

The existing `.conda` environment was reused. No OrbStack, Docker, course base image, Python environment or audio dependency was reinstalled.

| Resource | Observed status |
|---|---|
| Docker context | `orbstack` |
| `m202a-zephyr:4.4.2` | User-confirmed local linux/arm64 image, approximately 6.75 GB, `ZEPHYR_BASE=/opt/workspace/zephyr`; daemon inspection could not independently verify image ID or contents |
| Docker images /inspect /container west | Denied at `unix:///Users/weizz/.orbstack/run/docker.sock` |
| Sandbox approval | Escalated command approval is unavailable in this session; normal Mac Terminal is required for these commands |
| Existing host course folder | `/Users/weizz/UCLA/2026_Fall/M202/m202a-zephyr`: standalone earlier distribution, no Git metadata, no `common/arduino_bootloader_touch.c` |
| Required course commit | `83a3ac6ccf585b2b647d3d6c654b616de8c29cb8`; identity cannot be established for that standalone folder |
| Other course material found | `M202/HW/programming3/A3-Part2`; preserved as coursework, not substituted for the pinned project common source |
| Existing BOSSA | `.../HW/programming3/A3-Part2/bin/bossac`, Mach-O arm64; version invocation did not complete successfully (exit 137); usability/version not established |
| Missing-source fetch probe | `git ls-remote` failed: `Could not resolve host: github.com` |
| Short /long build attempts | Both stopped with `Course common source missing`; no firmware compiler ran |
| New firmware binaries /hashes /FLASH/RAM | **Unavailable**, not zero; no image flashed |

Evidence is in [environment_probe.json](ECE-M202A-Project/output/physical_integration/environment_probe.json), [build_readiness.json](ECE-M202A-Project/output/physical_integration/build_readiness.json), and both `build_*_attempt.log` files. The missing common source and Docker access are independent blockers. The existing course directories were not reset, modified or reinstalled. `COURSE_ZEPHYR_DIR` cannot truthfully be set to a verified ready checkout yet; the commands below set it after obtaining/checking the required source.

The historical 295,516-byte FLASH /199,352-byte static-RAM figure belongs to a previous short fixture build. It is **not** a measurement of a build produced here. New image IDs, Zephyr/compiler versions, dependency revisions, warnings and memory totals must come from the Terminal build logs. The helpers now preserve those outputs; unexecuted build export steps remain subject to actual toolchain verification.

### Normal Mac Terminal: unblock and build

Run from the project root. First inspect the already installed image; **do not run the old course `./zephyr setup`**:

```bash
cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project
docker context show
docker images
docker image inspect m202a-zephyr:4.4.2
docker run --rm m202a-zephyr:4.4.2 west --version
```

If you have another complete course Git checkout, use its `zephyr` directory and verify the revision. Otherwise the following creates a **new, separate** checkout; it never resets an existing directory:

```bash
export P13_COURSE_CHECKOUT="$PWD/../course-software-83a3ac6"
if [ ! -e "$P13_COURSE_CHECKOUT" ]; then
  git clone https://github.com/UCLA-ECEM202A/software.git "$P13_COURSE_CHECKOUT"
  git -C "$P13_COURSE_CHECKOUT" checkout --detach 83a3ac6ccf585b2b647d3d6c654b616de8c29cb8
fi
git -C "$P13_COURSE_CHECKOUT" rev-parse HEAD
git -C "$P13_COURSE_CHECKOUT" status --porcelain
export COURSE_ZEPHYR_DIR="$P13_COURSE_CHECKOUT/zephyr"
test -f "$COURSE_ZEPHYR_DIR/common/arduino_bootloader_touch.c"
bash streaming_integration/terminal_build.sh
```

The helper refuses the wrong commit or tracked course changes. It checks the local arm64 base, invokes existing `bash firmware/run setup` to build the **project extension only**, then runs exactly:

```bash
bash streaming_integration/build_fixture.sh short
bash streaming_integration/build_fixture.sh long
```

Do not rerun these immediately after a successful helper run: each refuses an existing exported binary. Preserve successful/failed build evidence before any deliberate rebuild. New module downloads may be needed for the project extension; they do not reinstall the base image.

Expected outputs are `output/hardware_integration/build/{short,long}/zephyr.bin`, `.config`, `zephyr.elf`, `zephyr.map`, `zephyr.dts`, `CMakeCache.txt`, `SHA256SUMS`, compiler/Zephyr/west version files and frozen module revisions. A timestamped `output/physical_integration/terminal-build-*` directory holds image IDs, source identities and complete build logs with FLASH/RAM summaries and warnings. This adds provenance exports without changing model, arena, DSP, protocol or compiler configuration flags.

## 5. Physical operation guide — not yet executed

**No Nano was used in this work.** The following sequence remains required. Keep the computer on external power if convenient and use a data-capable USB cable. Confirm the board is the intended Nano 33 BLE Sense/nRF52840; do not flash a different board or a port selected merely because its name looks familiar.

1. Finish the Terminal build above. Confirm the short fixture binary and configuration before connecting/flashing:

   ```bash
   (cd output/hardware_integration/build/short && shasum -a 256 -c SHA256SUMS)
   grep -x 'CONFIG_FLASH_LOAD_OFFSET=0x10000' output/hardware_integration/build/short/.config
   grep -x 'CONFIG_TENSORFLOW_LITE_MICRO_CMSIS_NN_KERNELS=y' output/hardware_integration/build/short/.config
   ```

2. Connect the Nano. Inspect USB identity and ports; unplug/replug to distinguish it if multiple devices exist. Close serial monitors. Double-tap the board's RESET button to enter its bootloader, then enumerate again:

   ```bash
   system_profiler SPUSBDataType
   find /dev -maxdepth 1 -name 'cu.usb*' -print
   ```

3. Establish a working BOSSA utility. Try the existing course executable in normal Terminal; no port is opened by this version check:

   ```bash
   export P13_BOSSAC=/Users/weizz/UCLA/2026_Fall/M202/HW/programming3/A3-Part2/bin/bossac
   "$P13_BOSSAC" --version
   ```

   If it cannot run, build BOSSA in the **new pinned checkout**, preserving the existing coursework executable:

   ```bash
   (cd "$COURSE_ZEPHYR_DIR" && bash ./build-bossac-mac)
   export P13_BOSSAC="$COURSE_ZEPHYR_DIR/bin/bossac"
   "$P13_BOSSAC" --version
   ```

4. Enter the actual verified bootloader port. The following intentionally contains no guessed serial device. Flash only after confirming the board and binary above; BOSSA verifies the write, and the Arduino bootloader handles the application offset:

   ```bash
   printf 'Paste the verified Nano BOOTLOADER port: '
   read -r P13_BOOT_PORT
   test -c "$P13_BOOT_PORT"
   "$P13_BOSSAC" -p "$P13_BOOT_PORT" -R -w -v -b output/hardware_integration/build/short/zephyr.bin
   find /dev -maxdepth 1 -name 'cu.usb*' -print
   printf 'Paste the re-enumerated Nano APPLICATION port: '
   read -r P13_PORT
   export P13_PORT
   test -c "$P13_PORT"
   ```

5. Use a fresh session/trace for every policy. **Single-tap RESET before each receiver run**; do not double-tap into the bootloader for ordinary replay. The program loads models before opening USB/DTR; do not leave another serial monitor connected. This function creates a unique directory and verifies the actual received features/PCM against the flashed fixture after each successful run:

   ```bash
   p13_run() {
     fixture="$1"; policy="$2"; shift 2
     case "$fixture" in short) batches=5 ;; long) batches=20 ;; *) return 2 ;; esac
     mkdir -p output/physical_runs
     run_dir=$(mktemp -d "$PWD/output/physical_runs/${fixture}-${policy}.XXXXXX")
     shasum -a 256 "output/hardware_integration/build/$fixture/zephyr.bin" \
       "output/hardware_integration/build/$fixture/.config" > "$run_dir/intended-firmware.sha256"
     printf '%s\n' "$P13_PORT" > "$run_dir/application-port.txt"
     .conda/bin/python -u -m streaming_integration.run --port "$P13_PORT" \
       --policy "$policy" --expected-batches "$batches" --seed 2026 "$@" \
       --clip YzY_7jujh3t4_300.000_310.000.wav \
       --trace "$run_dir/trace.json" --wire-log "$run_dir/wire.jsonl" \
       > "$run_dir/console.log" 2>&1 || { cat "$run_dir/console.log"; return 1; }
     .conda/bin/python -m streaming_integration.verify_wire "$run_dir/wire.jsonl" \
       --fixture "output/hardware_integration/fixtures/$fixture/pcm_fixture.h" \
       > "$run_dir/wire_verification.json" || return 1
     cat "$run_dir/console.log" "$run_dir/wire_verification.json"
     printf 'Saved run: %s\n' "$run_dir"
   }
   ```

   Run these **one at a time**, resetting the Nano between commands:

   ```bash
   p13_run short REPORT
   p13_run short forced-REFINE
   p13_run short Fixed-WAIT
   p13_run short V1-2000
   p13_run short V1.3
   p13_run short V1.3 --disable-refine
   ```

   Additional frozen comparisons: `p13_run short V1-2000 --disable-refine`, `p13_run short V6-3`, `p13_run short Guarded-no-PCM`, `p13_run short Uncertainty-REFINE`. Retained V1.3/V6 seeds use `--seed 2027` or `--seed 2028` after the policy; the final argparse occurrence selects that seed. Do not require a particular learned action on a short fixture.

6. After all short checks pass, verify `build/long/SHA256SUMS`, double-tap RESET, identify the bootloader port again, and flash the **long** binary with the same verified BOSSA procedure. Re-enumerate the application port. Repeat `p13_run long ...` for the same sequence, with several independent sessions per mode. Each long run must deliver 20 batches/100 frames. Keep failed runs as well as successful ones.

   ```bash
   (cd output/hardware_integration/build/long && shasum -a 256 -c SHA256SUMS)
   # Double-tap RESET and verify the Nano identity/bootloader port again first.
   find /dev -maxdepth 1 -name 'cu.usb*' -print
   printf 'Paste the verified Nano BOOTLOADER port: '
   read -r P13_BOOT_PORT
   test -c "$P13_BOOT_PORT"
   "$P13_BOSSAC" -p "$P13_BOOT_PORT" -R -w -v -b output/hardware_integration/build/long/zephyr.bin
   find /dev -maxdepth 1 -name 'cu.usb*' -print
   printf 'Paste the re-enumerated Nano APPLICATION port: '
   read -r P13_PORT
   export P13_PORT
   # Single RESET before each run; execute these individually.
   p13_run long REPORT
   p13_run long forced-REFINE
   p13_run long Fixed-WAIT
   p13_run long V1-2000
   p13_run long V1.3
   p13_run long V1.3 --disable-refine
   ```

### What each hardware run must establish

| Item | Evidence / interpretation |
|---|---|
| Startup/termination | Matching model banner, ordered stream start and PASS; expected batch count; fail visibly on missing/FAIL EOF |
| Features | First sample 4,096, increment 5,120 per batch; all 640-byte packets; frozen-reference int8 comparison |
| Retrieval | Exactly 4,096 requested PCM samples, correct ID/offset/bytes, successful END; count every failed/partial request; ≤9,000 optional bytes |
| Timing | Feature `ready_ms` gaps versus actual host receive gaps; host queue delay; report sample-end delays; mean/p95/max and all >2,000 ms frames |
| Controller | Exact observation, raw three scores for V1/V1.3, selection mask/action, execution mask/action and any safety fallback |
| Computation | Per-prefix head time, crop-CNN time, request RTT, host recomputation time and controller observation/selection time |
| Queue/capture | Host queue high-water and processing delays; no dropped/out-of-order feature batches; verify firmware PASS |
| Clock | Trace stream-origin monotonic timestamp, board-ready metadata and arrival-minus-ready offsets; retain timing uncertainty |
| Communication | Compact payload/header traffic plus READ/DATA/END, start/end, raw received totals and any unclassified failed-header bytes |
| Events | Chronological commits, unchanged earlier frames/events after later context/refinement; REFINE-off comparison |

The frozen stream does **not** transmit numeric MCU queue high-water, individual missed-producer-tick counts, per-block CNN profiling or a firmware cryptographic digest. A PASS from the verified firmware implies its final missed-tick check was zero; a FAIL cannot reveal the numeric count. These fields are explicitly unavailable in the trace rather than fabricated. Host queue depth is not device queue depth. Detailed failing-run MCU telemetry would require a separately authorized instrumentation change or a compatible debug channel; none was added here.

Host receipt of `PCM STREAM` is an approximate audio origin. Board-ready/host offsets include startup, USB and scheduling uncertainty; packet timestamps are at complete parse, not an independent physical arrival sensor. Consequently nominal and conservative reporting delays are both recorded, but neither proves a worst-case absolute bound. Establish clock alignment/uncertainty on the actual board before presenting physical deadline guarantees.

## 6. Reproduce completed software stages

From the project root, reuse the existing environment:

```bash
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
export MPLCONFIGDIR="$PWD/output/physical_integration/matplotlib"
.conda/bin/python -m pip check
.conda/bin/python -m unittest streaming_integration.tests streaming_integration.test_frozen -v
.conda/bin/python -m unittest discover -s tests -p 'test_*.py' -v
clang -Wall -Wextra -Werror -std=c11 -Ifirmware/app/src \
  streaming_integration/ring_test.c firmware/app/src/pcm_ring.c -o /tmp/p13_ring_recheck
/tmp/p13_ring_recheck
bash -n streaming_integration/build_fixture.sh streaming_integration/terminal_build.sh
.conda/bin/python -m streaming_integration.audit_integration \
  --verify output/physical_integration/integration_manifest.json
.conda/bin/python -m streaming_integration.fixture_smoke \
  --output output/physical_integration/fixture_recheck_new
```

Choose a new smoke-output name on each run; previous results are never overwritten. The final audit checks the separate current-source manifest while preserving original freeze identities.

The three completed CLI checks can be reproduced with new trace paths:

```bash
.conda/bin/python -m streaming_integration.run \
  --wav output/physical_integration/fixture_smoke/short.wav --policy V1.3 \
  --expected-batches 5 --trace output/physical_integration/recheck-v13.json
.conda/bin/python -m streaming_integration.run \
  --wav output/physical_integration/fixture_smoke/long.wav --policy V1.3 --disable-refine \
  --expected-batches 20 --trace output/physical_integration/recheck-v13-off.json
.conda/bin/python -m streaming_integration.run \
  --wav output/physical_integration/fixture_smoke/short.wav --policy forced-REFINE \
  --expected-batches 5 --trace output/physical_integration/recheck-forced.json
```

To recover the original pre-integration system, create a **new directory**, copy the original Git revision there and overlay the archive. Do not extract over the current integration:

```bash
P13_RECOVERY=$(mktemp -d /tmp/p13-frozen.XXXXXX)
git clone --no-hardlinks "$PWD" "$P13_RECOVERY/ECE-M202A-Project"
git -C "$P13_RECOVERY/ECE-M202A-Project" checkout --detach 1cf5eaecb47aed4e5705b3ee1d4396b6c5926417
tar -xzf output/physical_integration/frozen_recovery.tar.gz -C "$P13_RECOVERY"
(cd "$P13_RECOVERY" && shasum -a 256 -c FINAL_DESIGN_FREEZE.sha256)
"$PWD/.conda/bin/python" "$P13_RECOVERY/ECE-M202A-Project/design_freeze/verify.py" \
  --manifest "$P13_RECOVERY/FINAL_DESIGN_FREEZE.json" \
  --output "$P13_RECOVERY/recovered_load_check.json"
```

The environment is reused by absolute interpreter path in that local recovery example. A different machine needs the saved locks and the deployment files; the Conda installation itself is not in the archive. The original pre-change verification command and result are retained in `prechange_load_checks.{json,log}`.

## 7. Remaining milestones and limits

1. Complete the pinned-source and Docker Terminal steps; retain both build logs, image IDs, hashes and actual FLASH/RAM totals. Confirm BOSSA works.
2. Connect the board, verify its identity and bootloader port, and complete the short physical sequence before long tests. No V1.3 physical result exists yet.
3. Repeat longer prerecorded runs to measure host/device backlog, timing uncertainty, request failures and sustained throughput. Seven seconds and synthetic 1,000-frame tests do not establish continuous operation.
4. Only after prerecorded physical operation passes, implement the board-specific live microphone/PDM source feeding the unchanged PCM/DSP contract. Identify Sense board revision and driver/pin support first. Do not silently substitute a different audio frontend.

Unresolved **long-session behavior** is intentionally preserved: every arrival/refinement reruns the full-prefix bidirectional GRU; compact history and computation grow without bound. A bounded window or carried-state substitution changes detector outputs and is not implemented. Recording/session boundaries, hysteresis/DSP reset and the 9,000-byte budget reset need an explicit continuous-operation contract; there is no automatic replenishment. Request IDs use frame+1 and optional retrieval is disabled above 65,535; wire capture/sample counters are 32-bit while the ring's internal written index is 64-bit. Timestamp/counter rollover and resynchronization remain unresolved. Current batch loss/transport failure aborts visibly rather than silently skipping missing context.

Device timing reserves are heuristic calibration values, not hardware bounds. The earlier approximately 280 ms processing per 320 ms block leaves limited margin; live capture, USB contention and logging need physical measurement. Additional failure/queue telemetry is restricted by the frozen protocol. Startup model names do not authenticate device weights; verified binary hashes and feature/PCM fixture equivalence must establish deployment identity externally.

The original V1.3 statistical limitations and recommendation remain intact: the user selected Round 1 to demonstrate unified adaptive collaborative inference, not because statistically significant superiority was established. These integration checks add execution/correctness evidence only. They do not tune the controller, extend its evaluation population or alter any prior research conclusion.

## 8. Completed short build: provenance export recovery

The normal Terminal run in `output/physical_integration/terminal-build-20261205-115539/short.log` reached **[609/609]**, linked the firmware, and reported **299,712 B FLASH /928 KB (31.54%)** and **204,776 B RAM /256 KB (78.12%)**. `west manifest --freeze` then failed because the project's intentional `manifest.project-filter` is set. This is a metadata-export failure, not a compiler failure.

The host course checkout now exists at `../course-software-83a3ac6/zephyr`; its Git revision matches `83a3ac6ccf585b2b647d3d6c654b616de8c29cb8`. Saved Terminal image inspection records identify:

- Base image: `sha256:afcd08a60b3b7d0fa62d688ca35da217772ec3e7b47555a105ccee9a776bf162`, linux/arm64.
- Project image used to compile: `sha256:09ba74d0f58117703fd75e1e3fdf8db2f2a971abd2d06537f5ded8b7b6ab81f5`, linux/arm64.
- Exported west version: v1.5.0. The saved compiler path is `/root/zephyr-sdk-1.0.1/gnu/arm-zephyr-eabi/bin/arm-zephyr-eabi-gcc`; compiler version export still needs the container command to finish.

The existing short build artifacts—`zephyr.bin`, `zephyr.elf`, `zephyr.map`, `zephyr.dts`, `.config`, `CMakeCache.txt`, `west-version.txt` and the failed empty `west-manifest.yml`—are preserved byte for byte. The verified binary SHA-256 is:

`19149979adebae172442c24383992f3e6ebb745458d5507fe1320bc9e02856b6`

Host-generated `output/hardware_integration/build/short/SHA256SUMS` now verifies the binary, ELF and configuration. The binary needs no recompilation. The long fixture has not yet been compiled.

The shared container export helper `streaming_integration/export_provenance.sh` uses **`west manifest --freeze --active-only`**, retaining the project filter. Fresh builds call this helper. `resume_fixture_export.sh` runs it separately against the **read-only already exported artifacts**, without mounting the shared build volume, invoking `west build`, rebuilding images, or touching firmware sources. Recovered metadata goes into a new `build/short/provenance-resume.*` directory; even the failed empty manifest remains intact. The helper records the exact container image and checksums and refuses conflicting root checksum files.

Run these exact commands in normal Mac Terminal to finish short-build metadata and then compile/export the remaining long fixture, using the same existing image:

```bash
cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project
export COURSE_ZEPHYR_DIR="$PWD/../course-software-83a3ac6/zephyr"
export P13_FIRMWARE_IMAGE=sha256:09ba74d0f58117703fd75e1e3fdf8db2f2a971abd2d06537f5ded8b7b6ab81f5
bash streaming_integration/resume_fixture_export.sh short && \
  bash streaming_integration/build_fixture.sh long
```

Do not rerun `terminal_build.sh` for this recovery: it starts from image setup and the short build, which correctly refuses the existing binary. No environment reinstallation is needed. The commands above do not flash a board.

Shell syntax checks and all three host artifact checksums pass. The short-build overwrite guard was also verified. Actual container execution of the repaired export remains blocked in this sandbox by Docker socket permissions; it must run in normal Terminal. The new `output/physical_integration/provenance_export_fix/` record preserves the earlier scripts/report, pre/post artifact hashes, checks and this follow-up's source changes. Original design and earlier integration manifests are not overwritten; their historical source hashes intentionally predate this build-script repair.

## 9. Selectively cloned workspace: optional manifest, mandatory build checks

The first recovery encountered `RuntimeError: cannot freeze; project acpica is uncloned`. `--active-only` respects the active filter but does not imply every active project was cloned. The course image intentionally contains a subset. Installing ACPICA or changing filters is unnecessary for this nRF52840 firmware.

Both `resume_fixture_export.sh` and `build_fixture.sh` now use the hardened shared `export_provenance.sh` plus `dependency_provenance.py`. They retain the existing binary/ELF/map/DTS/cache availability, flash-offset, CMSIS-NN and frozen-model checks. SHA-256 files are produced and verified **before** optional metadata. Required source availability and compiler executable checks remain mandatory. The long builder also verifies exported checksums on the Mac and runs the inspected image ID with `--pull=never`.

The required-source check resolves paths from `west list --all` **without requesting `{sha}`**, with the known course paths as fallback. It checks Zephyr and all eight configured external modules: TFLite Micro, CMSIS, CMSIS 6, CMSIS-DSP, CMSIS-NN, Nordic HAL, Picolibc and Segger. The existing configuration enables those eight modules, and the completed build proves its required inputs were available at compilation. The build log places TFLite Micro at `/opt/workspace/optional/modules/lib/tflite-micro`; the checker accommodates that path. Current in-container presence verification runs during the Terminal command below; it could not be executed through this sandbox's denied Docker socket.

Manifest export is now optional. Its exact command, return code, output and error are retained. When it fails:

- No successful `west-manifest.yml` is claimed; output is retained as `west-manifest.failed.yml` with the error in `west-manifest.stderr.txt` and `manifest-export-command.json`.
- `installed-dependencies.json` and `dependency-revisions.txt` record each installed checkout's **actual Git HEAD**, declared revision, path and tracked modification status. Git is queried only for existing source directories, with optional index locking disabled.
- `uncloned-projects.json` explicitly lists absent checkouts and present source copies without a readable Git checkout. They remain uninstalled. Installed repositories outside the current manifest are also inventoried.
- `provenance-status.json` and `PROVENANCE_STATUS.txt` identify partial provenance and explain why the installed-revision inventory is not equivalent to a complete West manifest freeze.
- If metadata enumeration itself fails, direct `zephyr/west.yml` declarations are used, with an explicit warning that imported manifests may be incomplete. Unexpected optional-export errors are retained in `export.stderr.txt` and `OPTIONAL_EXPORT_FAILURE.txt`, without invalidating otherwise successful mandatory checks.

No West update, filter mutation, Git checkout/fetch, environment installation or firmware-source modification is performed. Existing short build files and both earlier failed manifest exports are preserved. Each recovery writes another fresh `provenance-resume.*` directory. The short binary remains SHA-256 `19149979adebae172442c24383992f3e6ebb745458d5507fe1320bc9e02856b6`.

Run in normal Mac Terminal:

```bash
cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project
export COURSE_ZEPHYR_DIR="$PWD/../course-software-83a3ac6/zephyr"
export P13_FIRMWARE_IMAGE=sha256:09ba74d0f58117703fd75e1e3fdf8db2f2a971abd2d06537f5ded8b7b6ab81f5
bash streaming_integration/resume_fixture_export.sh short && \
  bash streaming_integration/build_fixture.sh long
```

A warning about an incomplete West manifest is expected for this image; the command should continue after recording the fallback. Missing **required** sources, a bad configuration, a checksum failure or actual compilation failure still stops execution. Neither command flashes hardware or rebuilds the short firmware.

Verification: shell syntax and existing short binary/ELF/config checksums pass. Five focused tests execute the real export shell/Python code in a temporary workspace with a simulated West CLI and read-only real Git revision queries. They cover the exact uncloned-ACPICA failure, successful freeze, failed West listing with labeled YAML fallback, missing required module, and invalid firmware configuration. All pass; original test artifacts are unchanged. These tests do not claim an actual Docker export has run. Reproduce with `.conda/bin/python -m unittest streaming_integration.test_provenance -v`.

Evidence and pre-change backups are preserved under `output/physical_integration/selective_workspace_fix/`. Previous design, integration and first-repair manifests remain unchanged; this follow-up has its own repair record.
