# Physical implementation handoff

December 5, 2026 · P13 / ECE M202A · Junchi Chen / Wei Zhang

**Controller model development is closed.** Implement the physical system around the frozen **V1.3 Round 1, seed 2026, full-training epoch-1** controller. Preserve its other two Round-1 seeds, original V1-2000, V6-3 and rule baselines. The selected controller and audio artifacts load successfully. The physical integration is not complete: the streaming CLI does not yet select V1.3, the documented firmware toolchain is missing locally, no current firmware binary is present, and sustained/microphone testing remains outstanding.

Read [FINAL_DESIGN_FREEZE.md](FINAL_DESIGN_FREEZE.md) for the authoritative model, observation, protocol, numerical settings and evidence limits. [FINAL_DESIGN_FREEZE.json](FINAL_DESIGN_FREEZE.json) is the machine-readable file/configuration freeze. Historical reports remain unchanged; do not treat their dated “next steps” as authorization to resume controller training.

**Repository map and ownership of responsibilities**

All commands below run from `ECE-M202A-Project`. The Git branch is `feasibility-checkpoint`, HEAD `1cf5eaecb47aed4e5705b3ee1d4396b6c5926417`. The parent directory holds the handoff and controller reports.

| Location | Responsibility / status |
|---|---|
| `docs/proposal.md`, `docs/architecture.md` | Original motivation and December device/host architecture; historical status text |
| `docs/nano_encoder_benchmark.md`, `docs/controller_usb_replay.md` | Physical timing evidence versus historical desktop policy comparisons |
| `firmware/app/src/pcm_ring.[ch]` | Platform-independent bounded PCM history, all-or-nothing reads, chunk expiry; reused by stream firmware |
| `firmware/app/src/main.c` | Synthetic ring self-test; not the complete audio application |
| `firmware/tflm_probe/src/main.cpp` | TFLM resolver, model identity, tensor arena and inference entry point |
| `firmware/tflm_probe/src/pcm_probe.cpp` | PCM→log-mel→rolling normalization→block-five compact inference; reference checks |
| `firmware/tflm_probe/src/pcm_replay.cpp` | Paced flash-PCM producer, ring locks, USB feature queue and chunked request server |
| `firmware/tflm_probe/src/model_ds_w0125_window2_block5.h` | Exact embedded final int8 model; do not use width-0.25 or single-frame headers |
| `firmware/run`, `firmware/Dockerfile`, `firmware/tflm_probe/{CMakeLists.txt,*.conf}` | Pinned course-based Docker/Zephyr build orchestration and variants |
| `models/distill/ds_w0125_window2/` | Tracked frozen compact weights, single-frame and block-five exports, quantization JSON and historical training config |
| `scripts/pretrained_sed.py` | Clean pinned official CNN+BiGRU loader and correct 2023 [0,1] feature normalization |
| `scripts/distill_cnn.py`, `scripts/export_tflite.py` | Historical compact architecture/training/export; imports define the float reference; do not retrain/re-export |
| `scripts/prepare_pcm_probe.py` | Generate a PCM/header fixture using frozen DSP and models; supports isolated `--output` |
| `receiver/pcm_usb_probe.py` | POSIX USB reader, exact binary packet/request handling, standalone device diagnostics |
| `receiver/usb_detect.py` | Original physical receiver, frozen BiGRU, hysteresis, rule-based adaptive and forced refinement smoke paths |
| `receiver/controller.py` | Original hand-written REPORT/LOOKAHEAD/REFINE policy; preserve |
| `receiver/replay_controller_eval.py` | Hardware-calibrated desktop encoding/replay foundation, not the old simulator |
| `receiver/score_usb_traces.py` | Original boundary/timely-boundary scoring contract |
| `learned_controller_v1/core.py`, `train.py` | Exact 61D observation/masks/environment; original MLP constructor and checkpoint loader |
| `learned_controller_v1_3/` | Final selected experiment; `common.Policy` provides masked single-network inference; training/generation modules are provenance, not physical startup commands |
| `learned_controller_v2/` through `learned_controller_v6/`, `learned_controller_v1_1/`, `learned_controller_v1_2/` | Preserved experiments; V2 backbone, V5/V6 utilities remain dependencies of current final/streaming adapter |
| `final_evaluation/core.py` | Frozen policy factory, supplementary event scorer and communication accounting; old protocol includes V1/V5/V6, not V1.3 |
| `streaming_integration/transport.py` | Single threaded binary reader, timestamps at packet receipt, queues, counters and prerecorded packet source |
| `streaming_integration/engine.py` | Actual-arrival scheduling, 61D assembly, resource masks, immutable reports, PCM replacement/error accounting |
| `streaming_integration/run.py` | Existing CLI: `REPORT`, `Fixed-WAIT`, `V1-2000`, `V6-3`, `forced-REFINE`; `--port` or `--wav` |
| `streaming_integration/tests.py`, `ring_test.c` | Hardware-free scheduler/transport fault checks and native test of unchanged ring code |
| `streaming_integration/{inspect_trace,verify_wire}.py` | Trace accounting/scoring and byte-for-byte feature/PCM fixture validation |
| `streaming_integration/build_fixture.sh` | Isolated short/long fixture firmware build; refuses an existing binary; does not flash |
| `controller_overlooked/`, `refinement_verification/` | Negative/exploratory batch/blend/acceptance experiments, excluded from final behavior |
| `public_controller_evaluation/` | Prepared old frozen public adapter; do not run or use public data during implementation |
| `output/controller_v1_3/round1/full/{2026,2027,2028}/` | Canonical selected full-training epoch-1 models and their logs/configurations |
| `output/hardware_integration/` | Prepared short/long fixture headers, earlier software tests and prerecorded real-model smoke traces |
| `results/distill/` | Tracked short hardware measurement JSONs; distinguish these from generated desktop experiment traces |
| `design_freeze/`, `output/final_design_freeze/` | New load-only verifier, manifest capture tool, dependency snapshots and checks from this freeze |
| `scripts/controller_sim.py`, `models/activity.py`, `models/boundary_refinement.py`, `data/*dataset.py` | Earlier token-bucket/custom-model experiments; not the frozen deployment path |

The original handoff assigned device replay/ring/link work primarily to Junchi and compact encoding/lookahead/refinement work to Wei, with interfaces and evaluation shared. This is historical ownership, not a new task assignment. Several README introductions predate implementation; the final freeze and actual code take precedence.

**What is implemented versus what is verified**

| Capability | Existing evidence | What it does not establish |
|---|---|---|
| Native ring behavior | Original native_sim self-test and native C tests: wraparound, future/expired intervals, chunk expiry | MCU throughput or capture quality |
| Nano compact DSP/inference | Physical 2.224 s /35,584-sample fixture; five batches, 25 vectors, all 3,200 int8 values match desktop; zero missed paced ticks | Long-stream reliability or microphone input |
| Narrow steady-state timing | Four measured steady-state blocks: frontend+CNN 280.059–280.609 ms per 320 ms; historical arena 62,660/81,920 bytes | Worst-case bound under arbitrary traffic/interrupts |
| Nano memory footprint | Paced fixture build: 295,516 bytes flash, 199,352 bytes static RAM | Footprint of the longer fixture or future mic build; stack high-water evidence |
| Ring/USB read | Physical 4,000-sample wraparound read matched; expected expired/future statuses | Every slow/partial transfer failure on hardware |
| Concurrent feature + PCM stream | Physical 4,000-sample RTT 83.208 ms, 8,344 protocol bytes; next host batch gap +61.704 ms in one paired control | Delay distribution, sustained load or broad deadlines |
| Full REFINE path | Physical 4,096 samples: 82.462 ms retrieval +22.959 ms host recomputation, 8,536 bytes; probabilities changed | Reliable accuracy improvement |
| Original physical policies | Immediate, fixed WAIT, forced REFINE, rule adaptive at 1,000/1,200 ms exercised on short fixture | Learned V1/V6/V1.3 behavior on Nano |
| Frozen audio/learned model files | Load/strict-state checks and artificial-input forward passes passed in this freeze | Real-input accuracy or physical latency |
| New streaming software | 17 tests passed again; native ring compiled with warnings as errors and passed | Physical USB or real CNN throughput in fault tests |
| Earlier full-model prerecorded smoke | Seven runs: REPORT, Fixed-WAIT, V1, forced REFINE, three V6 seeds; 145 frames/29 batches, no nominal misses; forced request 8,536 bytes | A physical test or calibrated performance comparison |
| Controller performance | V1.3 train/validation complete causal replay; older frozen family internal-test report | V1.3 internal-test/public generalization, microphone performance |

Evidence: [Nano benchmark](ECE-M202A-Project/docs/nano_encoder_benchmark.md), `results/distill/ds_w0125_window2_*{pcm,usb}*.json`, [old software result](ECE-M202A-Project/output/hardware_integration/software_tests.json), [real-model desktop smoke](ECE-M202A-Project/output/hardware_integration/real_model_smoke.json), [new load checks](ECE-M202A-Project/output/final_design_freeze/load_checks.json), [new software checks](ECE-M202A-Project/output/final_design_freeze/software_checks.json).

No physical Nano was detected during this freeze (`/dev/cu.usbmodem*` empty). No firmware build, flash, model training or controller performance experiment was run. Only load/forward sanity checks and synthetic software/native tests were executed.

**Environment and deployment resources**

The prepared environment is `.conda`, Python **3.11.18**, macOS arm64. Verified package versions: torch/torchaudio **2.11.0**, TensorFlow **2.18.1**, NumPy **1.26.4**, SciPy **1.17.1**, pandas **2.3.3**, soundfile **0.14.0**, librosa **0.11.0**, sed_eval **0.2.1**, matplotlib **3.11.2**. `pip check` passes. The physical USB reader uses standard POSIX `termios`, `fcntl`, `select` and `os`; it does not require pyserial. Windows is not a verified execution platform.

Reuse this environment locally:

```bash
cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
export MPLCONFIGDIR="$PWD/output/final_design_freeze/matplotlib"
.conda/bin/python -m pip check
.conda/bin/python design_freeze/verify.py \
  --manifest ../FINAL_DESIGN_FREEZE.json \
  --output output/final_design_freeze/team_load_check.json
```

Choose a new output filename on repeated verification; the verifier refuses overwriting prior results. It hashes listed files, loads all selected controllers/audio models and exercises artificial tensors only. It does not run recordings or train. It checks V1.3 epoch/seed/full-population identity, equal weights in epoch-1 aliases, legal masking, scalers and firmware/TFLite array equality.

For a **new teammate checkout only**, first transfer the ignored/untracked artifacts described below. An environment can then be reconstructed on matching macOS arm64 without touching the existing `.conda`:

```bash
conda create --yes --prefix ./.conda-physical \
  --file output/final_design_freeze/conda_explicit.txt
.conda-physical/bin/python -m pip install \
  -r output/final_design_freeze/requirements-lock.txt
.conda-physical/bin/python -m pip check
.conda-physical/bin/python design_freeze/verify.py \
  --manifest ../FINAL_DESIGN_FREEZE.json \
  --output output/final_design_freeze/new_environment_check.json
```

These fresh-install commands are documented, **not executed here**. The explicit Conda file is platform-specific. The raw `pip_freeze.txt` contains a packaging build-machine `file://` reference; the separate `requirements-lock.txt` replaces that entry with the installed `packaging==26.3`, leaving the original snapshot intact. On another platform, use the repository environment files as a starting point and verify outputs rather than claiming the arm64 lock transfers unchanged.

Required runtime assets are the chosen V1.3 `.pt`, compact block-five `.tflite` and quantization JSON, DCASE legacy checkpoint, clean pinned upstream model code, and receiver/controller source. For comparator support retain original V1, three V6 checkpoints, both V6 scalers and historical final protocol dependencies. The current streaming engine verifies **all** historical `frozen_inputs`, including V5 weights and split/provenance metadata, at startup even for REPORT. Do not delete these apparently unrelated dependencies or rewrite the old protocol in place.

The upstream model checkout currently has a local-directory Git origin, although its revision is correct and clean. Another team member needs its Git metadata as well as the source, because `load_detector` checks revision and cleanliness. If it is absent, create a separate checkout:

```bash
git clone https://github.com/DCASE-REPO/DESED_task.git cache/DESED_task
git -C cache/DESED_task checkout --detach c6bcb45b8b986ccde5c56bb86eefaf9d19b2320c
git -C cache/DESED_task status --porcelain
```

Run only when the destination is absent; reuse an existing clean matching checkout. The official audio checkpoint source is recorded in `docs/dcase2019_model_comparison.md`: Zenodo record 7759146, `dcase2023_task4_baseline.zip`, archive MD5 `65e89bb452e141267e41e5c849e05ac8`. The verified extracted checkpoint is already local. Copy it and validate the freeze SHA rather than downloading/retraining it again. No dataset is required for live inference; labeled **development** audio is required for prerecorded quality tests. Never substitute reserved public audio as a hardware fixture.

**Build and flashing commands — next implementation stage**

Required hardware: the matching Nano 33 BLE Sense revision, data-capable USB cable and host port, reset access and the prepared laptop. For live audio testing also identify the board's microphone/PDM hardware and Zephyr driver support. Speaker playback plus an independent capture/timing reference will be needed for meaningful end-to-end measurements. No radio is required by this USB design.

Required build dependencies: Xcode Command Line Tools/BOSSA on macOS; running OrbStack or Docker Desktop; pinned course Zephyr checkout and `m202a-zephyr:4.4.2` base image; `p13-firmware` image with CMSIS-NN/DSP and TFLM. Current machine has Conda 26.1.1, Apple clang 21.0.0 and Docker client 29.8.2. Access to the Docker daemon socket was denied in this sandbox, so daemon/images were **not verified**. The documented sibling course checkout and BOSSA path are absent. No `zephyr.bin` was found under current project outputs. This is a build-readiness gap, not evidence that historical hardware tests failed.

When the course checkout is missing, prepare it in a new sibling path, preserving existing sibling projects:

```bash
git clone https://github.com/UCLA-ECEM202A/software.git ../course-software
git -C ../course-software checkout --detach 83a3ac6ccf585b2b647d3d6c654b616de8c29cb8
export COURSE_ZEPHYR_DIR="$(cd ../course-software/zephyr && pwd)"
(cd "$COURSE_ZEPHYR_DIR" && ./zephyr setup && ./build-bossac-mac)
bash firmware/run setup
```

If already available elsewhere, set `COURSE_ZEPHYR_DIR` to that pinned checkout; do not clone over or reset an unrelated project. Setup may need network access from Mac Terminal. Save Docker image IDs and `west manifest --freeze` from the actual build environment with each future binary; image tags alone are not immutable toolchain identifiers. Those identities cannot be reconstructed from the current project's missing build products.

Existing **ignored but present** fixture headers:

- `output/hardware_integration/fixtures/short/pcm_fixture.h`: 35,584 PCM samples, 2.224 s, five batches.
- `output/hardware_integration/fixtures/long/pcm_fixture.h`: 112,384 samples, 7.024 s, twenty batches.

They contain PCM, saved Hamming/mel constants and expected quantized input/output arrays. Reuse them; do not regenerate or overwrite them for ordinary reproduction. Isolated builds:

```bash
bash streaming_integration/build_fixture.sh short
bash streaming_integration/build_fixture.sh long
```

The outputs are `output/hardware_integration/build/{short,long}/{zephyr.bin,.config}`. The helper uses `p13-controller-integration-build`, CMSIS-NN, block size 5, 80 KiB tensor arena, `P13_PACED_REPLAY`, `P13_PCM_USB`, `P13_PCM_STREAM`, and the CDC ACM snippet. It checks `CONFIG_FLASH_LOAD_OFFSET=0x10000`. It refuses to overwrite an existing exported binary. Keep its console build output, linker FLASH/RAM usage, `.config`, image/compiler/module identities and SHA-256 of the final binary. No such new build was performed in this task.

The older equivalent launcher is:

```bash
bash firmware/run probe-usb cmsis-nn 5 pcm ds_w0125_window2 stream
```

That launcher expects a different default fixture under `output/nano-probe/fixtures/ds_w0125_window2/`, which is absent locally. Prefer the isolated helper above. If a **new** development fixture is needed later, the generator supports an explicit destination, e.g. `--run ds_w0125_window2 --blocks 20 --output <new-fixture-directory>/pcm_fixture.h <development.wav>`; verify its model/DSP identity and build against that exact directory. Do not run training/export commands from the historical firmware README.

Flash only after a successful build and with the board connected. Close every serial monitor/receiver, double-tap RESET, identify the **bootloader** port, then:

```bash
ls /dev/cu.usbmodem*
export P13_BOOT_PORT=/dev/cu.usbmodem1101   # replace with the actual bootloader port
"$COURSE_ZEPHYR_DIR/bin/bossac" -p "$P13_BOOT_PORT" -R -w -v -b \
  output/hardware_integration/build/short/zephyr.bin
ls /dev/cu.usbmodem*
export P13_PORT=/dev/cu.usbmodem1101        # replace with the re-enumerated application port
```

The example port is not a detected device. Do not simultaneously open `screen` and the Python receiver. The application sends/awaits the expected startup handshake; reset between prerecorded runs and connect promptly. A previously captured trace is never evidence that the currently flashed image matches the freeze: record its hash and verify packet payloads.

**Receiver commands available now**

These commands use the current unmodified software. They are next-stage operational examples, not evidence of new execution. Use a fresh trace directory per run. For the short firmware, expect five batches; for long, expect twenty.

```bash
mkdir -p output/physical_runs/run001
.conda/bin/python -u -m streaming_integration.run --port "$P13_PORT" \
  --policy REPORT --expected-batches 5 \
  --clip YzY_7jujh3t4_300.000_310.000.wav \
  --trace output/physical_runs/run001/report.json \
  --wire-log output/physical_runs/run001/report_wire.jsonl
```

After resetting the Nano, repeat with fresh filenames and the following policy arguments:

| Purpose | Arguments |
|---|---|
| Fixed next-batch comparison | `--policy Fixed-WAIT` |
| Original learned V1 | `--policy V1-2000` |
| Frozen temporal refinement comparator | `--policy V6-3 --seed 2026` (also 2027/2028, unchanged thresholds) |
| Exercise retrieval regardless of learned choice | `--policy forced-REFINE --force-frame 0` |

Forced REFINE selects the first legal frame at/after the requested index; it is a diagnostic, not the research controller. Current `V1-2000` uses its normal three-action mask and happened to make no requests in archived evaluations. The CLI does **not** currently provide a strict REFINE-off switch. Do not call it guaranteed no-retrieval on arbitrary live data. Guarded/uncertainty policies are implemented in the frozen policy factory but are not exposed by this streaming CLI either.

**There is no valid `--policy V1.3` command yet.** Adding that selectable frozen model, all three seeds, strict no-REFINE comparator controls and hash identities is priority 1 below. Do not substitute V1 weights, edit the old eleven-policy protocol, or imply that a loader-only check completed this integration.

Existing prerecorded-audio support uses the same receiver scheduler and real frozen models:

```bash
mkdir -p output/physical_runs/desktop001
.conda/bin/python -u -m streaming_integration.run \
  --wav data/raw/dcase2019_validation_youtube/wav/YzY_7jujh3t4_300.000_310.000.wav \
  --policy V1-2000 --expected-batches 29 \
  --trace output/physical_runs/desktop001/v1.json
```

This command models packet delivery and measures host computation; it is not a physical or calibrated benchmark run. The fixed example is the existing development hardware-fixture recording; do not switch to a protected evaluation file. The controller never receives `--expected-batches` as an input; it is checked only after completion.

Inspect and verify captured hardware traces:

```bash
.conda/bin/python -m streaming_integration.inspect_trace \
  output/physical_runs/run001/report.json \
  --annotations data/raw/dcase2019_validation_youtube/validation.tsv
.conda/bin/python -m streaming_integration.verify_wire \
  output/physical_runs/run001/report_wire.jsonl \
  --fixture output/hardware_integration/fixtures/short/pcm_fixture.h
```

The inspector reports both stream-marker-relative and conservative board-aligned timing, original boundary scores, supplementary event counts and measured host costs. The verifier checks feature ordering/values (existing ±1 LSB acceptance tolerance; historical short run matched exactly), exact PCM bytes, request completion and budget. Keep failed traces and wire logs too; a failed run is not omitted from reliability reporting.

**Software-only checks and current results**

```bash
.conda/bin/python -m unittest streaming_integration.tests -v
clang -Wall -Wextra -Werror -std=c11 -Ifirmware/app/src \
  streaming_integration/ring_test.c firmware/app/src/pcm_ring.c \
  -o /tmp/p13_ring_check
/tmp/p13_ring_check
```

During this freeze the binary/log destination was the new `output/final_design_freeze/`, preserving previous outputs. All **17 tests passed**, and the native ring check passed. The tests include binary/interleaved packet parsing, delayed arrivals, WAIT satisfied during selection, expired PCM, one request/byte accounting, failed and incomplete chunks, dropped batches, late/stalled WAIT, threaded transport failure and causal feature invisibility. The 200-packet/1,000-frame synthetic sustained case uses a fake audio model; it is a state-machine test, not evidence of throughput. Use the unittest invocation rather than a module entry point that rewrites the older saved test summary.

Model verification passed **15 check groups**, covering three selected V1.3 models, original V1, preserved historical protocol, six V5/V6 models, two scalers, float compact/large-CNN/BiGRU execution, and TFLite/firmware array equality. TensorFlow's existing LiteRT migration warning did not prevent execution. Do not change interpreter or re-export weights merely to remove that warning.

**Prioritized implementation and acceptance plan**

1. **Make the frozen system transferable.** Deliver the manifest-listed untracked code, ignored runtime files, upstream checkout and both parent handoffs to the team. Verify hashes in a second checkout and run load/software checks. Archive current outputs before any integration work; keep the original V1 and all historical reports intact. No new model fit is needed.
2. **Add the V1.3 receiver adapter in a separate change.** Load only `online` from the three canonical R1/full/e1 checkpoints into the original 61→128→128→3 network. Expose primary seed 2026 and retain the other seeds; use unchanged masked argmax without margins. Extend a new physical configuration manifest rather than mutate `output/final_evaluation/protocol.json`. Expose explicit REFINE-off, guarded and uncertainty modes for comparisons. Keep one network at V1.3 deployment, with no hidden V1 fallback except defined REPORT safety behavior.
3. **Prove scheduler/input/action parity without hardware.** On allowed development fixtures and recorded packet schedules, compare each assembled 61-vector, mask, chosen action, crop, ordered report and charged byte against the frozen decision semantics. Include arrivals during selection/REFINE, post-refinement prefixes, EOF, late states and failed PCM. Verify the intended physical timing/availability differences explicitly. Do not replace actual times with the simulator schedule to obtain matching results.
4. **Restore the build environment and reproduce the short Nano fixture.** Save toolchain and binary identities, flash, validate 25 features and any requested PCM byte for byte. Run REPORT and forced REFINE first, then fixed WAIT, original V1, V6-3 and V1.3. Do not require the learned policy to retrieve on a particular short clip; forced mode tests the transport separately.
5. **Run repeated longer prerecorded streams.** The prepared 7.024 s fixture is the next step, not sustained proof. Repeat each frozen mode with identical audio and fresh session state, log arrivals/reporting/compute and request effects. Report every missed tick, gap, request failure and deadline miss. Establish distributions rather than treating one 62 ms contention observation as a bound.
6. **Implement continuous acquisition and test sustained operation.** Add the board-appropriate microphone/PDM path feeding the same PCM/ring/DSP contract. Replace fixture-only termination/reference checks deliberately, retaining prerecorded support. Define session boundaries, budget reset and clock/counter behavior explicitly before evaluating streams beyond recording-sized sessions. Any bounded-prefix/memory optimization must preserve frozen detector outputs or be reported as a changed system, not silently substituted.
7. **Measure physical accuracy, delay and communication under a sealed protocol.** Use fixed development fixtures for debugging, keep frozen thresholds/weights, and count compact plus PCM traffic. Preserve the 2,000 ms deadline and report the 850/1,400 ms summary limits, on/off comparisons, failure rate and compute overhead. A separately authorized final evaluation may later use the frozen V1.3 seeds; no internal-test/public tuning belongs in integration.

**Hardware checklist and completion criteria**

| Check | Record / pass condition | Hardware required? |
|---|---|---|
| Artifact identity | Git + working files, selected checkpoint/scaler/int8/header hashes; board model banner; exact flashed binary hash | Only flashed identity needs Nano |
| Startup/coverage | Correct start/end markers; five or twenty complete batches; sample indices begin 4096 and advance 5120 per packet | Yes for physical evidence |
| Feature correctness | Correct scale/zero point, 640 bytes/packet, expected int8 values; no unreported dropped/reordered batches | Yes |
| PCM correctness | Correct frame/crop alignment, 4096 little-endian samples, 16 chunks, complete matching ID/offsets, exact source bytes | Yes |
| Ring failure paths | Expired, future, overwrite during transfer, truncated/late responses; failed attempt charged, no invalid replacement/retry | Yes to establish real behavior; synthetic cases pass |
| Sustained capture/inference | Missed producer ticks, ready/receive gaps, backlog, queue high-water, stack/RAM, no silent samples/batch loss | Yes |
| True frame reporting delay | Audio sample-end time to committed report, clock alignment uncertainty, mean/p95/max, every >2000 ms report | Yes |
| Event reporting | Immutable chronological hysteresis transitions, separate reference-boundary timeliness and frame deadlines | Yes with labeled playback/capture |
| Traffic | FEAT payload/headers/control and READ/DATA/END bytes; failed requests; ≤9000 optional bytes/session; keep startup counters separate | Yes |
| Compute | Controller observation/selection, prefix BiGRU, crop CNN, frontend/inference; CPU load/jitter; no double-charged simulated costs | Yes for physical host/device behavior |
| Policy ablation | Same recordings/weights: REFINE on versus explicitly off; forced mode labeled diagnostic | Yes for final demonstration |
| Resilience | Disconnect/reset, malformed packets, queue overflow, stalls and clock rollover fail visibly; no falsely successful trace | Yes |

Use a known paced sample clock first. The host stream marker is only an approximate audio origin; board `ready_ms`, captured-sample counts and host monotonic timestamps allow conservative checks but do not prove absolute one-way latency. For live mic, measure/record a defensible synchronization offset and uncertainty. Zero simulated late frames cannot substitute for that measurement.

**Technical risks and unfinished behavior**

- **Device timing margin is narrow.** The historical narrow model leaves roughly 39 ms per 320 ms block; concurrent USB interrupts, microphone DMA and logging can consume it. Firmware's three-packet queue can fill. Existing code fails the stream instead of implementing a recoverable dropped-batch policy; preserve and log that behavior until deliberately addressed.
- **Clock and PCM uncertainty.** The host estimates expiry from last captured-sample metadata and elapsed time with a 100 ms cushion; it cannot know actual future capture/transport stalls. Request success must be checked at execution and at every chunk. The 125 ms REFINE reserve is a heuristic, not a worst-case bound.
- **Full-prefix inference grows with session length.** Every new prefix reruns a bidirectional network. Caching only a few historical probability prefixes helps V6 memory, but compact history and head computation remain unbounded. Truncation or recurrent-state substitution changes this frozen model and needs explicit equivalence analysis, not silent optimization.
- **Session semantics are unresolved for indefinite audio.** Current budgets, hysteresis/DSP reset, EOF and experiments are per recording/session. Do not assume a replenishing budget or reset every ten seconds without documenting its effects. The ring has 64-bit internal indexing, but the wire server/capture counters use 32-bit values; host request IDs use frame+1 and REFINE is guarded beyond 65,535. Long-run rollover requires an explicit protocol strategy.
- **Refinement is not always useful.** Chunk-local teacher normalization, short context and compact/large feature differences can harm predictions. No partial blending, verifier or batch-selection rule is in the selected design. Preserve alpha=1 and report unfavorable examples.
- **Simulator and actual scheduler differ intentionally.** Desktop calibrated arrivals/contention are deterministic, finite recordings stop capture, and EOF timing is approximated. Live processing uses received packets and wall time, conservatively extrapolates continuous capture, and has transport failures. The prerecorded packet helper does not reproduce the calibrated contention model. None of these timings should be mixed without labeling the mechanism.
- **Protocol identity is incomplete on wire.** The device advertises a model name, not a cryptographic digest/versioned DSP schema. Source/model/binary hashes and fixture equivalence must establish identity externally; a future protocol extension should preserve this frozen payload/scoring contract.
- **Fresh-machine dependencies are incomplete in Git.** A local clean tracked tree is not a deployable release. Docker images/course checkout and an actual firmware binary are also not part of the present clone. The current sandbox could not inspect Docker daemon contents.
- **Generalization is unconfirmed.** Validation was repeatedly reused; V1.3 intervals include zero and its original evidence screen failed. Earlier internal test does not include V1.3. Physical demonstration, internal-test inference and reserved-public confirmation are separate claims.

**Transfer, preservation and freeze verification**

The manifest classifies each file as tracked, untracked, ignored or outside the repository. Essential **untracked** packages include every `learned_controller_*`, `final_evaluation`, `streaming_integration`, and supporting experiment scripts. Essential **ignored** artifacts include selected checkpoints/configs/protocols, V6 scalers, the official DCASE checkpoint, pinned upstream checkout, prepared environment and fixture headers. The reports and this handoff are **outside Git** in the parent directory. Other team members cannot obtain these from the current commit alone.

Keep all three R1 canonical checkpoints and epoch-1 aliases, original V1 and comparator assets. Training experience buffers/caches/logs are important research provenance but are not needed to run live inference; keep them archived, not loaded into the receiver. The manifest inventories the selected/evidence dependency set, not every large saved experience shard. No prior archive is deleted or rewritten.

A transfer should retain the directory layout, include the clean upstream Git checkout, the manifest and both new reports, then run `design_freeze/verify.py --manifest ...` in the destination. Environment prefixes should be reconstructed from saved locks rather than blindly relocating absolute Conda paths. Follow dataset licensing/provenance and keep evaluation corpora outside a deployment bundle. Do not add all `output/` or raw audio to Git merely to work around ignored files.

The historical final/public protocol remains tied to the earlier V6-primary evaluation. This new manifest records the user's V1.3-primary decision without rewriting that history. Future evaluation needs a separate sealed configuration listing all three R1 seeds, REFINE-off comparisons and unchanged comparators before opening new results. Public access remains reserved and was not performed here.

New files from this task are the two parent handoffs, `FINAL_DESIGN_FREEZE.json`, isolated `design_freeze` verification/capture tools and `output/final_design_freeze` evidence. No existing firmware, receiver behavior, DSP, controller weights, experiment reports or checkpoints were edited. Nothing was committed or pushed.
