# Deadline-Aware Collaborative Audio Inference

[Project website](https://jackyyyqwq.github.io/ECE-M202A-Project/) · [Architecture](docs/architecture.md) · [Proposal](docs/proposal.md) · [Run and reproduce](#run-and-reproduce) · [References](docs/references.md) · [Midterm slides](docs/slides/midterm.pdf) · [Final slides](docs/slides/final.pdf) · [Team contributions](CONTRIBUTIONS.md)

**P13 · UCLA ECE M202A / CS M213A · Fall 2026 · Junchi Chen and Wei Zhang**

Low-power environmental sound monitoring needs to identify when sounds start
and stop while limiting how much audio the sensor transmits. Our prototype uses
an Arduino Nano 33 BLE Sense to replay prerecorded audio and send compact INT8
CNN features to a Mac. The Mac runs a frozen BiGRU detector and chooses
**REPORT**, **WAIT**, or **REFINE**. REFINE retrieves a short buffered audio
segment for re-encoding on the Mac. On 138 internal recordings replayed on the
Mac, the controller improved timely boundary F1 over immediate reporting.
Enabling PCM retrieval provided no aggregate F1 gain over the same controller
with retrieval disabled.

**Prototype limits.** The smaller CNN fits the Nano's compute budget but reduces
detection accuracy. In the encoder validation, the deployed width-0.125 model
scored 0.317 micro event F1 versus 0.361 for the width-0.25 model. The board runs
paced prerecorded replay. Live microphone acquisition and continuous sensing
remain unimplemented. [Encoder benchmark](docs/nano_encoder_benchmark.md).

## Architecture

```text
Nano: prerecorded 16 kHz PCM → log-mel + causal normalization → compact INT8 CNN
      ↘ 32,000-sample PCM ring         ↓ five 128D features / 320 ms over USB or BLE
Mac:                         frozen BiGRU → event detector → V1.3 controller
      PCM request ← REFINE ←──────────┘           ├─ REPORT: commit in order
      large CNN → replace one feature → recompute └─ WAIT: await received context
```

The deployed controller is **V1.3 Round 1, seed 2026**.
It uses a **61→128→128→3 MLP** with frozen scaling and masks unavailable actions.
The per-frame deadline is **2,000 ms**. One optional **4,096-sample / 256 ms**
PCM request must fit the **9,000-byte session cap**. The receiver uses actual packet
arrival and elapsed time. It commits reports in order and keeps them unchanged.
[Final design and identities](docs/reports/FINAL_DESIGN_FREEZE.md).

## Final results

[Watch the recorded Nano hardware demo on the project website](https://jackyyyqwq.github.io/ECE-M202A-Project/#recorded-demo) or [open the MP4](results/artifacts/p13-hardware-demo.mp4).

**Physical Nano–Mac replay:** 15 completed runs and one preserved no-data failure.
On the adaptive development fixture, V1.3 autonomously selected one REFINE request
(**8,536 protocol bytes**); its disabled comparison selected none. Both wire audits
found zero INT8 errors, and all 4,096 retrieved PCM samples matched. Enabled mean/p95
delay was **861.06/1,080.73 ms**, with no 2,000 ms deadline misses. Its mean exceeded
the proposed 850 ms reference limit. This demonstrates adaptive execution, not an
accuracy gain. [Physical results](docs/reports/PHYSICAL_TEST_RESULTS_FINAL.md).

**Internal test split:** hardware-calibrated desktop replay on 138 recordings
from the DESED development corpus. The controller split uses 639 recordings for
training and 137 for validation. [Data split](data/README.md#controller-data-split) ·
[Internal replay instructions](results/README.md#reproduce-the-internal-test-table).

| Policy | Timely boundary F1 | Mean / p95 delay | PCM requests |
|---|---:|---:|---:|
| Immediate REPORT | 38.404% | 700.42 / 828.00 ms | 0 |
| Original V1-2000 | 39.839% | 790.41 / 1,020.00 ms | 0 |
| **V1.3 R1, seed 2026** | **40.287%** | **821.99 / 1,081.70 ms** | **65** |
| Same V1.3, REFINE disabled | 40.306% | 803.37 / 1,084.00 ms | 0 |

V1.3 minus V1: **+0.448 percentage points, paired 95% CI [−0.245, +1.179]**.
REFINE on minus off: **−0.019 points [−0.483, +0.473]**. Neither establishes
statistically significant superiority or aggregate refinement benefit. All three
frozen fine-tuning seeds and comparators are retained in the
[full evaluation](docs/reports/Controller_V1_3_Final_Internal_Evaluation.md) and
[comparison CSV](results/internal/comparison.csv). The original recommendation to
retain V1 remains in the [V1.3 research report](docs/reports/Controller_V1_3_Results.md).

## Repository structure

| Directory | Contents |
|---|---|
| `configs/` | Frozen protocols, splits, calibration, environment and relocation/artifact manifests |
| [`data/`](data/README.md) | Dataset sources, access to original experiment files, credits and data helpers |
| `docs/` | Original proposal, final design, reproduction guide and essential reports |
| `firmware/` | Final Nano Zephyr/DSP/TFLM/PCM source |
| `models/` | Final compact CNN and exact frozen controller checkpoints |
| `receiver/` | Mac streaming receiver, V1/V1.3 implementations and required comparator utilities |
| `results/` | Final internal/physical summaries, figures and verification evidence |
| `scripts/` | Deployment, firmware build, evaluation, training reference and packaging entrypoints |
| `tests/` | Receiver, model/scoring, native-ring and relocation checks |

## Project milestones

| Stage | What was tested | Evidence |
|---|---|---|
| Feasibility | Sound-event detection and boundary refinement | [Initial prototype](docs/feasibility.md) |
| Reference model | Pretrained detector accuracy and bounded lookahead | [Detector comparison](docs/dcase2019_model_comparison.md) · [Lookahead sweep](docs/lookahead_sweep.md) |
| MCU encoder | Distillation, rolling normalization, quantization and Nano timing | [Encoder study](docs/distillation_refine.md) · [Nano benchmarks](docs/nano_encoder_benchmark.md) |
| Early controller | REPORT, WAIT and selective PCM retrieval on development recordings | [Controller simulation](docs/controller.md) · [USB-calibrated replay](docs/controller_usb_replay.md) |
| Final controller | Frozen V1.3, physical runs and internal evaluation | [Physical measurements](docs/reports/PHYSICAL_TEST_RESULTS_FINAL.md) · [Internal comparison](docs/reports/Controller_V1_3_Final_Internal_Evaluation.md) |
| Additional board pilot | Paired REPORT and V1.3 on longer excerpts after one flash | [Pilot results](docs/reports/Batch_replay_pilot.md) · [Batch firmware and runner](firmware/batch/README.md) |

The final model and protocol identities live in `configs/`. The frozen evaluator
imports older comparators from `receiver/controllers/_compat/`. Historical student
weights, benchmarks and scripts retain their checkpoint paths for reproduction.

## Run and reproduce

For expected runtimes, disk use and verification without a board, see the
[reproduction notes](docs/REPRODUCE.md). The desktop controller runs on CPU.

| What you want to do | Read in this order |
|---|---|
| Check the code on a Mac | [Step 1](#1-set-up-the-mac) |
| Verify the shipped models and simulate a USB session | [Steps 1–3](#1-set-up-the-mac) |
| Run a recording on a Nano over USB or BLE | [Steps 1–2](#1-set-up-the-mac), then [Steps 4–5](#4-build-and-flash-the-nano) |
| Inspect results without a Nano | [Saved results](results/README.md) |
| Evaluate the released controller on public recordings | [Step 7](#7-reproduce-the-reported-results) |

### 1. Set up the Mac

The tested host is an Apple Silicon Mac running macOS 27.2.1 and Python 3.11.18.
Install Git and Apple Command Line Tools (`xcode-select --install` if needed),
then install and initialize [Conda for macOS arm64](https://docs.conda.io/projects/conda/en/latest/user-guide/install/macos.html).
From a new Terminal window, install the recorded Conda and Python packages:

```bash
git clone https://github.com/JackyyyQwQ/ECE-M202A-Project.git
cd ECE-M202A-Project
conda create --yes --prefix ./.conda --file configs/environment/conda-explicit-macos-arm64.txt
conda activate "$PWD/.conda"
python -m pip install -r requirements.txt "setuptools==81.0.0"
python -m pip check
python scripts/project.py check
```

If you already have the checkout and environment, change into the repository
and start at `conda activate`. Run all commands below from the repository root.
`check` runs 22 host tests. It needs no board, audio collection or external models.
`environment.yml` also describes the environment using a Python 3.11 solver
constraint. The explicit package list above is specific to macOS arm64.
The pip step installs the tested setuptools version used by the legacy scoring
dependency (`dcase_util` imports `pkg_resources`).

### 2. Install the frozen model and fixture assets

Git already contains our compact CNN and V1/V1.3 controller weights. Set up
the official DCASE 2023 checkpoint and DESED source once on a fresh checkout:

```bash
mkdir -p models/external/dcase2023
git clone https://github.com/DCASE-REPO/DESED_task.git models/external/DESED_task
git -C models/external/DESED_task checkout c6bcb45b8b986ccde5c56bb86eefaf9d19b2320c
curl --fail --location \
  https://zenodo.org/records/7759146/files/dcase2023_task4_baseline.zip \
  --output models/external/dcase2023/baseline.zip
unzip -j models/external/dcase2023/baseline.zip \
  'ckpt/legacy_epoch=176-step=20886.ckpt' -d models/external/dcase2023
printf '%s  %s\n' \
  '16a7f4cef26265ce68623bc275a0dac0cdac1d0aa72c1ace4d89ff6c4d5fc4ce' \
  'models/external/dcase2023/legacy_epoch=176-step=20886.ckpt' | shasum -a 256 -c -
python scripts/project.py verify
```

The checksum command should print `OK`. The model check should print `PASS`
with 280 action and score checks. The model archive is the
[official DCASE release](https://zenodo.org/records/7759146).

### 3. Run a desktop smoke test

After model verification, generate three seconds of silent PCM and run the
actual encoder, BiGRU and V1.3 receiver with simulated packet delivery:

```bash
smoke_dir=$(mktemp -d "${TMPDIR:-/tmp}/p13-desktop-smoke.XXXXXX")
python - "$smoke_dir/silence.wav" <<'PY'
import sys
import wave

with wave.open(sys.argv[1], "wb") as wav:
    wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
    wav.writeframes(bytes(3 * 16000 * 2))
PY
python scripts/project.py receive --wav "$smoke_dir/silence.wav" \
  --policy V1.3 --seed 2026 --trace "$smoke_dir/trace.json"
printf 'Trace: %s\n' "$smoke_dir/trace.json"
```

Expect `"status": "pass"`, 7 batches and 35 frames. The JSON records controller
decisions and event reports. This checks execution without a dataset or Nano.
To replay a recording, supply its WAV path and choose a fresh trace filename.

### 4. Build and flash the Nano

We used the Arduino Nano 33 BLE Sense provided by the course (nRF52840).
The firmware target is `arduino_nano_33_ble/nrf52840/sense`. Connect the Nano
directly to the Mac with a data-capable USB cable for power, flashing and
fixture upload. Start Docker Desktop
or OrbStack. The [pinned course checkout](https://github.com/UCLA-ECEM202A/software/tree/83a3ac6ccf585b2b647d3d6c654b616de8c29cb8/zephyr)
provides the base image recipe and macOS BOSSA build script.
Skip the build and flash if your Nano already has the dual-link batch firmware.

1. In a fresh setup, clone the course software next to this repository. If
   you have a matching checkout, skip the first two commands and set
   `COURSE_ZEPHYR_DIR` to its absolute `zephyr` path. Run the image commands
   after `docker info` succeeds. They reuse existing images and BOSSA.

   ```bash
   git clone https://github.com/UCLA-ECEM202A/software.git ../p13-course-software
   git -C ../p13-course-software checkout --detach 83a3ac6ccf585b2b647d3d6c654b616de8c29cb8
   export COURSE_ZEPHYR_DIR="$(cd ../p13-course-software/zephyr && pwd)"
   git -C "$COURSE_ZEPHYR_DIR" rev-parse HEAD
   docker info
   docker image inspect m202a-zephyr:4.4.2 >/dev/null 2>&1 || "$COURSE_ZEPHYR_DIR/zephyr" setup
   docker image inspect p13-firmware >/dev/null 2>&1 || bash firmware/run setup
   test -x "$COURSE_ZEPHYR_DIR/bin/bossac" || "$COURSE_ZEPHYR_DIR/build-bossac-mac"
   ```

   The recorded fixture builds used Zephyr 4.4.2, west 1.5.0 and
   arm-zephyr-eabi GCC 14.3.0 (Zephyr SDK 1.0.1). If the course repository
   requires a login, request access to this revision from the course staff.

2. Generate the frontend table input using a public recording, then build the
   USB/BLE image. The build extracts only the Hamming window and mel filters
   from this header. Audio is uploaded at runtime.

   ```bash
   python scripts/project.py fetch-public
   python scripts/prepare_pcm_probe.py --run ds_w0125_window2 \
     --upstream models/external/DESED_task \
     --checkpoint models/external/dcase2023/legacy_epoch=176-step=20886.ckpt \
     --output output/nano-probe/public-setup/pcm_fixture.h \
     data/raw/dcase2019_public_eval/wav/-0H7vrzA80U_4_14.wav
   python scripts/project.py build-batch output/nano-probe/public-setup/pcm_fixture.h ble
   ```

   The output is `output/batch-ble/zephyr.bin`. A clean build may take several minutes.

3. Close serial monitors and double-tap RESET. Run `ls /dev/cu.usbmodem*` to
   identify the bootloader port. Replace the example value with that port:

   ```bash
   boot_port=/dev/cu.usbmodemBOOT
   "$COURSE_ZEPHYR_DIR/bin/bossac" -p "$boot_port" -R -w -v -b output/batch-ble/zephyr.bin
   ls /dev/cu.usbmodem*
   ```

   After BOSSA reports `Verify successful`, note the re-enumerated application
   port for the next step. One flash is enough to switch recordings or links.
   The [batch firmware notes](firmware/batch/README.md) cover the USB-only build
   and the upload protocol.

### 5. Run one recording from Terminal

Skip the fetch command if you already extracted the recordings in Step 4.
In the example below, replace
`/dev/cu.usbmodem101` if your application port differs:

```bash
python scripts/project.py fetch-public
public=data/raw/dcase2019_public_eval
nano_port=/dev/cu.usbmodem101

python scripts/project.py run-batch --port "$nano_port" --link usb \
  --annotations "$public/public.tsv" --out output/cli-usb-01 \
  "$public/wav/-0H7vrzA80U_4_14.wav"
```

The Nano replays the first **9.584 s** twice, once with REPORT and once with
V1.3. Allow about 20 seconds for timed playback, plus model loading, audio
upload and connection setup. A cold start can take several minutes.
Open `output/cli-usb-01/paired.json` for scores, delay, PCM bytes and action
counts. The per-policy traces include event onset and offset timestamps.
Both runs must pass the packet audit to enter the paired score.

For BLE, run `python -m pip install bleak==3.1.0` in the project environment,
allow macOS Bluetooth access, and rerun with `--link ble --out output/cli-ble-01`.
Keep the USB cable connected for power, fixture upload and reset. The measured
feature packets, PCM requests and PCM responses then travel over BLE.

### 6. Open the optional browser demo

```bash
python scripts/project.py demo --serial-port /dev/cu.usbmodem101
```

Open [localhost:8765](http://127.0.0.1:8765/), select a recording, listen, then
run both policies. The demo uses the same board runner. It shows the event
timeline, V1.3 decisions and paired scores, and writes traces to
`output/web-demo/`. Close other serial tools and run one job at a time.

### 7. Reproduce the reported results

Start with [Mac setup](#1-set-up-the-mac) and
[model verification](#2-install-the-frozen-model-and-fixture-assets).
The examples below use the **692 official DESED public evaluation recordings**.
For the original hardware trial and the 138-recording internal test table, see
the [saved results](results/README.md).

#### Run the frozen controller on the official public recordings

Complete the
[public data and annotation setup](data/README.md#official-desed-public-evaluation-recordings)
to download the recordings and install the pinned annotations. Then verify the inputs:

```bash
python scripts/project.py evaluate --stage verify-public
```

On success the evaluator writes `public/dataset_verified.json` under
`results/runtime/frozen/ECE-M202A-Project/output/final_frozen_v13_evaluation/`.
It records 692 WAVs and 677 source groups.

To run the four policies shown in the web report, use a new output path:

```bash
python scripts/evaluate_public_controller.py --output output/public-controller-headline/summary.json
```

This runs immediate REPORT, original V1, and V1.3 with REFINE on and off.
The controller checkpoints are fixed for this run. The public source videos
are disjoint from the controller's development and internal test splits.
The reference detectors were previously evaluated on this corpus.
Compare the generated JSON with the [saved public controller summary](results/public_controller_summary.json).

To run the full frozen policy suite and its analyses:

```bash
python scripts/project.py evaluate --stage public
python scripts/project.py evaluate --stage analyze --population public
python scripts/project.py evaluate --stage audit --population public
python scripts/project.py evaluate --stage report --population public
```

This runs the released checkpoints on the Mac with hardware-calibrated timing.
It uses the 2 s deadline and 9,000-byte PCM budget. Results and traces go under
`results/runtime/frozen/ECE-M202A-Project/output/final_frozen_v13_evaluation/public/`.

#### Run a paired hardware comparison

[Build and flash the Nano](#4-build-and-flash-the-nano), then follow
[Step 5](#5-run-one-recording-from-terminal) to run REPORT and V1.3 on the same
public WAV. Start with USB. To compare transports, repeat with BLE using the same
recording and a separate output directory. Open `paired.json` in each directory
for the boundary scores, reporting delay, PCM bytes and controller actions.
The [transport pilot commands](docs/REPRODUCE.md#repeat-the-paired-physical-transport-pilot)
give the two original filenames and trial order. Compare with the
[BLE/USB report](docs/reports/BLE_USB_pilot.md).

#### Pretrained detector comparison on official public recordings

Follow the [download instructions](data/README.md#official-desed-public-evaluation-recordings)
to obtain the 692 recordings. The [detector comparison](docs/dcase2019_model_comparison.md#evidence-and-reproduction)
lists the 2019 and 2023 checkpoints, the exact scoring commands and where the
generated metrics are saved. Compare them with the
[saved detector metrics](results/public_eval_summary.json).
