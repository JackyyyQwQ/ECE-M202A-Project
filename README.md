# Deadline-Aware Collaborative Audio Inference

[Project website](https://jackyyyqwq.github.io/ECE-M202A-Project/) · [Architecture](docs/architecture.md) · [Proposal](docs/proposal.md) · [Run and reproduce](#run-and-reproduce) · [References](docs/references.md) · [Midterm slides](docs/slides/midterm-checkpoint.pdf) · [Team contributions](CONTRIBUTIONS.md)

**P13 · UCLA ECE M202A / CS M213A · Fall 2026 · Junchi Chen and Wei Zhang**

An Arduino Nano 33 BLE Sense replays prerecorded audio, computes compact INT8 CNN
features and sends them over USB to a Mac. The Mac runs a frozen BiGRU detector and
chooses **REPORT**, **WAIT** or **REFINE**. REFINE retrieves buffered PCM and replaces
one compact feature with a large-CNN feature before recomputing the detector.
The project studies the accuracy, reporting-delay and communication trade-off.

**Final scope: finite prerecorded audio replay on physical hardware.** The selected
controller is **V1.3 Round 1, seed 2026, full-training epoch 1**. Original V1-2000 is
the learned no-retrieval comparator. Controller development is closed; live
microphone acquisition and indefinite continuous operation are future work.

## Architecture

```text
Nano: prerecorded 16 kHz PCM → log-mel + causal normalization → compact INT8 CNN
      ↘ 32,000-sample PCM ring         ↓ five 128D features / 320 ms over USB
Mac:                         frozen BiGRU → event detector → V1.3 controller
      PCM request ← REFINE ←──────────┘           ├─ REPORT: commit in order
      large CNN → replace one feature → recompute └─ WAIT: await received context
```

The controller is a **61→128→128→3 MLP**, using frozen scaling and legal masked
argmax. The per-frame deadline is **2,000 ms**. One optional **4,096-sample / 256 ms**
PCM request must fit the **9,000-byte session cap**. The receiver uses actual packet
arrival and elapsed time; committed reports are chronological and immutable.
[Final design and identities](docs/reports/FINAL_DESIGN_FREEZE.md).

## Final results

**Physical Nano–Mac replay:** 15 completed runs and one preserved no-data failure.
On the adaptive development fixture, V1.3 autonomously selected one REFINE request
(**8,536 protocol bytes**); its disabled comparison selected none. Both wire audits
found zero INT8 errors, and all 4,096 retrieved PCM samples matched. Enabled mean/p95
delay was **861.06/1,080.73 ms**, with no 2,000 ms deadline misses. Its mean exceeded
the proposed 850 ms reference limit. This demonstrates adaptive execution, not an
accuracy gain. [Physical results](docs/reports/PHYSICAL_TEST_RESULTS_FINAL.md).

**Frozen internal evaluation:** hardware-calibrated desktop replay on 138 recordings;
these are not direct hardware measurements.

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
| `data/` | Data helpers and acquisition/provenance instructions; no raw recordings |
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

| What you want to do | Read in this order |
|---|---|
| Check the code on a Mac | [Step 1](#1-set-up-the-mac) |
| Verify the shipped models and simulate a USB session | [Steps 1–3](#1-set-up-the-mac) |
| Run a recording on a Nano over USB or BLE | [Steps 1–2](#1-set-up-the-mac), then [Steps 4–5](#4-build-and-flash-the-nano) |
| Inspect results without a Nano | [Saved results](results/README.md) |
| Reproduce an evaluation table | [Step 7](#7-reproduce-the-reported-results) |

### 1. Set up the Mac

The tested host is an Apple Silicon Mac with Python 3.11 and Conda. Open a
terminal and run:

```bash
git clone https://github.com/JackyyyQwQ/ECE-M202A-Project.git
cd ECE-M202A-Project
conda env create --prefix ./.conda --file environment.yml
conda activate "$PWD/.conda"
python -m pip check
python scripts/project.py check
```

If you already have the checkout and environment, change into the repository
and start at `conda activate`. Run all commands below from the repository root.
`check` runs 22 host tests. It needs no board, audio collection or external models.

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

**Optional original test assets.** The separate `p13-deployment-2026-12-05.tar.gz`
is a team archive with the same model files, the exact short/long/adaptive test
fixtures, and their prebuilt USB firmware. Use it to repeat the original
fixture-based experiments. If you have the archive, the installer verifies and
restores it to the expected paths:

```bash
python scripts/setup_assets.py --bundle /path/to/p13-deployment-2026-12-05.tar.gz
```

The bundle's [manifest](configs/artifacts/deployment.json) records its contents
and hashes. For a new batch demo, Step 4 shows how to generate the build
input from a public WAV.

### 3. Run a desktop smoke test

Install the original short and long fixtures from the optional team archive
in Step 2 for this exact smoke test.

```bash
python scripts/project.py smoke
```

This runs 32 cases using real models and simulated packet arrival. It writes
a new directory under `results/software_checks/`. This test uses only bundled
development fixtures and does not require a board. Run
`python scripts/project.py test` for the full receiver and native C ring
regression suite with the deployment assets installed.

### 4. Build and flash the Nano

Use an Arduino Nano 33 BLE Sense (nRF52840) and a data-capable USB cable.
Install the course Zephyr 4.4.2 Docker environment and macOS BOSSA tool first.
Set `COURSE_ZEPHYR_DIR` to the course `software/zephyr` directory at revision
`83a3ac6ccf585b2b647d3d6c654b616de8c29cb8`. Start Docker or OrbStack.
Skip the build and flash if your Nano already has the dual-link batch firmware.

1. Verify the course image is present. If the project image is absent, build it:

   ```bash
   export COURSE_ZEPHYR_DIR=/path/to/course/software/zephyr
   docker image inspect m202a-zephyr:4.4.2
   docker image inspect p13-firmware >/dev/null 2>&1 || bash firmware/run setup
   ```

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

   With the optional team archive, you can instead pass
   `firmware/fixtures/short/pcm_fixture.h` directly to `build-batch`.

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

Fetch the official public recordings once. In the example below, replace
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

For BLE, install `bleak==3.1.0` in the project environment, allow macOS Bluetooth
access, and rerun the same command with `--link ble --out output/cli-ble-01`.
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

The saved tables and their evidence are in the [results index](results/README.md).
Each path below starts with the installation in Steps 1–2.

#### Original adaptive USB run

The original final hardware report uses the bundled adaptive fixture. Verify the binary first:

```bash
(cd results/firmware_builds/adaptive && shasum -a 256 -c SHA256SUMS)
```

Follow the flash procedure in Step 4 with
`results/firmware_builds/adaptive/zephyr.bin`. To rebuild that fixture instead, use
`python scripts/project.py build adaptive` and run BOSSA with the exported path.

Set `nano_port` to the application port and single-tap RESET before each
capture. The commands create a fresh output directory:

```bash
mkdir -p output
run_dir=$(mktemp -d "$PWD/output/adaptive-v13.XXXXXX")
python scripts/project.py receive --port "$nano_port" --policy V1.3 --seed 2026 \
  --expected-batches 5 --trace "$run_dir/trace.json" --wire-log "$run_dir/wire.jsonl"
python scripts/project.py verify-wire "$run_dir/wire.jsonl" \
  --fixture firmware/fixtures/adaptive/pcm_fixture.h
```

Repeat with a fresh directory and add `--disable-refine` to `receive`.
Compare the traces with the [original hardware report](docs/reports/PHYSICAL_TEST_RESULTS_FINAL.md).
To reproduce the later link pilot, use the two recordings and run order listed
in the [BLE/USB report](docs/reports/BLE_USB_pilot.md) with Step 5.

#### Frozen controller evaluation on 138 internal recordings

Obtain the exact archived development WAVs and labels under
`data/raw/dcase2019_validation_youtube/`, plus the separately distributed
evidence and evaluation-support bundles. The original source-group split is
639 train, 137 validation and 138 internal test. Use the original files and
split to reproduce the frozen table.

```bash
python scripts/setup_assets.py --bundle /path/to/p13-evidence-2026-12-05.tar.gz
python scripts/setup_assets.py --bundle /path/to/p13-evaluation-support-2026-12-05.tar.gz
python scripts/project.py evaluate --stage internal
python scripts/project.py evaluate --stage analyze --population internal
python scripts/project.py evaluate --stage audit --population internal
python scripts/project.py evaluate --stage report --population internal
```

These are Mac replays with calibrated hardware timing. The regenerated output
goes under `results/runtime/frozen/ECE-M202A-Project/output/final_frozen_v13_evaluation/`.
Compare against the [published table](results/internal/comparison.csv) and
[analysis](docs/reports/Controller_V1_3_Final_Internal_Evaluation.md).

#### Pretrained detector comparison on official public recordings

Follow the [download instructions](data/README.md#official-desed-public-evaluation-recordings)
to obtain the 692 recordings. The [detector comparison](docs/dcase2019_model_comparison.md#evidence-and-reproduction)
lists the 2019 and 2023 checkpoints, the exact scoring commands and where the
generated metrics are saved. Compare them with the
[saved detector metrics](results/public_eval_summary.json).

#### Run the frozen controller on the official public recordings

Use the model files from Step 2. Install the evaluation-support bundle from
the [internal evaluation setup](#frozen-controller-evaluation-on-138-internal-recordings)
to supply the expected annotation metadata. Use the
[data download guide](data/README.md#official-desed-public-evaluation-recordings)
for the official DESED recordings.

```bash
python scripts/project.py fetch-public
python scripts/project.py evaluate --stage verify-public
```

If the verification passes, run the frozen replay and generate its tables:

```bash
python scripts/project.py evaluate --stage public
python scripts/project.py evaluate --stage analyze --population public
python scripts/project.py evaluate --stage audit --population public
python scripts/project.py evaluate --stage report --population public
```

This runs the released checkpoints on the Mac with hardware-calibrated timing.
It uses the 2 s deadline and 9,000-byte PCM budget. Results and traces go under
`results/runtime/frozen/ECE-M202A-Project/output/final_frozen_v13_evaluation/public/`.
For physical Nano tests on selected public WAVs, use
[Step 5](#5-run-one-recording-from-terminal).
