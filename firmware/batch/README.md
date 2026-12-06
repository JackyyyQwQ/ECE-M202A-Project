# Paired Nano batch replay

The batch firmware accepts a different recording on each USB session. The Mac
first uploads a 9.584 s mono PCM16 excerpt and its reference tensors into a
page-aligned slot reserved inside the application image. The device checks the
upload CRC before starting the timed 16 kHz replay. The original encoder,
two-second ring, USB feature transport and PCM retrieval code run on the Nano.
Reference tensors are used by the existing device self-check. The controller
receives the normal feature packets. It has no access to reference tensors or labels.

Every complete run covers 28 five-frame batches. Only reference boundaries in
the emitted span are scored. The runner rejects shorter audio and uses only
the first 9.584 s of longer recordings. Both policies see the same PCM. On the
second pass, the device checks the existing slot CRC and skips the upload.
After the host receives the end marker and drops DTR, the device reboots to
clear the replay, timing and normalization state. Each policy starts with a
fresh host engine. Upload bytes and startup time are outside the inference
session. Flash writes are for test setup, so reuse the paired order per file.

From the repository root, use the existing project Conda environment, a prepared
2023 checkpoint and DESED checkout as in docs/REPRODUCE.md. Build with the
existing p13-firmware Docker image and the original width-0.125 short fixture
header (only its filter and window coefficients enter the batch build).

```bash
bash firmware/batch/build.sh /path/to/pcm_fixture.h
```

Flash output/batch/zephyr.bin once using the Nano bootloader and course BOSSA
instructions. Close serial monitors. From the project environment run:

```bash
python scripts/batch/run.py --port /dev/cu.usbmodem101 \
  --annotations /path/to/validation.tsv --out output/paired-run-01 \
  /path/to/first.wav /path/to/second.wav
```

Supply labeled WAVs with distinct filenames and a new output directory.
The runner alternates policy order across recordings. Each recording has one
REPORT trace and one frozen V1.3 seed-2026 trace, plus their USB packet logs.
Each accepted run checks all 17,920 feature values within one int8 step and
every returned PCM sample exactly. The final paired.json pools matched, false
and missed boundaries under the 2 s deadline. Both runs must pass for a pair
to enter the pooled result. The runner records
board self-check and wire-audit failures and continues to the next recording. A
transport failure stops the session and preserves earlier pairs. Reset the board
and choose a new output directory before retrying. Use a known development
subset for initial hardware checks and keep these traces separate from the frozen final evaluation.

To restore the original demonstration, double-tap RESET, confirm the Arduino
bootloader port, then flash the saved original stream binary with BOSSA.
