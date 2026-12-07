# Reproducing the final prerecorded system

See the [Terminal command reference](CLI.md) for the current one-clip hardware workflow and the optional browser demo.

Run commands from the repository root using the compatible Python 3.11 environment.
The tested platform is macOS ARM64. `requirements.txt` retains the 83 previously
installed exact package pins; no environment was reinstalled for this cleanup.
Use `conda env create --prefix ./.conda --file environment.yml` only if needed,
then `conda activate "$PWD/.conda"` and `python -m pip check`.

## Exact artifacts and original paths

```bash
python scripts/setup_assets.py --bundle /absolute/path/p13-deployment-2026-12-05.tar.gz
python scripts/project.py verify
```

This restores the existing bundle, not newly downloaded/re-exported artifacts:

- External DCASE checkpoint: `models/external/dcase2023/legacy_epoch=176-step=20886.ckpt`.
  SHA-256 `16a7f4cef26265ce68623bc275a0dac0cdac1d0aa72c1ace4d89ff6c4d5fc4ce`.
- Clean upstream `models/external/DESED_task`, revision
  `c6bcb45b8b986ccde5c56bb86eefaf9d19b2320c`.
- Exact headers under `firmware/fixtures/{short,long,adaptive}/` and prebuilt firmware
  under `results/firmware_builds/{short,long,adaptive}/`.
- Git contains V1 at `models/controllers/v1_2000/best.pt` and V1.3 at
  `models/controllers/v1_3/{2026,2027,2028}/best_constrained.pt`.
  Selected seed-2026 SHA-256:
  `d8f0624ae62f6079e4a318aae37bbf342844a6dd59ba6d015f18ee4e67c4929f`.

The external files above are ignored. The installer validates the entire archive,
all members and existing-file conflicts before copying, and never resets an existing
upstream checkout. Exact manifests are in `configs/artifacts/`.

The official model source is [Zenodo record 7759146](https://zenodo.org/records/7759146).
The source repository is [DESED_task](https://github.com/DCASE-REPO/DESED_task), with
its MIT notice included in the separate bundle. That source license does not
establish checkpoint or audio redistribution rights. The external archive is for
controlled team transfer, not a public release asset. No project-wide license is
newly assigned. Obtain the official weight directly if redistribution rights are
uncertain; do not substitute a different checkpoint. Without the bundle, obtain
exact fixture/build assets from the project owner as well.

Original reports and protocols keep their historical paths and hashes. The launcher
copies exact inputs into `results/runtime/frozen/ECE-M202A-Project/`, places the three
required parent manifests just above it, and links external source/data. It does not
rewrite Python imports or claim a new research freeze. See `configs/layout.json`
for every mapping. Original report links that reference old experiment folders
may point to archived material; use the current README for active paths.

## Hardware-free checks

```bash
python scripts/project.py verify
python scripts/project.py test
python scripts/project.py smoke
python scripts/project.py training-help
```

`verify` loads all frozen controller comparators and the compact/large CNN/BiGRU,
checks the original protocol inputs and repeats deterministic action-score tests.
`test` runs receiver/provenance/evaluation-adapter regressions, original project
tests, packaging tests and the strict native C PCM ring test.
`smoke` runs 32 real-model short/long fixture cases with simulated packet delivery
and saves a fresh directory under `results/software_checks/`. It accesses only
development fixtures, not internal-test or public waveforms. It is not a new
physical or quantitative accuracy benchmark.

`training-help` only imports and prints the original `train`/`fit` signatures.
The historical V1.3 `run.py` has no argument parser: running it with `--help` would
start its experiment. Do not execute it directly. Essential DDQN, experience,
rollout-generation and fine-tuning functions/configurations are preserved as
references under `receiver/controllers/v1/` and `v1_3/`; the exact 2,000 ms V1
runner is in `scripts/training/`. Full training reproduction additionally needs
archived experiences, historical snapshots/provenance and original data, which are
intentionally not part of this deployment checkout. No training runs during setup,
verification or receiver execution. Controller development remains closed.

## Firmware builds

Reuse OrbStack and the installed `m202a-zephyr:4.4.2` linux/arm64 image. Set the
existing course checkout; never reset an unrelated checkout:

```bash
export COURSE_ZEPHYR_DIR=/absolute/path/to/pinned/software/zephyr
git -C "$COURSE_ZEPHYR_DIR" rev-parse HEAD
# Required: 83a3ac6ccf585b2b647d3d6c654b616de8c29cb8
test -f "$COURSE_ZEPHYR_DIR/common/arduino_bootloader_touch.c"
docker context show
docker image inspect m202a-zephyr:4.4.2
docker image inspect p13-firmware
```

If the project extension is absent, inspect `firmware/Dockerfile`, then run
`bash firmware/run setup`. Do not reinstall the course base merely to run this
project. The frozen build target is `ds_w0125_window2_block5`, five frames, an 80 KiB
arena, paced replay, USB PCM streaming and CMSIS-NN. Alternate historical model
exports are archived; older `firmware/run probe-*` examples are not this final build.

```bash
python scripts/project.py build short
python scripts/project.py build long
python scripts/project.py build adaptive
```

Each command creates a fresh isolated build workspace under `results/runtime/`
and invokes the unchanged build script. It omits supplied old exports from that
workspace, so the new build does not overwrite the prebuilt binaries. The command
prints its export path. No board is flashed. The existing compiled artifacts remain
available at `results/firmware_builds/` without a rebuild.

The selectively cloned course image cannot fully run `west manifest --freeze`.
The existing exporter records actual installed revisions and uncloned projects;
optional metadata failure does not abort a valid binary. Mandatory source, compiler,
configuration and binary checks remain enforced. If an export needs recovery, use
the exact build workspace printed by the launcher:

```bash
cd /absolute/path/to/results/runtime/build-TIMESTAMP/ECE-M202A-Project
bash streaming_integration/resume_fixture_export.sh short
```

Builds/Docker access were not rerun for this directory cleanup. The prebuilt
firmware, configurations and hashes are the previously verified originals.

## Flash and run the physical Nano

Use the intended Nano 33 BLE Sense/nRF52840 and a data-capable USB cable. Close
serial monitors. Verify the adaptive binary before flashing:

```bash
(cd results/firmware_builds/adaptive && shasum -a 256 -c SHA256SUMS)
rg 'CONFIG_FLASH_LOAD_OFFSET|CONFIG_TENSORFLOW_LITE_MICRO_CMSIS_NN_KERNELS' results/firmware_builds/adaptive/.config
rg 'P13_MODEL:STRING' results/firmware_builds/adaptive/CMakeCache.txt
system_profiler SPUSBDataType
find /dev -maxdepth 1 -name 'cu.usb*' -print
```

Double-tap RESET and enumerate again to identify the bootloader port. Do not guess
a device name. Use the known-working course BOSSA binary:

```bash
export P13_BOSSAC="$COURSE_ZEPHYR_DIR/bin/bossac"
printf 'Verified Nano BOOTLOADER port: '
read -r P13_BOOT_PORT
test -c "$P13_BOOT_PORT"
"$P13_BOSSAC" -p "$P13_BOOT_PORT" -R -w -v -b results/firmware_builds/adaptive/zephyr.bin
find /dev -maxdepth 1 -name 'cu.usb*' -print
printf 'Re-enumerated Nano APPLICATION port: '
read -r P13_PORT
export P13_PORT
test -c "$P13_PORT"
```

Single-tap RESET before each session. Keep a new trace directory for every attempt:

```bash
mkdir -p results/physical/raw
P13_RUN=$(mktemp -d "$PWD/results/physical/raw/adaptive-v13.XXXXXX")
python scripts/project.py receive --port "$P13_PORT" --policy V1.3 --seed 2026 \
  --expected-batches 5 --trace "$P13_RUN/trace.json" --wire-log "$P13_RUN/wire.jsonl" \
  > "$P13_RUN/console.log" 2>&1
python scripts/project.py verify-wire "$P13_RUN/wire.jsonl" \
  --fixture "$PWD/firmware/fixtures/adaptive/pcm_fixture.h" > "$P13_RUN/wire_verification.json"
cat "$P13_RUN/wire_verification.json"
```

Repeat with a fresh directory/reset and `--disable-refine`. Other retained policies:
`REPORT`, `Fixed-WAIT`, `V1-2000`, `V6-3`, `Guarded-no-PCM`, `Uncertainty-REFINE`,
and diagnostic `forced-REFINE`. Seeds remain 2026/2027/2028. Short/adaptive fixtures
emit five batches; long emits twenty. Match the flashed binary, expected batch count
and verification header. The learned policy must never be forced to retrieve.
The original receiver is unchanged and uses actual packet arrivals and elapsed time.

## Saved evidence and frozen evaluation

The existing optional bundles are reused unchanged:

```bash
python scripts/setup_assets.py --bundle /absolute/path/p13-evidence-2026-12-05.tar.gz
python scripts/setup_assets.py --bundle /absolute/path/p13-evaluation-support-2026-12-05.tar.gz
```

They provide all sixteen raw physical attempts, complete internal outcomes,
1,242 decision traces and original annotation metadata in ignored subdirectories.
The deployment bundle is still required. Raw waveform collections and caches are
not included. Full internal reproduction additionally needs exact original audio
under `data/raw/dcase2019_validation_youtube/` (a symlink to the preserved dataset
is supported, so no waveform copy is necessary); do not regenerate splits or replace
recordings. The fixed split remains 639 train / 137 validation / 138 internal-test,
after the predeclared source-overlap exclusion. Original training-only normalization,
thresholds, seeds and checkpoints remain unchanged.

The public **controller** evaluation has not run. If later authorized, the frozen
workflow is:

```bash
python scripts/project.py fetch-public
python scripts/project.py evaluate --stage verify-public
python scripts/project.py evaluate --stage public
python scripts/project.py evaluate --stage analyze --population public
python scripts/project.py evaluate --stage audit --population public
python scripts/project.py evaluate --stage report --population public
```

The official archive must match 889,698,336 bytes and MD5
`c1bf328257523f7e93244f3c1b160eb4`. Evaluate all 692 recordings and the predeclared
688-recording sensitivity without tuning. The metadata support bundle supplies the
original public reference TSV and the development annotation fingerprint still
required by the unchanged runtime. No public data was fetched during reorganization.

For a deliberate internal reproduction with the exact data/evidence available:
`python scripts/project.py evaluate --stage internal`. Outputs remain in the ignored
runtime layout; canonical published summaries are not overwritten. The historical
`seal`, `all-public` and full-workspace `preserve` stages are not exposed: the last
expects the entire old research archive and file mtimes. This packaging limitation
does not change scoring. Original final results and conclusions remain unchanged.

## Later batch replay pilot

The [batch firmware guide](../firmware/batch/README.md) describes the separate
one-flash batch runner. The [physical pilot report](reports/Batch_replay_pilot.md)
records the accepted pairs and the excluded recording.
