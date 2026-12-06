# Teammate handoff

The root [README](../README.md) describes the final system and results. This guide
makes the frozen prerecorded Nano–Mac implementation runnable without copying the
original research workspace. No weights, firmware, receiver behavior or experimental
conclusions were changed for packaging. All commands below start at the repository
root unless stated otherwise. Use Python 3.11, not macOS's system Python 3.9.

## What is supplied

| Location | Contents | Distribution |
|---|---|---|
| Git tree | Firmware and host source, all controller implementations, exact selected V1/V1.3/V5/V6 weights/scalers, compact models, frozen configurations/protocols, 29 reports/seals, final summaries and plots | Proposed GitHub commit; owner approval required |
| `p13-deployment-2026-12-05.tar.gz` | Official DCASE checkpoint, pinned upstream Git bundle and MIT notice, short/long/adaptive PCM fixture headers, existing firmware binaries/configuration/provenance | Separate restricted team transfer, 33,838,827 bytes |
| `p13-evidence-2026-12-05.tar.gz` | All sixteen physical attempts including the failure, raw wire/trace logs, complete historical/final internal recording outcomes and bootstrap arrays | Optional separate restricted team transfer, 9,966,463 bytes |
| `p13-evaluation-support-2026-12-05.tar.gz` | 1,242 compressed saved V1.3 decision traces and two original annotation files; no audio | Optional separate audit/evaluation support, 65,457,499 bytes |
| Local recovery archive and repository bundle | Original dirty/untracked workspace snapshot and complete Git refs | Owner's recovery only; not a release artifact |

Bundle file/member hashes are in [bundles/deployment.json](bundles/deployment.json)
[bundles/evidence.json](bundles/evidence.json) and
[bundles/evaluation-support.json](bundles/evaluation-support.json). The external bundles contain
PCM-bearing headers/binaries or raw wire payloads, and are deliberately excluded
from Git. They contain no raw dataset collection, inference cache, training
experience buffer, Conda installation or Docker image. Complete recording *results*
in the evidence bundle are evaluation evidence, not training experience.

The private original `P13-handoff.md` and `answers.txt` are preserved locally, not
re-published. An earlier Git commit deliberately removed `docs/handoff.md`; this
handoff does not reverse that decision. Its deleted content still exists in the
preserved historical Git commits. No history rewriting is attempted.

## Install without changing frozen paths

Clone with the directory name `ECE-M202A-Project`:

```bash
git clone https://github.com/JackyyyQwQ/ECE-M202A-Project.git ECE-M202A-Project
cd ECE-M202A-Project
# Only if no compatible environment already exists:
conda create --prefix ./.conda python=3.11 pip -c conda-forge
.conda/bin/python -m pip install -r handoff/environment/requirements-frozen.txt
.conda/bin/python -m pip check
.conda/bin/python handoff/restore.py
.conda/bin/python handoff/restore.py --bundle /absolute/path/p13-deployment-2026-12-05.tar.gz
.conda/bin/python handoff/verify.py --models
```

The tested versions are recorded, not newly resolved or upgraded. The original
lock file included a trailing pip cache-warning line; `requirements-frozen.txt`
contains only its 83 valid exact package pins. The original is retained for
provenance. Other platforms have not been installation-tested. Existing root
`requirements.txt` remains the historical minimal dependency list.

`restore.py` is an offline packaging helper. It verifies all members before copying,
rejects path escapes and different existing files, and leaves the source archive
untouched. It never resets an existing upstream checkout. It copies reports and
seals into the repository's parent because frozen code uses that original layout:

```text
workspace/
  FINAL_DESIGN_FREEZE.json
  FINAL_DESIGN_FREEZE.sha256
  FINAL_EVALUATION_PLAN.md
  Controller_*.md, PHYSICAL_*.md, ...
  ECE-M202A-Project/
    handoff/reports/      # byte-identical versioned originals
    output/              # selected versioned deployment artifacts + ignored runtime output
    checkpoints/         # restored external DCASE weight
    cache/DESED_task/     # clean pinned external Git checkout
```

The originals in `handoff/reports/` retain historical relative links and local
paths. Links between reports work on GitHub; links beginning `ECE-M202A-Project/`
work after restoration to the parent layout. Use the direct links below for the
versioned summaries. Do not edit or reseal original manifests to hide missing
historical artifacts. `handoff/verify.py` checks the portable closure, both
protocols and their sealed source identities; it does not assert that every old
training checkpoint/cache is part of this slim checkout.

## Dependencies, provenance and rights

- DCASE source: [DESED_task](https://github.com/DCASE-REPO/DESED_task), exact commit
  `c6bcb45b8b986ccde5c56bb86eefaf9d19b2320c`. Its MIT license is included with the
  external source bundle. Frozen loading requires that revision and a clean checkout.
- DCASE weights: [official DCASE 2023 model record](https://zenodo.org/records/7759146),
  `dcase2023_task4_baseline.zip`, archive MD5 `65e89bb452e141267e41e5c849e05ac8`.
  Required file `legacy_epoch=176-step=20886.ckpt`: 18,511,525 bytes, SHA-256
  `16a7f4cef26265ce68623bc275a0dac0cdac1d0aa72c1ace4d89ff6c4d5fc4ce`.
- Course source: [UCLA-ECEM202A/software](https://github.com/UCLA-ECEM202A/software),
  pinned revision `83a3ac6ccf585b2b647d3d6c654b616de8c29cb8`; set
  `COURSE_ZEPHYR_DIR` to its `zephyr` directory. Preserve unrelated existing checkouts.
- Course Docker base: `m202a-zephyr:4.4.2`, linux/arm64, existing OrbStack image.
  The project's `firmware/Dockerfile` extends it. Images are not bundled.
- Audio fixtures are excerpts of development recordings. Source selection and
  hashes are in the fixture metadata and
  [adaptive manifest](../output/physical_test_review/adaptive_demo/manifest.json).

The upstream source's MIT license does **not** by itself establish a license for
pretrained weights or original audio. Explicit checkpoint redistribution rights
were not verified; neither it nor PCM assets are proposed for public GitHub.
Separate archives are prepared for controlled team handoff, not public release.
Obtain the official weight directly if redistribution permission is uncertain.
No new license is assigned to the team's code/weights; the owner must determine
wider reuse terms. Bundled firmware also contains third-party libraries; retain
its dependency provenance/notices for any distribution.

If the deployment bundle is unavailable, obtain the external model/source using
these commands, then obtain the exact fixture/build assets from the project owner.
Do not retrain/re-export or substitute another model:

```bash
git clone https://github.com/DCASE-REPO/DESED_task.git cache/DESED_task
git -C cache/DESED_task checkout --detach c6bcb45b8b986ccde5c56bb86eefaf9d19b2320c
mkdir -p checkpoints/dcase2023
curl --fail --location --retry 3 --output checkpoints/dcase2023/baseline.zip \
  https://zenodo.org/records/7759146/files/dcase2023_task4_baseline.zip
.conda/bin/python - <<'PY'
from pathlib import Path
import hashlib, zipfile
folder = Path('checkpoints/dcase2023')
archive = folder / 'baseline.zip'
assert hashlib.md5(archive.read_bytes()).hexdigest() == '65e89bb452e141267e41e5c849e05ac8'
name = 'legacy_epoch=176-step=20886.ckpt'
with zipfile.ZipFile(archive) as z:
    candidates = [m for m in z.namelist() if Path(m).name == name and not m.startswith('__MACOSX/')]
    assert len(candidates) == 1, candidates
    body = z.read(candidates[0])
assert hashlib.sha256(body).hexdigest() == '16a7f4cef26265ce68623bc275a0dac0cdac1d0aa72c1ace4d89ff6c4d5fc4ce'
target = folder / name
if target.exists():
    assert target.read_bytes() == body
else:
    with target.open('xb') as f: f.write(body)
PY
```

These network commands are instructions, not claims that network installation was
verified during this handoff. The original environment and artifacts were reused.

## Hardware-free checks

```bash
.conda/bin/python handoff/verify.py --models
.conda/bin/python -m unittest streaming_integration.tests streaming_integration.test_frozen streaming_integration.test_provenance -v
.conda/bin/python -m unittest discover -s tests -p 'test_*.py' -v
clang -Wall -Wextra -Werror -std=c11 -Ifirmware/app/src \
  streaming_integration/ring_test.c firmware/app/src/pcm_ring.c -o /tmp/p13-ring-test
/tmp/p13-ring-test
.conda/bin/python -m streaming_integration.fixture_smoke --output "output/handoff-smoke-$(date +%Y%m%d-%H%M%S)"
```

The smoke check uses only development fixture headers, runs actual frozen audio
models and controllers, and simulates packet delivery. It is neither physical
verification nor a new accuracy experiment. The current handoff verification
results are in [VERIFICATION.md](VERIFICATION.md).

## Firmware and Nano operation

Use a data-capable USB cable and the intended Nano 33 BLE Sense/nRF52840. Close
serial monitors. Reuse the existing Docker image and course checkout:

```bash
export COURSE_ZEPHYR_DIR=/absolute/path/to/pinned/software/zephyr
git -C "$COURSE_ZEPHYR_DIR" rev-parse HEAD
# Must print 83a3ac6ccf585b2b647d3d6c654b616de8c29cb8
test -f "$COURSE_ZEPHYR_DIR/common/arduino_bootloader_touch.c"
docker context show
docker image inspect m202a-zephyr:4.4.2
docker image inspect p13-firmware
```

If the project extension is absent, inspect `firmware/Dockerfile`, then run
`bash firmware/run setup`. This reuses the course base; it does not install
OrbStack or rebuild the course environment. Missing base images are an external
course setup requirement. Do not run setup or rebuild merely to flash a supplied,
verified binary. If deliberately building from restored fixture headers in a
checkout **without existing exported binaries**:

```bash
bash streaming_integration/build_fixture.sh short
bash streaming_integration/build_fixture.sh long
bash streaming_integration/build_fixture.sh adaptive
```

Builders deliberately refuse to overwrite `output/hardware_integration/build/*/zephyr.bin`.
Preserve supplied exports; use a separate checkout/output workspace for an independent
build. No source changes are needed. For a completed build whose optional metadata
export failed, `bash streaming_integration/resume_fixture_export.sh short`
recovers provenance without rebuilding. The selective course workspace cannot
fully freeze all West projects; fallback exports record installed Git revisions,
uncloned modules and the limitation. Required modules/configuration/binary checks
still fail on genuine errors.

To run the supplied adaptive fixture:

```bash
(cd output/hardware_integration/build/adaptive && shasum -a 256 -c SHA256SUMS)
# Confirm CONFIG_FLASH_LOAD_OFFSET=0x10000 and the frozen model configuration:
rg 'CONFIG_FLASH_LOAD_OFFSET|CONFIG_TENSORFLOW_LITE_MICRO_CMSIS_NN_KERNELS' output/hardware_integration/build/adaptive/.config
rg 'P13_MODEL:STRING' output/hardware_integration/build/adaptive/CMakeCache.txt
system_profiler SPUSBDataType
find /dev -maxdepth 1 -name 'cu.usb*' -print
```

Double-tap RESET to enter the intended board's bootloader and enumerate ports
again. Inspect USB identity; never use a guessed serial name. Use the known-working
course BOSSA binary (if needed, build it with `bash ./build-bossac-mac` from the
course Zephyr directory):

```bash
export P13_BOSSAC="$COURSE_ZEPHYR_DIR/bin/bossac"
printf 'Verified Nano BOOTLOADER port: '
read -r P13_BOOT_PORT
test -c "$P13_BOOT_PORT"
"$P13_BOSSAC" -p "$P13_BOOT_PORT" -R -w -v -b output/hardware_integration/build/adaptive/zephyr.bin
find /dev -maxdepth 1 -name 'cu.usb*' -print
printf 'Re-enumerated Nano APPLICATION port: '
read -r P13_PORT
export P13_PORT
test -c "$P13_PORT"
```

Single-tap RESET before **each** receiver session, including the disabled comparison.
The receiver loads models before opening USB. Use a new output directory every time:

```bash
mkdir -p output/physical_runs
P13_RUN=$(mktemp -d "$PWD/output/physical_runs/handoff-adaptive-v13.XXXXXX")
.conda/bin/python -u -m streaming_integration.run --port "$P13_PORT" \
  --policy V1.3 --seed 2026 --expected-batches 5 \
  --trace "$P13_RUN/trace.json" --wire-log "$P13_RUN/wire.jsonl" \
  > "$P13_RUN/console.log" 2>&1
.conda/bin/python -m streaming_integration.verify_wire "$P13_RUN/wire.jsonl" \
  --fixture output/hardware_integration/fixtures/adaptive/pcm_fixture.h \
  > "$P13_RUN/wire_verification.json"
cat "$P13_RUN/wire_verification.json"
```

Repeat with a fresh directory and reset, adding `--disable-refine`. Policy options
also include `REPORT`, `Fixed-WAIT`, `V1-2000`, `V6-3`, `Guarded-no-PCM`,
`Uncertainty-REFINE` and diagnostic `forced-REFINE`; seeds are 2026/2027/2028.
Short/adaptive firmware emits five batches; long emits twenty. Flash the matching
verified binary and pass its matching header to the wire verifier. Actual arrival
times and host CPU time affect adaptive decisions; the frozen controller is never
forced to retrieve. Session restart resets its one-attempt budget.

Historical board evidence is preserved separately. This handoff did not flash or
execute a board, and the software smoke test cannot replace physical measurements.

## Evaluation and data readiness

Final reports:

- [Final internal V1.3 evaluation](reports/Controller_V1_3_Final_Internal_Evaluation.md),
  [comparison CSV](../output/final_frozen_v13_evaluation/internal/analysis/all138/comparison.csv),
  [full comparison/CIs](../output/final_frozen_v13_evaluation/internal/analysis/all138/comparison.json).
- [Final physical results](reports/PHYSICAL_TEST_RESULTS_FINAL.md),
  [final audit](../output/physical_final_review/audit/summary.json),
  [original audit](../output/physical_test_review/audit/summary.json).
- [Frozen evaluation plan](reports/FINAL_EVALUATION_PLAN.md),
  [public status](reports/Controller_V1_3_Public_Evaluation_Status.md),
  [design and experiment report index](REPORTS.md).

The deployment smoke needs no dataset. Full internal replay needs the original
915 available real validation recordings and annotations under
`data/raw/dcase2019_validation_youtube/` (see the exact root in `learned_controller_v1/data.py`),
and the fixed 639/137/138 split and recording hashes in
`output/controller_v1/splits.json`. Do not replace missing recordings or recompute
splits. Inspect original data provenance in
[Controller_Training_Preparation.md](reports/Controller_Training_Preparation.md).
Dataset redistribution and recovery are separate from this Git handoff; YouTube
redownload availability is not guaranteed. The missing historical 916th recording
is not part of the frozen 914-recording split.

Optional evidence restoration:

```bash
.conda/bin/python handoff/restore.py --bundle /absolute/path/p13-evidence-2026-12-05.tar.gz
.conda/bin/python handoff/restore.py --bundle /absolute/path/p13-evaluation-support-2026-12-05.tar.gz
```

This provides the thirty legacy comparator result sets reused by the frozen final
runner and all thirty-nine final result sets. Raw waveforms/caches are excluded;
original data is still required for full rescoring/inference. Existing result files
are resumable and should be preserved. No training or resealing is required:

```bash
.conda/bin/python handoff/verify.py --models
# Only after independently providing the exact original dataset and optional evidence:
.conda/bin/python -m frozen_v13_evaluation.run --stage internal
```

The reserved public **controller** evaluation has not run. When explicitly proceeding
with the frozen evaluation, these commands obtain the official archive, verify it
and run the sealed configurations. They must not be used to tune models or thresholds:

```bash
.conda/bin/python scripts/fetch_public_eval.py
.conda/bin/python -m frozen_v13_evaluation.run --stage verify-public
.conda/bin/python -m frozen_v13_evaluation.run --stage public
.conda/bin/python -m frozen_v13_evaluation.run --stage analyze --population public
.conda/bin/python -m frozen_v13_evaluation.run --stage audit --population public
.conda/bin/python -m frozen_v13_evaluation.run --stage report --population public
.conda/bin/python handoff/verify.py --models
```

Expected official archive: 889,698,336 bytes, MD5 `c1bf328257523f7e93244f3c1b160eb4`,
692 recordings; retain the predefined 688-recording sensitivity and provenance
caveats. No public data was downloaded/evaluated for this handoff. The frozen public
adapter additionally checks overlap against development metadata; restore the
original annotation/development provenance files specified in the code before
running. Do not substitute labels or modify the seal to bypass a missing dependency.

Do **not** run the historical `--stage all-public` / `--stage preserve` in this slim
checkout: that preservation check expects the entire original research archive,
including timestamps of over sixty thousand omitted files. Use the individual
stages above and the portable hash check instead. This is a packaging boundary,
not a change to scoring. Original preservation audit results remain in Git.
The report generator writes a report in the parent directory; protect previously
published reports before deliberately regenerating them.

## Scope and preservation

All prior implementations and conclusions remain. Large old checkpoints/experiences
are preserved on the owner's original branch/workspace but are not promised as
part of this deployment distribution. Re-running old research requires those
separate historical resources; this project does not authorize new tuning.

Live microphone acquisition, full-prefix BiGRU cost growth, indefinite session
boundaries, budget resets, counter rollover and broader hardware statistics are
future work. The current deliverable is finite prerecorded collaborative inference
with exact frozen model identities and reproducible evidence.
