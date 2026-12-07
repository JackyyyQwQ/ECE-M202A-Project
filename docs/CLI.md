# Terminal command reference

Run these commands from the repository root on an Apple Silicon Mac with the
project Python 3.11 environment. Use `.conda/bin/python` if the environment is
inactive. The [reproduction guide](REPRODUCE.md) covers pinned model assets,
Docker and course tooling. A data USB cable connects the Nano 33 BLE Sense.
Allow Bluetooth access and install the optional dependency for a BLE session.

```bash
python -m pip install bleak==3.1.0   # only for BLE
python scripts/project.py check      # host tests without hardware or data
python scripts/project.py verify    # frozen checks with verified model assets
python scripts/project.py smoke     # desktop packet replay with fixture assets
```

The smoke outputs are in `results/software_checks/`. Its timing is simulated.
The [saved results index](../results/README.md) links outputs inspectable without a board.

## Build and flash

Use the exact short fixture header from the deployment bundle, or the matching
generated PCM probe header described in the [firmware guide](../firmware/batch/README.md).
With the `p13-firmware` Docker image ready:

```bash
python scripts/project.py build-batch firmware/fixtures/short/pcm_fixture.h ble
```

The `ble` build in `output/batch-ble/zephyr.bin` supports both links. Use `usb`
to build a USB-only binary in `output/batch/zephyr.bin`. Cold builds take several
minutes. Double-tap the Nano RESET button, enumerate `/dev/cu.usbmodem*` again,
then use the identified bootloader port and course BOSSA binary:

```bash
"$COURSE_ZEPHYR_DIR/bin/bossac" -p /dev/cu.usbmodemBOOT -R -w -v -b output/batch-ble/zephyr.bin
```

Replace the port placeholder. After flashing, enumerate again for the
application port. A compatible batch image stays installed across recordings.

## Run the Nano from Terminal

The public archive is available through `python scripts/project.py fetch-public`.
Substitute your application port and choose a fresh output directory:

```bash
public=data/raw/dcase2019_public_eval
python scripts/project.py run-batch --port /dev/cu.usbmodem101 --link usb \
  --annotations "$public/public.tsv" --out output/cli-usb-01 \
  "$public/wav/-0H7vrzA80U_4_14.wav"
```

Use `--link ble` and a different output directory to measure the wireless
inference link on the same recording. USB remains connected for fixture setup,
power and session resets. Supply multiple WAV paths to run multiple pairs.
Each session uses the first 9.584 s of audio. Each pair runs the frozen
V1.3 and immediate REPORT. Allow 20 s of timed replay per recording, plus model
startup, fixture upload and connection setup. Cold starts can take several
minutes. Inspect `paired.json` for action counts, scored boundaries, delay,
deadline misses, PCM bytes and the F1 difference. The per-policy JSON traces
contain actual event onset and offset timestamps. Only pairs passing both
audits contribute to pooled F1.

For the earlier frozen short/long/adaptive hardware fixtures, use
`python scripts/project.py receive` and `verify-wire` as described in the
[reproduction guide](REPRODUCE.md#flash-and-run-the-physical-nano).
For the internal and public controller protocols, follow the
[frozen evaluation commands](REPRODUCE.md#saved-evidence-and-frozen-evaluation).

## Optional browser demo

```bash
python scripts/project.py demo --serial-port /dev/cu.usbmodem101
```

Open [localhost:8765](http://127.0.0.1:8765/). The demo uses the same board
runner and saves traces in `output/web-demo/`. Close other serial tools before
starting either interface. A single Nano runs one job at a time.
