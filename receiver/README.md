# Laptop receiver

`usb_detect.py` reads timestamped features over USB and runs the DCASE 2023
BiGRU on the Mac. The controller can report immediately, wait for the next
feature batch, or retrieve buffered PCM and recompute a feature. All three
actions ran on a short Nano replay. Use the desktop replay commands below
for multi-recording policy comparisons. [Architecture](../docs/architecture.md)

## USB PCM request probe

After flashing the [USB test firmware](../firmware/README.md#usb-pcm-request-probe),
close any serial monitor. Open the port immediately after flashing or single-tap
RESET and wait for the port to reappear before running the script. It opens
the port itself and waits for the replay to finish. Use the actual port printed
by `ls /dev/cu.usbmodem*`.

```bash
python3 receiver/pcm_usb_probe.py /dev/cu.usbmodem1101
```

The script checks a 4,000-sample request across ring wraparound against the local
fixture, then checks an expired and a future interval. It prints sample counts,
request and response bytes, and host-measured round-trip times. The recording
has stopped during these requests, so this measures USB retrieval from an
idle ring.

The device sends `PCM READY <captured> <capacity>\n`. The host sends
`READ <id> <first_sample> <sample_count>\n`. Each
`PCM DATA <id> <offset_in_samples> <sample_count>\n` header is followed by
exactly twice that many bytes of little-endian signed PCM16. A
`PCM END <id> <status>\n` header terminates the request. A later end status
can fail a request even after earlier chunks arrived. Only successful complete
responses are used.

## Features and PCM over USB

Generate the short width-0.125 fixture and build the stream firmware from the
project root. Set up the container and flashing tool as described in the
[firmware guide](../firmware/README.md).

```bash
.conda/bin/python scripts/prepare_pcm_probe.py --run ds_w0125_window2 \
  data/raw/dcase2019_validation_youtube/wav/YzY_7jujh3t4_300.000_310.000.wav
bash firmware/run probe-usb cmsis-nn 5 pcm ds_w0125_window2 stream
```

Use `output/nano-probe/cmsis-nn-block5-ds_w0125_window2-pcm-stream/zephyr.bin`.
Close any serial monitor before running the receiving script. It opens the
serial port and verifies every feature batch against the desktop fixture.

```bash
python3 receiver/pcm_usb_probe.py /dev/cu.usbmodem1101 --stream
```

The host requests 4,000 PCM samples after the first feature batch. For a
features-only run, restart the board and add `--no-request`. Compare
`board_gap_ms` and `host_gap_ms` across the two runs. The board sends
`FEAT <first_sample> <captured_samples> <ready_ms> <payload_bytes>\n`
followed by 640 bytes of quantized features. A feature packet may arrive
between PCM chunks. The host reports PCM request bytes separately from
feature packets. The probe verifies transport and pacing on a short recording.

## Mac BiGRU baseline

Use the same stream firmware. Close any serial monitor, reset the Nano once,
then run the receiver from the project root with the project Conda interpreter.

```bash
.conda/bin/python -u receiver/usb_detect.py /dev/cu.usbmodem1101
```

The receiver verifies the model name, dequantizes int8 features with the
released model's output scale and zero point, and runs the BiGRU after each
batch. It reports threshold crossings with audio sample timestamps and prints
the Mac receive time and BiGRU compute time for each batch. The receiver uses
all features in each arrived batch and reports each frame once. A short fixture
can yield no threshold crossings, so it also prints the top class and score
per batch. Host times are relative to the stream header, while board ready times
are relative to replay start.

For a fixed-lookahead comparison, reset the board and run the same command
with `--lookahead-batches 1`. The receiver reports a batch once the next five
features arrive. At the end of the fixture it reports the final batch using
the context available and flags this as a terminal flush. Compare the
`report_first` lines and event transitions against the default immediate policy.

### One live refinement request

Reset the Nano and run the receiver with `--refine-probe` on the same stream
firmware.

```bash
.conda/bin/python -u receiver/usb_detect.py /dev/cu.usbmodem1101 --refine-probe
```

The receiver selects the first-batch frame and class nearest the 0.5 threshold.
It retrieves 4,096 aligned PCM samples, recomputes that frame's feature using
the full DCASE CNN, and reruns the BiGRU before reporting the batch. The trace
includes the class score before and after refinement, round-trip time, host
compute time, and bytes. The probe uses chunk-local min/max scaling because
the board does not yet send rolling mel extrema. It forces one request to
exercise the model path. A deadline-aware policy and accuracy evaluation come
after this check.

### Deadline-aware policy

Reset the Nano and use the same stream firmware:

```bash
.conda/bin/python -u receiver/usb_detect.py /dev/cu.usbmodem1101 --adaptive
```

The receiver reports confident frames immediately. For an uncertain frame it
prefers another feature batch if at least 335 ms remain. Otherwise it may
request PCM if at least 125 ms remain and both the ring and the byte budget
can supply the request. Each frame gets at most one optional action.
The default deadline is 1,000 ms after the frame ends. The default PCM
wire budget is 9,000 bytes for the fixture, about one request. Set
`--deadline-ms` or `--pcm-budget-bytes` to vary these limits.

The decision trace includes the estimated slack and reason. The final line
counts PCM bytes and nominal late frames. Timing uses the host's receipt of
the stream marker as an approximate replay start, and the action costs are
estimates, so this is a policy smoke test. It does not establish deadline
compliance on a validation collection.

### Save and compare labeled runs

Reset the board before each run. Use the WAV filename that was used to
generate the board fixture. For the current fixture, run the following once
for immediate reporting and once for adaptive reporting.

```bash
clip=YzY_7jujh3t4_300.000_310.000.wav
.conda/bin/python -u receiver/usb_detect.py /dev/cu.usbmodem1101 \
  --clip "$clip" --trace output/usb-eval/report.json
```

After resetting the board, replace `report.json` with `adaptive.json` and
append `--adaptive`. For fixed lookahead, write `lookahead.json` and append
`--lookahead-batches 1`. To compare two or more captured policies, use the same
deadline and pass their trace paths:

```bash
.conda/bin/python receiver/score_usb_traces.py \
  data/raw/dcase2019_validation_youtube/validation.tsv \
  output/usb-eval/{report,adaptive,lookahead}.json --deadline-ms 1000
```

Boundary scoring matches onsets and offsets separately, by class, within
200 ms for onset or the greater of 200 ms and 20% of event length for offset.
Only annotated boundaries inside the emitted feature span are eligible.
Timely boundary scoring also requires reports within the specified deadline
after the annotated boundary, using the stream marker as the approximate
host time origin. Late matches count as missed boundaries and unmatched
predictions in the timely metric. Pass more traces to compare policies
across multiple recordings with the same model and coverage.

### Multi-recording replay with measured timing

Run the released five-frame int8 model and the same BiGRU at desktop scale.
The replay uses the Nano and USB measurements for feature arrival and PCM
retrieval time. It runs immediate report, fixed lookahead, uncertainty-only
REFINE, adaptive without PCM, and adaptive with PCM.

```bash
.conda/bin/python -u receiver/replay_controller_eval.py --limit 25
.conda/bin/python -u receiver/replay_controller_eval.py
```

The output records selected validation recordings, timing assumptions, total
request and response bytes, boundary scores, average frame delay, and paired
95% bootstrap confidence intervals for timely boundary F1 differences versus immediate
report. All policies at a given deadline use the same recordings and feature
coverage. PCM policies share a 9,000-byte cap per recording. The replay assumes
one fixed REFINE round trip, no link losses, and carries the measured concurrent
request penalty to later batches. Use the USB receiver to confirm representative
cases on hardware.

To compare replacing one feature with replacing every available feature
in the same PCM interval, run:

```bash
.conda/bin/python -u receiver/replay_controller_eval.py \
  --deadlines 1000 --policies report uncertainty-refine uncertainty-refine-span \
  --output output/controller/refine_span.json
```

Use the `boundary` scores for this comparison. These three policies select
actions independently of the deadline. With the default byte cap, both
REFINE policies must request the same frames and PCM intervals. Earlier
reports stay fixed when the span variant replaces their input features.

To isolate how much PCM context the full CNN needs for one replacement:

```bash
.conda/bin/python -u receiver/replay_controller_eval.py \
  --deadlines 1000 --policies report refine-context256 refine-context448 \
  --pcm-budget-bytes 16000 --output output/controller/refine_context.json
```

Both REFINE variants require the longer interval to be available and pick
the same target. They replace one feature and use identical arrival
times. Use the `boundary` scores. This quality experiment omits request
delay and contention, so its timing metrics do not describe live REFINE.

To test whether selecting a different PCM interval could improve REFINE:

```bash
.conda/bin/python -u receiver/replay_controller_eval.py --position-oracle 6 \
  --output output/controller/refine_position_oracle.json
```

This replay tries up to six feasible positions per clip, including the
uncertainty policy's position. Every trial fetches 256 ms of PCM and
replaces one feature. The position oracle uses labels after replay to
pick the best trial, including a comparison with the same request count
as the uncertainty policy. It measures potential accuracy under the
tested positions and sets aside reporting deadlines and request delay.

For a longer board replay, regenerate the fixture with
`scripts/prepare_pcm_probe.py --run ds_w0125_window2 --blocks 20 path/to/clip.wav`
using the project Conda interpreter, then rebuild the stream variant. This
uses the first 7.024 s of the WAV and checks all 20 batches. Pick a recording
whose labeled boundaries land inside the emitted feature span. The default
five-batch fixture remains the reproducible short test.
