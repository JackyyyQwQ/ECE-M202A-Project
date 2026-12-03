# Laptop receiver — planned

The online receiver is not implemented. It will accept timestamped features,
maintain causal detector state, and choose REPORT, bounded LOOKAHEAD via BiGRU,
or PCM REFINE. BiGRU and controller are planned; compare paths before selection.
Run it as a normal Python process; it does not need Zephyr. Keep the same model
and request logic when replacing a simulated device with the Nano over USB.

Offline model definitions currently live in `models/`. In particular, the support
score in the refiner is computed after retrieval and cannot serve as a free
pre-request decision signal. See [architecture](../docs/architecture.md).

Use only received features for bounded bidirectional inference, aligned to the
original target interval. Waiting and inference count toward the reporting deadline.
The first controller selects one action per candidate. Keep the context-only
control and compare refinement with a similar-duration lookahead.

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

Build and flash the stream variant with the same width-0.125 fixture:

```bash
bash firmware/run probe-usb cmsis-nn 5 pcm ds_w0125_window2 stream
```

Use `output/nano-probe/cmsis-nn-block5-ds_w0125_window2-pcm-stream/zephyr.bin`.
Close any serial monitor before running the receiving script. It opens the
serial port and verifies all five feature batches against the desktop fixture.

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
