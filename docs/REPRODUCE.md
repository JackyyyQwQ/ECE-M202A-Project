# Reproduction notes

Start with the [numbered Mac setup and run instructions](../README.md#run-and-reproduce).
The [results map](../results/README.md) pairs each main result with its inputs,
runner and saved output. You can read the tables, figures, recorded demo and
physical audit JSON directly from Git. The desktop checks and controller replay
run locally on CPU. They use no project API keys or paid inference services.
Installing packages and obtaining the official model and public audio requires
internet access unless you already have those resources.
The desktop verification ran on macOS arm64. Linux, Windows and Intel Macs
have not been validated for this release.

## Runtime and storage

These measurements are from an Apple Silicon Mac. The environment occupied
about 2.5 GiB, excluding installer caches. The public archive is 890 MB,
and the downloader temporarily holds both the parts and assembled archive.
Keep the verified archive alongside the extracted WAVs for the controller's
integrity check. Docker images and build volumes are needed only for firmware builds.

| Workflow after setup | Time and storage | Expected result |
|---|---|---|
| [Desktop smoke test](../README.md#3-run-a-desktop-smoke-test) | About 4 s on the test Mac. Generates a 96 KB WAV. | Pass, 7 simulated batches and 35 frames. |
| [Historical internal table](../results/README.md#reproduce-the-internal-test-table) | About 56 s for replay, analysis, audit and report together. The internal output directory occupied 222 MiB. | 138 recordings, 39 configurations, 1,242 new V1.3 runs. |
| [Four headline public policies](../README.md#run-the-frozen-controller-on-the-official-public-recordings) | Estimate for the replay loop: about 2 min and 0.37 GB of cache. Allow extra time for startup, full input verification and aggregation. | 692 recordings, 677 source groups and four entries in the requested summary JSON. |
| Full public suite (optional) | Estimate for replay: about 12 min and 2.5 GB for caches, traces and replay outputs, plus analysis, audit and plotting. | 39 configurations and analyses for all 692 and the specified 688-record sensitivity subset. |

The public estimates scale an eight-clip cold-cache measurement on ten-second
recordings. The four-policy loop took 1.27 s and wrote 4.30 MB of cache. The
39-configuration loop took 8.11 s and wrote 29.0 MB including traces. These
estimates exclude the download and full-corpus verification. The checkout
contains a completed four-policy public summary. A full-suite public run and
its wall time were not verified for this handoff.

## Inspect original USB captures without a Nano

The team holds restricted deployment and evidence bundles. There is currently
no confirmed grader download link. In a **separate checkout for inspecting
saved runs**, activate the project environment and point `bundles` at the
directory containing the original archives:

```bash
bundles=/path/to/team-bundles
python scripts/setup_assets.py \
  --bundle "$bundles/p13-deployment-2026-12-05.tar.gz" \
  --bundle "$bundles/p13-evidence-2026-12-05.tar.gz"
for run in adaptive-v13.XSnYI9 adaptive-v13-off.AraocU; do
  python scripts/project.py verify-wire "results/physical/raw/$run/wire.jsonl" \
    --fixture firmware/fixtures/adaptive/pcm_fixture.h
done
```

The installer checks archive and member hashes. The wire check compares saved
packets with the fixture. Expect one request and 8,536 additional protocol
bytes for the enabled run, zero for disabled, and zero maximum INT8 error in
both. The optional `p13-evaluation-support-2026-12-05.tar.gz` can be installed
with the same `--bundle` option in this inspection checkout. It supplies the
original decision traces and annotation files. None of the three bundles
contains the internal WAV collection.

## Repeat the paired physical transport pilot

Use the [board build and flash instructions](../README.md#4-build-and-flash-the-nano),
including the BLE build, and install `bleak==3.1.0` as described in Step 5.
For the historical comparison, supply the matching development WAVs and TSV.
Set `nano_port` to the actual application port. Run from the repository root
after flashing. Each invocation needs a fresh output directory.

```bash
dev=data/raw/dcase2019_validation_youtube
clip_a=Y--4gqARaEJE_0.000_10.000.wav
clip_b=YzY_7jujh3t4_300.000_310.000.wav
run_pair() {
  python scripts/project.py run-batch --port "$nano_port" --link "$1" \
    --annotations "$dev/validation.tsv" --out "output/transport-pilot/$1-$2" \
    "$dev/wav/$2"
}
run_pair ble "$clip_a"
run_pair usb "$clip_a"
run_pair usb "$clip_b"
run_pair ble "$clip_b"
```

Each invocation runs REPORT then V1.3 seed 2026 on the same 9.584 s excerpt
and writes `paired.json`. Allow at least 77 s of timed playback across the
eight sessions, plus upload, resets, model loading and BLE connection. Use the
[saved per-session measurements](../results/physical/ble_usb_pilot.json) as
the reference for order, firmware hash and outcomes. Actual latency depends
on the board, link and host scheduling.
