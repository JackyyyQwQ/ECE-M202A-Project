# Results and reproduction map

Start with [environment and model setup](../README.md#run-and-reproduce) and
[dataset downloads](../data/README.md). Each row identifies the measured
experiment, the saved evidence, and the available reproduction instructions.

## Main results

[Recorded Nano hardware demo (MP4)](artifacts/p13-hardware-demo.mp4)

| Experiment | Saved measurements, tables and figures | Reproduce |
| --- | --- | --- |
| Frozen controller on 138 internal recordings. Desktop replay with hardware-calibrated timing. | [Comparison CSV](internal/comparison.csv), [trade-offs plot](internal/tradeoffs.png), [REFINE effects](internal/refine_effects.png), [acceptance audit](internal/acceptance_audit.json) | [Internal replay](#reproduce-the-internal-test-table) or [public controller evaluation](../README.md#run-the-frozen-controller-on-the-official-public-recordings) |
| Frozen V1.3 Nano and Mac verification over USB | [Run audit](physical/final_audit.json), [physical delay figure](physical/figures/physical_delays.png), [hardware report](../docs/reports/PHYSICAL_TEST_RESULTS_FINAL.md) | [Public hardware example](../README.md#run-a-paired-hardware-comparison) |
| Paired REPORT and V1.3 on the Nano over USB | [Board runs, including failed attempts](physical/batch_replay_pilot.json) | [Pilot inputs and results](../docs/reports/Batch_replay_pilot.md), [terminal board runner](../README.md#5-run-one-recording-from-terminal) |
| Paired Nano pilot over USB and BLE | [Per-run and aggregate metrics](physical/ble_usb_pilot.json) | [Recording selection and trial order](../docs/reports/BLE_USB_pilot.md), [terminal board runner](../README.md#5-run-one-recording-from-terminal) |
| Four released controller policies on 692 official public recordings. Desktop replay with hardware-calibrated USB timing. | [Public controller metrics](public_controller_summary.json) | [Run the public controller comparison](../README.md#run-the-frozen-controller-on-the-official-public-recordings) |
| Pretrained DCASE 2019 and 2023 detectors on 692 official recordings | [Public detector metrics](public_eval_summary.json) | [Checkpoints, scoring and independent recount](../docs/dcase2019_model_comparison.md#evidence-and-reproduction) |

The original adaptive USB trial used a fixture-specific firmware build.

## Reproduce the internal test table

1. Set up the [Mac environment and model checkpoints](../README.md#run-and-reproduce).
2. [Download the development recordings and verify the split](../data/README.md#real-development-recordings).
   Continue once `python scripts/verify_controller_split.py` prints `PASS`.
3. Place the original comparator outputs under
   `results/internal/evidence/legacy/<policy>/<mode>/result.json`. The
   [evidence manifest](../configs/artifacts/evidence.json) lists their original
   paths and hashes. For a path under `output/final_evaluation/test/`, keep the
   path after that prefix. These per-run outputs are required for the historical
   table and are absent from the public checkout.

With those inputs in place, run from the repository root:

```bash
python scripts/project.py evaluate --stage internal
python scripts/project.py evaluate --stage analyze --population internal
python scripts/project.py evaluate --stage audit --population internal
python scripts/project.py evaluate --stage report --population internal
```

The evaluator writes to
`results/runtime/frozen/ECE-M202A-Project/output/final_frozen_v13_evaluation/internal/`.
The [saved comparison](internal/comparison.csv) and
[audit](internal/acceptance_audit.json) are available in Git.

## Development experiments

| Experiment | Saved evidence | Reproduce |
| --- | --- | --- |
| Development lookahead sweep | [Lookahead summary](lookahead_validation_summary.json) | [Sweep protocol and command](../docs/lookahead_sweep.md) |
| Compact CNN distillation, normalization, int8 conversion and REFINE | [Encoder metrics](distill/), [refinement curve](distill/ds_w025_refine_curve.png) | [Training, export and evaluation commands](../docs/distillation_refine.md#reproduce) |
| Early controller policy comparisons | [Policy summaries](controller/), [USB-calibrated replay](distill/ds_w0125_window2_controller_replay.json) | [Controller simulation commands](../docs/controller.md#reproduce), [calibrated replay protocol](../docs/controller_usb_replay.md) |
| Nano encoder and PCM profiling | [Board timing and memory evidence](../docs/nano_encoder_benchmark.md) | [Firmware probe commands](../firmware/README.md) |
| Host and model verification | [Testing summary](verification/summary.json), [saved smoke results](verification/fixture-summary.json) | [Verify models](../README.md#2-install-the-frozen-model-and-fixture-assets), [run a desktop replay check](../README.md#3-run-a-desktop-smoke-test) |

The repository contains the saved summaries above. Regenerated evaluation
files use the output paths documented in the README. Raw recordings,
runtime caches and some original research artifacts require separate assets.
Older reports retain their original paths. Use this index to reach the
retained evidence and the current entry points.
