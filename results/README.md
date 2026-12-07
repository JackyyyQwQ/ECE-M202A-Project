# Results and reproduction map

Start with [environment and model setup](../README.md#run-and-reproduce) and
[dataset downloads](../data/README.md). Each row identifies the measured
experiment, the saved evidence, and the available reproduction instructions.

## Main results

[Recorded Nano hardware demo (MP4)](artifacts/p13-hardware-demo.mp4)

| Experiment | Saved measurements, tables and figures | Reproduce |
| --- | --- | --- |
| Frozen controller on 138 internal recordings. Desktop replay with hardware-calibrated timing. | [Comparison CSV](internal/comparison.csv), [trade-offs plot](internal/tradeoffs.png), [REFINE effects](internal/refine_effects.png), [acceptance audit](internal/acceptance_audit.json) | [Exact inputs and evaluation commands](../README.md#frozen-controller-evaluation-on-138-internal-recordings) |
| Frozen V1.3 Nano and Mac verification over USB | [Run audit](physical/final_audit.json), [physical delay figure](physical/figures/physical_delays.png), [hardware report](../docs/reports/PHYSICAL_TEST_RESULTS_FINAL.md) | [Original fixture requirements](../README.md#original-adaptive-usb-run) and [public hardware example](../README.md#run-a-paired-hardware-comparison) |
| Paired REPORT and V1.3 on the Nano over USB | [Board runs, including failed attempts](physical/batch_replay_pilot.json) | [Pilot inputs and results](../docs/reports/Batch_replay_pilot.md), [terminal board runner](../README.md#5-run-one-recording-from-terminal) |
| Paired Nano pilot over USB and BLE | [Per-run and aggregate metrics](physical/ble_usb_pilot.json) | [Recording selection and trial order](../docs/reports/BLE_USB_pilot.md), [terminal board runner](../README.md#5-run-one-recording-from-terminal) |
| Pretrained DCASE 2019 and 2023 detectors on 692 official recordings | [Public detector metrics](public_eval_summary.json) | [Checkpoints, scoring and independent recount](../docs/dcase2019_model_comparison.md#evidence-and-reproduction) |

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
