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

Use a fresh checkout and the [Mac environment and verified models](../README.md#run-and-reproduce).
The historical table also requires two inputs from outside Git.

1. **Exact audio and labels.** Install the two pinned TSVs using the metadata
   commands in the [data guide](../data/README.md#official-desed-public-evaluation-recordings).
   The public audio archive is optional for this workflow. Place the 138
   matching internal WAVs under `data/raw/dcase2019_validation_youtube/wav/`,
   or try the [development downloader](../data/README.md#real-development-recordings).
   Run `python scripts/verify_controller_split.py` and continue when it prints
   `PASS`. The split manifest identifies each required filename and SHA-256.
2. **Original comparator outcomes.** Obtain
   `p13-evidence-2026-12-05.tar.gz` from the team. The original 30
   comparator outputs and their hashes are in the [evidence manifest](../configs/artifacts/evidence.json).
   Extract just these inputs for a fresh replay. Installing the whole evidence
   bundle in this checkout would also supply completed V1.3 outputs, which the
   evaluator reuses on resume.

```bash
evidence=/path/to/p13-evidence-2026-12-05.tar.gz
printf '%s  %s\n' 'b67686f4f24d4ea9576d93c70ba8020856937ed81ba0a97a1e34ed73bc55312a' "$evidence" | shasum -a 256 -c - &&
  mkdir -p results/internal/evidence/legacy &&
  tar -xzf "$evidence" -C results/internal/evidence/legacy --strip-components 3 'output/final_evaluation/test'
```

The team has local copies of the evidence and matching WAVs. Grader access
to these restricted materials is pending. Without them, the committed CSV,
figures and audit remain available, and the public replay uses separate inputs.

With the split and evidence verified, run from the repository root:

```bash
python scripts/project.py evaluate --stage internal
python scripts/project.py evaluate --stage analyze --population internal
python scripts/project.py evaluate --stage audit --population internal
python scripts/project.py evaluate --stage report --population internal
```

Under `results/runtime/frozen/ECE-M202A-Project/output/final_frozen_v13_evaluation/internal/`,
compare `analysis/all138/comparison.csv` with the [saved comparison](internal/comparison.csv)
and `acceptance_audit.json` with the [saved audit](internal/acceptance_audit.json).
Expect 1,242 new V1.3 recording-policy runs, 4,140 reused comparator runs and
an audit of 179,055 V1.3 decisions. Measured host CPU timings can vary. The
generated report is `results/runtime/frozen/Controller_V1_3_Final_Internal_Evaluation.md`.

## Development experiments

| Experiment | Saved evidence | Reproduce |
| --- | --- | --- |
| Development lookahead sweep | [Lookahead summary](lookahead_validation_summary.json) | [Sweep protocol and command](../docs/lookahead_sweep.md) |
| Compact CNN distillation, normalization, int8 conversion and REFINE | [Encoder metrics](distill/), [refinement curve](distill/ds_w025_refine_curve.png) | [Training, export and evaluation commands](../docs/distillation_refine.md#reproduce) |
| Early controller policy comparisons | [Policy summaries](controller/), [USB-calibrated replay](distill/ds_w0125_window2_controller_replay.json) | [Controller simulation commands](../docs/controller.md#reproduce), [calibrated replay protocol](../docs/controller_usb_replay.md) |
| Nano encoder and PCM profiling | [Board timing and memory evidence](../docs/nano_encoder_benchmark.md) | [Firmware probe commands](../firmware/README.md) |
| Host and model verification | [Testing summary](verification/summary.json), [saved smoke results](verification/fixture-summary.json) | [Verify models](../README.md#2-install-the-frozen-model-and-fixture-assets), [run a desktop replay check](../README.md#3-run-a-desktop-smoke-test) |

The historical encoder-width comparison used 916 recordings. The recovered
development collection has 915. An exact rerun requires the original
`Yw4-k89IIsLw_160.000_170.000.wav` as well. The per-frame INT8 scores are
available in the [width-0.125 result](distill/ds_w0125_window2_tflite_eval.json)
and [width-0.25 result](distill/ds_w025_window2_tflite_eval.json). The
138-recording controller comparison above uses its own verified inventory.

The repository contains the saved summaries above. Regenerated evaluation
files use the output paths documented in the README. Raw recordings,
runtime caches and some original research artifacts require separate assets.
Older reports retain their original paths. Use this index to reach the
retained evidence and the current entry points.
