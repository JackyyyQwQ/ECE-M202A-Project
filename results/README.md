# Results

| Evidence | Saved files |
| --- | --- |
| Frozen controller evaluation on 138 internal recordings, desktop replay with hardware-calibrated timing | [Policy comparison](internal/comparison.csv) |
| Frozen Nano and Mac verification over USB | [Physical run audit](physical/final_audit.json) |
| Paired Nano pilot over USB, including failed attempts | [Board runs](physical/batch_replay_pilot.json) |
| Paired Nano pilot over both USB and BLE | [Board runs and aggregate metrics](physical/ble_usb_pilot.json) |
| Earlier reference detector, distillation and timing experiments | [Reference detector](public_eval_summary.json), [distillation results](distill/) and [controller replay](controller/) |

See the [reproduction guide](../README.md#7-reproduce-the-reported-results) for the inputs and commands.
New demo traces are local to `output/web-demo/`. Generated build and runtime
files, full audio and external model assets are ignored by Git.
