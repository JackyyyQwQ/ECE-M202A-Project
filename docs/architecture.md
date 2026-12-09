# System architecture

The Nano and Mac jointly detect sound events and report when they start and end.
Sample indices connect the board’s feature packets, buffered audio and the
receiver’s predictions. The final demonstration uses finite prerecorded audio.

```text
Nano 33 BLE Sense / Zephyr                         Mac / Python
16 kHz mono PCM ─┬─ 2 s PCM ring ←── READ ──────── controller
                 └─ log-mel → int8 CNN ── USB or BLE ──→ frozen BiGRU → event scores
                    PCM from ring ─────── USB or BLE ──→ large CNN → replace feature
```

## Nano

The frontend computes 128 log-mel bands and scales them with the min and max
over the most recent two seconds. The width-0.125 distilled CNN runs with
TensorFlow Lite Micro and CMSIS-NN. Every 320 ms it emits five timestamped
128-dimensional int8 features. The PCM ring independently holds the latest
32,000 samples. Reads specify a start sample and count, so an expired request
can be distinguished from one for audio that has yet to arrive.
[Encoder measurements](nano_encoder_benchmark.md)

## Mac

The frozen DCASE 2023 BiGRU runs on received features. A frozen 61→128→128→3
MLP scores three actions and the receiver masks unavailable choices. REPORT
commits the current prediction. WAIT allows another batch to arrive. REFINE
retrieves 4,096 buffered samples and uses the full CNN to recompute one feature
before rerunning the detector. The receiver commits boundaries in order.
The frozen protocol uses a 2,000 ms frame deadline and a 9,000-byte PCM budget
per session. [Final design](reports/FINAL_DESIGN_FREEZE.md)

## Evaluation

| Environment | What it establishes |
|---|---|
| Zephyr native_sim | Ring reads, wraparound and expiry on known input |
| Desktop replay | Policy accuracy across labeled recordings with USB-calibrated timing |
| Nano + Mac | Device compute time, actual feature arrival, PCM retrieval and reporting delay. The original fixtures used USB. The later paired pilot measured both USB and BLE. |

The frozen internal comparison uses 138 recordings. The later batch firmware
uses USB for power, fixture upload and reset. It runs each policy on the same
PCM. During a BLE session, the timed feature packets, PCM requests and replies
travel over BLE. Live microphone capture and indefinite streaming remain future work.
[Internal evaluation](reports/Controller_V1_3_Final_Internal_Evaluation.md) ·
[Batch pilot](reports/Batch_replay_pilot.md) · [USB/BLE pilot](reports/BLE_USB_pilot.md)
