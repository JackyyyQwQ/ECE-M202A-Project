# Architecture

P13 · Junchi Chen & Wei Zhang · Revised November 11, 2026

**Goal:** measure when waiting for future features or retrieving buffered audio
improves on-time event boundaries, then test whether adaptive selection beats
fixed choices. Design rationale: [proposal](proposal.md).

## Intended runtime

```text
Nano + Zephyr                              Laptop + Python
mic / paced replay -> PCM ring buffer
                   -> log-mel -> compact CNN --features--> 2023 BiGRU + heads
                                                              |
                                                          controller
                             +--------------------------------+-------------+
                             |                                |             |
                          REPORT                          LOOKAHEAD       REFINE
                     window ends now               wait L s, rerun     request PCM,
                                                   bounded BiGRU     full CNN on it
                             +--------------------------------+-------------+
                                                              |
                                                     event + onset/offset
```

**Detector.** The official DCASE 2023 CNN+BiGRU (16 kHz, 128-mel, 64 ms frames)
is the reference; it runs without training. Its full CNN (70.1 M MAC/s of
convolutions) is too large for the Nano's Cortex-M4F, so the Nano runs a distilled
depthwise-separable CNN that reproduces the reference CNN's 128-D frame features
(~2 KB/s at int8; 1.26 M MAC/s whole-clip, 13.5 M MAC/s per-frame, 25.5 KB int8 model,
48 KB TFLM arena). The BiGRU
and output heads are reused unchanged on the laptop.

**Actions.** REPORT uses a window ending at the current frame (no future context).
LOOKAHEAD waits L seconds for later features and reruns the BiGRU on the bounded
window; only features that have actually arrived may be used. REFINE requests a
PCM interval before it is overwritten and replaces the compact features for that
interval with the full CNN's features. The first controller version chooses one
action per candidate, using only pre-action information.

## Execution and timing

| Mode | Device | Laptop | Purpose |
|---|---|---|---|
| Offline | Python, recorded WAV | Python paths | Quality vs lookahead and evidence value |
| Simulation (in progress) | Zephyr native_sim; ring buffer done, replay next | Python receiver (next) | Buffer and protocol integration |
| Hardware (encoder probe tested) | Nano mic or paced replay | Same receiver over USB | Real runtime, memory, transfer |

Native_sim does not measure Cortex-M execution time, radio performance or energy.

Audio is 16 kHz mono PCM16. Planned messages: `FEATURE(sequence, sample interval,
values)`, `AUDIO_REQUEST(id, start_sample, count)`, `AUDIO_RESPONSE(id, status,
PCM)`, with half-open sample intervals and status distinguishing available,
overwritten and not-yet-recorded samples. Waiting, feature/PCM transfer, queueing
and inference all consume reporting time; waiting also shortens the remaining
buffer lifetime of the audio REFINE would need. Buffer expiry and the reporting
deadline are separate constraints; define deadline anchors and clock mapping first.

## Evidence and next steps

On the 692-recording DCASE2019 public evaluation set with full-clip context, the
2023 model reaches 70.87% frame F1 and 40.52% event macro F1 (2019 cross-check:
61.90% / 28.37%, reproducing its published 29.0% filtered score). These are
offline upper references; see [detector evaluation](dcase2019_model_comparison.md).
Simulated online on 916 validation clips with causal hysteresis, event F1 (micro)
is 0.229 at L = 0, 0.339 at 0.5 s, 0.374 at 2 s and 0.422 with the full clip
([lookahead sweep](lookahead_sweep.md)). The distilled encoder keeps 98.8% of that
full-clip score at 1/7 the MACs; a 56x cheaper int8 version runs in TFLM
([encoder](distillation_refine.md)). With it, a rule-based controller that reports
confident frames early, waits otherwise and REFINEs as a last resort cuts mean delay
by 40-45% at equal or better event F1 ([controller](controller.md)).
An earlier custom CNN + causal GRU with a 200 ms refiner did not beat a
context-only control ([feasibility](feasibility.md)).

Next: (1) significance tests and the deadline choice on development data; (2) request
protocol and laptop link; (3) connect paced PCM replay to the ring buffer and
measure sustained throughput; (4) use measured link round trips in the controller. Tune only on
development data; score the public set once per frozen configuration. Minimum
hardware target: Nano + laptop over USB, with paced replay as microphone fallback.

On the Nano, CMSIS-NN took 155.3 ms for one retained feature, 186.2 ms for three,
and 217.1 ms for five. All three retained outputs matched their desktop references
in the three-feature probe. Five features leave 102.9 ms per 320 ms interval
for preprocessing and I/O, with 256 ms of extra input wait for the oldest frame.
With preprocessing included on a fixed PCM clip, the narrower model ran in at
most 280.6 ms per five features and matched all desktop int8 outputs. Paced
replay, capture and end-to-end transfer timing remain to be verified.
[Nano measurements](nano_encoder_benchmark.md).
