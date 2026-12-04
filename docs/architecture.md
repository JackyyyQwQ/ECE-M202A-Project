# Architecture

P13 · Junchi Chen & Wei Zhang · Revised December 3, 2026

**Goal:** measure when waiting for future features or retrieving buffered audio
improves on-time event boundaries, then test whether adaptive selection beats
fixed choices. Design rationale: [proposal](proposal.md).

## Runtime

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

**Detector.** The Nano runs a 17.7 KB int8 distilled depthwise-separable CNN
using CMSIS-NN. It sends five 128-D features every 320 ms, about 2 KB/s of
feature payload. The Mac uses the frozen DCASE 2023 BiGRU and detection heads.

**Actions.** REPORT uses the latest received batch. LOOKAHEAD waits for the
next batch and reruns the BiGRU. REFINE requests 256 ms of PCM, encodes it with
the full CNN, and replaces one feature. Earlier reports stay fixed. The
controller considers confidence, buffer availability, estimated delay, and the
remaining byte budget.

## Execution and timing

| Mode | Device | Laptop | Purpose |
|---|---|---|---|
| Desktop replay | WAV and int8 model with modeled arrival times and ring state | Same BiGRU and detection rules | Compare policies across recordings |
| Zephyr native_sim | Ring-buffer self-test on synthetic samples | None | Check buffer behavior |
| Nano over USB | Paced PCM replay, encoder and 2 s ring | USB receiver and controller | Measure on-target compute and transport |

The Nano streams features with audio sample indices. The receiver requests PCM
by start sample and count. The device distinguishes overwritten samples from
samples that have yet to arrive. Buffer expiry limits retrieval. The reporting
deadline limits when the final decision can be submitted. See the
[USB receiver guide](../receiver/README.md) for the protocol and clock details.

## Evidence and next steps

The physical Nano ran a 2.224 s clip. All 25 features matched the desktop int8
reference. The device streamed the features, served a concurrent PCM request
and exercised all three controller actions with the Mac. The narrower encoder
and frontend took up to 280.6 ms per 320 ms block in the fixed PCM benchmark.
Longer board replay and live microphone capture remain.
[Nano measurements](nano_encoder_benchmark.md)

On 916 validation recordings in desktop replay, immediate reporting beat the
initial adaptive policy on timely boundary F1 at 1.0 s and 1.2 s. In a separate
accuracy-only comparison, using labels to select the best tested PCM location
raised boundary F1 from 35.88% to 38.73% at the same request count. The next
controller experiment tests position selection using only the received batch.
[Replay evaluation](controller_usb_replay.md) · [Team handoff](handoff.md)
