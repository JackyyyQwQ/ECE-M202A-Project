# Nano encoder benchmark

We ran the 25,504-byte int8 encoder on an Arduino Nano 33 BLE Sense with
Zephyr 4.4.2 and TensorFlow Lite Micro. Each probe timed inference on a fixed
int8 input. Calls used 40, 48, or 56 mel frames and retained one, three, or five
interior feature vectors, respectively.
[Build and flash instructions](../firmware/README.md#nano-encoder-measurement).

| Build | Calls | Median (ms) | Max (ms) | CNN time per retained frame¹ (ms) | Flash / static RAM (B) | Arena used / reserved (B) | Results |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Reference, one frame | 1 | 2,601.593 | 2,601.593 | 2,601.593 | 126,532 / 88,760 | 47,076 / 65,536 | [JSON](../results/distill/ds_w025_window2_nano_probe.json) |
| CMSIS-NN, one frame | 5 | 155.273 | 155.303 | 155.273 | 166,672 / 88,760 | 47,172 / 65,536 | [JSON](../results/distill/ds_w025_window2_nano_cmsis_nn.json) |
| CMSIS-NN, three frames | 5 | 186.157 | 186.218 | 62.052 | 166,696 / 105,144 | 55,364 / 81,920 | [JSON](../results/distill/ds_w025_window2_block3_nano_probe.json) |
| CMSIS-NN, five frames | 5 | 217.102 | 217.102 | 43.420 | 166,696 / 105,144 | 63,556 / 81,920 | [JSON](../results/distill/ds_w025_window2_block5_nano_probe.json) |

¹ Median call time divided by retained frames. The outputs of one call become
available together.

CMSIS-NN reduced one-frame inference time by about 16.8× relative to the single
reference run. Both single-frame builds matched all 128 desktop TFLite values.
The three-frame build matched all 384 values for its own quantized export.
The five-frame desktop comparison is pending.

At a 64 ms feature interval, three frames allow 192 ms per call and five allow
320 ms. The observed maximum CNN time leaves 5.782 ms and 102.898 ms available
for other work, respectively. Collecting the additional input adds 128 ms for
the oldest frame in a three-frame group and 256 ms in a five-frame group,
relative to a single-frame group.

## Fixed PCM frontend

The five-frame PCM probe computed log-mel, rolling normalization, and CNN
inference from a development recording in flash. Quantized input and output
matched desktop references exactly in all five blocks. The first block took
503.692 ms to process 56 mel frames and run the CNN. Each subsequent block
computed 20 new mel frames and took 320.708–321.075 ms total, exceeding the
320 ms block interval by 0.708–1.075 ms before capture and feature delivery.
[PCM probe measurements](../results/distill/ds_w025_window2_block5_pcm_probe.json).

With stage timing enabled, the steady-state frontend took 106.262–106.842 ms.
Windowing and FFT accounted for about 68 ms, followed by mel filtering and dB
conversion (about 19 ms), magnitude (about 10 ms), and normalization and
quantization (about 8 ms). The instrumented run again matched every desktop
int8 input and output. Use the earlier probe above for the timing baseline
without stage instrumentation.
[Frontend profile](../results/distill/ds_w025_window2_block5_pcm_profile.json).

On the same recording with stage timing enabled, width 0.125 lowered steady-state
CNN time from about 216.6 ms to 173.8 ms. Frontend plus CNN took 280.059–280.609 ms
per five-frame block, leaving at least 39.391 ms of the 320 ms interval in the
four measured steady-state calls. All int8 inputs and outputs matched the
candidate's desktop reference. On the validation set, the narrower per-frame
int8 model scored 0.3166 micro and 0.2083 macro event F1, versus 0.3612 and
0.3184 for width 0.25.
[Narrower model profile](../results/distill/ds_w0125_window2_block5_pcm_profile.json).

## Paced PCM replay

The width-0.125 probe replayed 35,584 samples at 16 kHz through the two-second
PCM ring on the Nano. All five blocks matched the desktop int8 inputs and
outputs, with zero missed replay ticks. The first block was ready at 1,132 ms
after replay started. The next four completed 320, 320, 321 and 319 ms apart.
The gap between captured samples and the PCM needed for the completed block
held at 2,816 samples while the capture source remained active. A 4,000-sample
read spanning the wrap point matched the recording, and sample zero had expired.

The linker reported 295,516 bytes of flash and 199,352 bytes of static RAM.
This was a 2.224 s fixture with on-device checks. USB delivery, longer runs,
and end-to-end deadline compliance remain to be measured.
[Paced replay measurements](../results/distill/ds_w0125_window2_block5_pcm_paced.json).
