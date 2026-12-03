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

These tests cover CNN invocation. Continuous PCM replay, log-mel processing,
feature delivery, and end-to-end deadline compliance remain to be measured.
