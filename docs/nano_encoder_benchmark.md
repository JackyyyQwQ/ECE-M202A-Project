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
This was a 2.224 s fixture with on-device checks.
[Paced replay measurements](../results/distill/ds_w0125_window2_block5_pcm_paced.json).

## USB PCM retrieval

After replay ended, the Mac requested 4,000 samples across the ring wrap
point. All samples matched the recording. The request took 84.525 ms round
trip and used 8,345 application bytes, including 8,000 PCM payload bytes.
Expired and future requests returned their expected statuses in about 3 ms.
This is one successful retrieval with a read-only ring and excludes host CNN
inference. Retrieval during concurrent capture and feature streaming remains
to be measured.
[USB probe measurements](../results/distill/ds_w0125_window2_pcm_usb_probe.json).

During paced replay and feature streaming, a 4,000-sample request took
83.208 ms round trip and used 8,344 application bytes. The Mac verified all
PCM samples and all five feature batches. The first gap after the request
was 381 ms on the board and 382.008 ms at the host. Later host gaps were
311.708–316.503 ms. With the same firmware and no PCM request, the first gap
was 321 ms on the board and 320.304 ms on the host. In this pair of runs the
request coincided with a 60 ms increase on the board and a 61.704 ms increase on
the host. Both runs verified all five batches. Repeated runs are needed to
estimate the distribution of this delay.
[Concurrent USB measurements](../results/distill/ds_w0125_window2_pcm_usb_stream.json) ·
[No-request control](../results/distill/ds_w0125_window2_pcm_usb_stream_no_request.json).

The Mac also ran the frozen BiGRU on all 25 board features and reported event
transitions from the USB stream. Host inference took 13.985 ms for the first
batch and 1.083–1.553 ms for the next four. The event predictions from this
short fixture are a functional check.
[Immediate-report run](../results/distill/ds_w0125_window2_usb_detect_report.json).

Waiting one additional feature batch also processed all 25 features. The
first reported boundary was 312.520 ms later on the Mac. The first annotated
speech onset is at 1.637 s. The nearby predicted onset shifted from 1.536 s
with immediate reporting to 1.472 s with fixed lookahead, increasing the
absolute error from 101 ms to 165 ms. This is a single short replay.
[Fixed-lookahead run](../results/distill/ds_w0125_window2_usb_detect_lookahead1.json).

A forced REFINE request fetched 4,096 samples and used 8,536 application
bytes. The round trip took 82.462 ms and the host mel, CNN and BiGRU
recomputation took another 22.959 ms. Replacing one feature suppressed the
selected alarm score from 0.2671 to 0.0779. It also moved an already
spurious speech onset earlier and produced a late Frying onset, a class
that immediate reporting missed on this fixture. The PCM chunk used its own
min/max scaling. This run validates the action path and illustrates mixed
prediction changes on one clip.
[Live REFINE run](../results/distill/ds_w0125_window2_usb_detect_refine.json).

The adaptive policy with a nominal 1 s deadline reported 24 frames directly
and refined one frame. It used 8,555 PCM application bytes and recorded zero
nominal late frames. The refined speech score moved from 0.4080 to 0.4107.
The reported event boundaries were identical to the immediate-report run.
This clip did not show a boundary improvement from the adaptive policy.
[Adaptive run](../results/distill/ds_w0125_window2_usb_detect_adaptive.json).

At 1.2 s, the adaptive policy chose lookahead instead of refining sample
14,336. It sent no PCM and recorded zero nominal late frames under the new
deadline. The predicted offset of the early, unannotated speech segment moved
from 1.024 s to 0.960 s. The host reported that offset 219.265 ms later than
in the 1 s run. This demonstrates the effect of changing the deadline on
action selection, latency and bytes for this fixture.
[Adaptive run at 1.2 s](../results/distill/ds_w0125_window2_usb_detect_adaptive_1200ms.json).
