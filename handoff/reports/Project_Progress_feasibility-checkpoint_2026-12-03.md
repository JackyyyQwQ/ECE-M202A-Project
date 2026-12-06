# Catch-up guide: current project progress

Reviewed December 3, 2026. Branch: `feasibility-checkpoint`. Commit: `1cf5eae` (“Keep team handoff private”). Compared with the previously reviewed commit `511a71f` from November 11. Sources are the current repository's code, committed measurements, and documentation; the external PDFs are excluded.

**The project has advanced from offline prototypes to a short, working Nano–laptop replay over USB. The main open question is now whether better decisions can improve timely detection enough to justify waiting or retrieving audio. A learned controller has not yet been implemented.**

This guide supersedes the earlier progress report for the current branch. Historical measurements are verified against committed artifacts, not freshly reproduced on hardware. The local checkout still lacks the audio, reference checkpoint, upstream detector code/cache, and project environment needed to rerun full experiments.

**1. What changed since the earlier review**

| Area | Previously reviewed version | Current branch |
|---|---|---|
| Input normalization | Whole-clip scaling required future information | Retrained students use rolling two-second min/max; implemented on the Nano |
| Encoder deployment | int8 inference in native simulation | Physical Nano measurements, optimized kernels, and five-feature inference |
| Encoder size | Width 0.25, 25,504-byte model | Current USB path uses width 0.125, 17,712-byte model |
| Audio frontend | Not demonstrated on device | PCM → log-mel → normalization → int8 features checked against desktop outputs |
| Ring integration | Synthetic self-test | Paced real-recording samples run through the Nano ring |
| Laptop receiver | Planning README | USB parser, BiGRU inference, event reporting, action selection, and trace scoring |
| REFINE transport | Simulated | PCM retrieval and feature replacement exercised over USB |
| Controller evaluation | Simplified timing and event F1 | Desktop replay calibrated with board/USB measurements, boundary and timely-boundary F1 |
| Statistics | Confidence intervals pending | Paired bootstrap intervals saved for new policy comparisons |
| Main conclusion | Early reporting looked promising in the older setup | Initial adaptive policy loses on timely boundary F1; guarded waiting gives a small development-set gain |

The repository contains several generations of experiments. Older results remain valid descriptions of their settings, but they are not interchangeable with current hardware-path results.

**2. The current pipeline, step by step**

```text
Known PCM recording stored on Nano
       │ replay 256 samples every 16 ms
       ▼
Two-second PCM ring buffer
       │ centered 2048-point FFT; 128 mel bands; 16 ms hop
       ▼
Log-mel + rolling two-second normalization
       │ 56 mel frames per CNN call; reuse 36 and add 20 next time
       ▼
Width-0.125 int8 CNN, using CMSIS-NN
       │ retain five 128-dimensional feature vectors
       ▼
USB: 640 feature bytes per batch, approximately every 320 ms
       ▼
Laptop: dequantize features → frozen DCASE 2023 BiGRU + heads
       ▼
Rule-based controller: REPORT / LOOKAHEAD / REFINE
       ▼
Causal hysteresis → onset/offset reports with audio and report timestamps
```

The audio source is still a known recording replayed from device flash. Live microphone capture and BLE transport are not demonstrated by the committed measurements.

Five features describe five 64 ms intervals, but they arrive together. Thus, a 64 ms feature spacing does not mean a prediction is available after only 64 ms. The CNN needs context, batching adds collection time, and preprocessing, inference, and transport add more delay.

The first emitted feature starts at sample 4,096, or 0.256 s. Evaluation scores reference boundaries only inside emitted feature coverage; the beginning and un-emitted tail are excluded. This is a bounded replay pipeline, not full-coverage streaming evaluation.

Sources: [PCM frontend](ECE-M202A-Project/firmware/tflm_probe/src/pcm_probe.cpp), [paced replay and USB](ECE-M202A-Project/firmware/tflm_probe/src/pcm_replay.cpp), [receiver](ECE-M202A-Project/receiver/usb_detect.py), [desktop replay](ECE-M202A-Project/receiver/replay_controller_eval.py).

**3. Normalization: a previous blocker has been addressed**

The old student input used the minimum and maximum of the entire recording. The current student input uses the extrema over the current and preceding mel frames, up to two seconds of history. Each mel frame contributes a minimum and maximum across its 128 bands; 125 frames cover two seconds.

The implementation computes magnitude-based mel values, converts them with `20 × log10`, clamps to −50…80 dB, and scales using the rolling extrema. The centered FFT still needs future samples, and the CNN still needs future context. These delays are handled by waiting for the required audio; causal normalization does not make the entire encoder zero-lookahead.

The team compared several student normalizations on 916 validation clips:

| Normalization, width 0.25 | Event micro F1, float whole-clip processing |
|---|---:|
| Original whole-clip min/max | 0.3896 |
| Rolling two seconds | 0.3696 |
| Rolling four seconds | 0.3720 |
| Rolling eight seconds | 0.3723 |
| Fixed scaling | 0.3257 |
| Running per-band mean/variance | 0.3402 |

The chosen two-second window trades some accuracy for an input transform that can run as audio arrives. “Whole-clip processing” in this table describes the evaluation mode; the rolling input transform itself uses only its history.

There are also two different REFINE normalization paths. The intermediate `scripts/controller_sim.py` supports past-ten-second scaling using simulated extrema information. The actual USB receiver currently normalizes only the fetched PCM chunk. Its protocol does not transmit rolling mel extrema. Do not assume the intermediate simulation's teacher scaling is deployed.

Sources: [normalization implementation](ECE-M202A-Project/scripts/distill_cnn.py), [normalization experiments](ECE-M202A-Project/docs/distillation_refine.md), [live chunk encoding](ECE-M202A-Project/receiver/usb_detect.py).

**4. Why the encoder changed**

The original width-0.25 model was too slow when deployed naively. Physical Nano measurements drove three changes: optimized kernels, batching, and a narrower student.

| Width-0.25 configuration | Measured CNN time per call | Time available for that output group |
|---|---:|---:|
| Reference kernels, one feature | 2,601.593 ms, one measured call | 64 ms |
| CMSIS-NN, one feature | 155.273 ms median | 64 ms |
| CMSIS-NN, three features | 186.157 ms median | 192 ms |
| CMSIS-NN, five features | 217.102 ms median | 320 ms |

Three features left almost no time for preprocessing. Five looked feasible from CNN timing alone, but adding the frontend brought steady-state width-0.25 processing to 320.708–321.075 ms per 320 ms block, before capture and delivery costs.

The narrower width-0.125 model reduced frontend-plus-CNN time to 280.059–280.609 ms in the fixed PCM profile. That left at least 39.391 ms per block in that short measurement. It has 3,776 parameters; the width-0.25 student has 8,656.

| Student with rolling two-second scaling | int8 model size | Per-frame int8 event micro F1 | Event macro F1 |
|---|---:|---:|---:|
| Width 0.25 | 25,504 bytes | 0.3612 | 0.3184 |
| Width 0.125 | 17,712 bytes | 0.3166 | 0.2083 |

These are offline detector scores with the respective per-frame encoders, not the newer USB boundary metric. Shrinking the encoder improved compute feasibility but caused a meaningful accuracy loss, especially in macro F1.

The deployed release is `models/distill/ds_w0125_window2/student_int8_block5.tflite`. Its metadata records the quantization scale, zero point, sample rate, feature spacing, and SHA-256. The file hash matches that metadata. The block-five model has its own output quantization; it must not use the per-frame model's scale.

The narrow fixed-PCM profile used a 62,660-byte tensor arena with 81,920 bytes reserved. The paced replay probe's linker report is 295,516 bytes flash and 199,352 bytes static RAM, including that particular fixture/checking application. These totals are not the same as the model's 17.7 KB size and should not be generalized to every firmware variant.

Sources: [benchmark report](ECE-M202A-Project/docs/nano_encoder_benchmark.md), [narrow profile](ECE-M202A-Project/results/distill/ds_w0125_window2_block5_pcm_profile.json), [paced probe](ECE-M202A-Project/results/distill/ds_w0125_window2_block5_pcm_paced.json), [narrow accuracy](ECE-M202A-Project/results/distill/ds_w0125_window2_tflite_eval.json), [wider accuracy](ECE-M202A-Project/results/distill/ds_w025_window2_tflite_eval.json), [deployment metadata](ECE-M202A-Project/models/distill/ds_w0125_window2/student_int8_block5.json).

**5. What has actually run on hardware**

The short fixture contains 35,584 samples at 16 kHz: 2.224 seconds. It produces five batches, or 25 features.

- Paced replay through the ring recorded zero missed producer ticks.
- All tested quantized inputs and output features matched their desktop references exactly on this fixture.
- The standalone paced run produced its first batch at 1,132 ms, then batches 320, 320, 321, and 319 ms apart.
- A 4,000-sample read spanning the ring wrap matched the source recording; sample zero correctly expired.
- Concurrent USB feature streaming and a 4,000-sample request both completed correctly.
- The laptop dequantized the features and ran the frozen BiGRU, emitting event boundaries.
- Fixed lookahead, forced refinement, and adaptive action selection were exercised.

A concurrent request took 83.208 ms round trip and 8,344 application bytes. In a paired no-request comparison, it increased the next host batch gap by 61.704 ms. This matters: retrieval can delay future features as well as the frame being refined.

A separate forced 4,096-sample REFINE took 82.462 ms for retrieval and 22.959 ms for host recomputation, totaling 105.421 ms. It changed class probabilities, but changes were mixed; this is evidence that the path works, not that retrieval reliably improves accuracy.

At a nominal one-second deadline, the short adaptive run reported 24 frames directly and refined one. At 1.2 seconds, it used one lookahead and no PCM. Both recorded zero nominal late frames. The one-second adaptive run had the same reported event boundaries as immediate reporting.

The hardware fixture contains only one eligible annotated boundary. It cannot establish broad detection quality. Longer sustained replay, repeated timing measurements, and live microphone capture remain.

Sources: [USB stream measurements](ECE-M202A-Project/results/distill/ds_w0125_window2_pcm_usb_stream.json), [forced REFINE](ECE-M202A-Project/results/distill/ds_w0125_window2_usb_detect_refine.json), [one-second adaptive run](ECE-M202A-Project/results/distill/ds_w0125_window2_usb_detect_adaptive.json), [1.2-second run](ECE-M202A-Project/results/distill/ds_w0125_window2_usb_detect_adaptive_1200ms.json), [fixture scoring](ECE-M202A-Project/results/distill/ds_w0125_window2_usb_fixture_boundary_scores.json).

**6. How the current controller differs from the old one**

The active policy is now a small function in `receiver/controller.py`. It is still hand-written, with no trained controller weights.

For the earliest unreported frame, it measures distance from the current hysteresis threshold: 0.5 for an inactive class and 0.3 for an active class. The smallest distance across classes determines uncertainty.

| Condition, in priority order | Action |
|---|---|
| This frame already waited once | REPORT |
| All class margins are at least 0.15 | REPORT |
| At least 335 ms of slack remains | LOOKAHEAD for one batch |
| At least 125 ms remains, PCM is available, and at least 9,000 budget bytes remain | REFINE |
| Otherwise | REPORT |

The 335 ms and 125 ms estimates include margins over the observed costs. LOOKAHEAD is preferred whenever there is enough time. REFINE retrieves 4,096 samples, or 256 ms, and replaces one feature. Frames are reported in order, and earlier reports are not revised.

The current default budget is 9,000 PCM application bytes per recording, roughly one request. This differs from the old simulation's replenishing kB/s token bucket. The current action window and budget also differ from the earlier ±0.25 s multi-frame refinement experiment.

Sources: [policy](ECE-M202A-Project/receiver/controller.py), [live receiver](ECE-M202A-Project/receiver/usb_detect.py).

**7. The scoring change is important**

Our earlier discussion of event F1 still describes the historical `scripts/lookahead_sweep.py` scorer: one true positive requires the correct class and both event boundaries within tolerance.

The new `receiver/score_usb_traces.py` scores individual boundaries instead:

| Metric | Unit being matched | Conditions |
|---|---|---|
| Historical event F1 | Entire event | Same class; both onset and offset pass |
| New boundary F1 | Individual onset or offset | Same class and boundary type; that boundary passes |
| New timely boundary F1 | Individual onset or offset | Boundary match plus report delivered by annotated boundary time + deadline |

The same timestamp tolerances are used: ±200 ms for onset, and ±max(200 ms, 20% of reference duration) for offset. Matching is one-to-one, with pooled `2TP / (2TP + FP + FN)` afterward. A correct onset can now count even if its event's offset is wrong or outside the covered span.

Example: an annotated onset is at 2.00 s and the predicted onset is 2.15 s. The boundary error passes the 200 ms tolerance. With a one-second deadline, its report must arrive by 3.00 s. A report at 3.10 s counts for ordinary boundary F1 but not timely boundary F1.

The controller measures slack relative to the predicted frame end. That can be later than the annotated boundary, explaining how a run can have zero nominal late frames and still lose timely matches. The 200 ms follow-up guard addresses part of this mismatch; it is not a universal timing guarantee, especially for longer offset tolerances.

Sources: [new scorer](ECE-M202A-Project/receiver/score_usb_traces.py), [historical scorer](ECE-M202A-Project/scripts/lookahead_sweep.py).

**8. What the newest 916-recording evaluation found**

This evaluation runs on the desktop, using the released block-five model and timing assumptions derived from the short board traces. It is not 916 hardware runs. The modeled first batch arrives at 1,146 ms, later batches at 320 ms intervals, and REFINE costs 105.421 ms. It also carries a 61.704 ms contention penalty forward to later batches after retrieval.

| Policy | Timely boundary F1, 1.0 s deadline | Timely boundary F1, 1.2 s deadline |
|---|---:|---:|
| Immediate REPORT | **33.20%** | 35.42% |
| Fixed wait one batch | 10.53% | 28.73% |
| Uncertainty-only REFINE | 29.74% | 35.52% |
| Adaptive, PCM disabled | 30.46% | 31.28% |
| Adaptive, with PCM | 28.25% | 31.47% |

Immediate reporting already averages about 700 ms frame delay. Fixed waiting raises this to about 1,009 ms. The initial adaptive policy therefore spends time that many matched boundaries cannot afford. Its loss against immediate reporting is supported by paired confidence intervals: −4.95 percentage points at one second and −3.94 points at 1.2 seconds.

Ignoring deadlines changes the picture. At one second, adaptive ordinary boundary F1 is 36.21%, versus immediate reporting's 35.68%. It reduces false boundary predictions, but that improvement does not compensate for its delayed reports in the timely metric.

At 1.2 seconds, uncertainty-only REFINE is numerically 0.11 percentage points ahead of REPORT, but its paired interval includes zero. This does not establish a reliable benefit.

Source: [primary replay results](ECE-M202A-Project/results/distill/ds_w0125_window2_controller_replay.json).

**9. Follow-up experiments and what they mean**

**Reserve 200 ms before optional actions.** The replay subtracts a 200 ms guard from the frame's slack before calling the adaptive policy. At 1.2 seconds, guarded adaptive without PCM reaches **35.98% timely boundary F1**, compared with **35.42%** for REPORT. Its gain is **0.56 percentage points**, with a paired 95% interval of **+0.10 to +1.01 points**, and approximately 18 ms additional mean frame delay. At one second, this policy behaves like immediate reporting. Adding PCM gives no statistically clear improvement at 1.2 seconds and hurts at one second. The guard is a replay option; it is not implemented as a live USB receiver option.

**Replace a larger feature span.** With the same 887 requests and the same PCM intervals, replacing all available features in the interval gives 35.80% boundary F1, versus 35.88% for replacing one. The interval on the difference includes zero. This tested replacement width does not show a benefit.

**Retrieve longer PCM.** Increasing context from 256 ms to 448 ms gives 35.63% versus 35.88% boundary F1, while using about 75% more application bytes. This quality-only experiment excludes transfer delay and contention. It does not show an accuracy gain from the longer chunk.

**Select a better request position.** The oracle experiment tries up to six feasible positions per recording, then uses ground-truth labels to select the best trial. With the same 887 requesting clips, it improves boundary F1 from **35.88% to 38.73%**, a **2.85 percentage-point gain**, with interval **+2.49 to +3.22 points**. Allowing it to skip requests achieves nearly the same score with **337 requests**.

This last result is the clearest evidence for better request selection. However, it uses labels, chooses across tested alternatives, and excludes report deadlines and retrieval delay. It is an accuracy headroom experiment, not a trained policy, an exhaustive optimal controller, or a measured online improvement.

Sources: [guard follow-up](ECE-M202A-Project/results/distill/ds_w0125_window2_controller_replay_guard200.json), [span comparison](ECE-M202A-Project/results/distill/ds_w0125_window2_controller_refine_span.json), [context comparison](ECE-M202A-Project/results/distill/ds_w0125_window2_controller_refine_context.json), [position oracle](ECE-M202A-Project/results/distill/ds_w0125_window2_controller_refine_position.json).

**10. What this means for your learned-controller idea**

The repository now provides a working decision interface and a replay environment. The evidence suggests two related learning targets: deciding whether additional processing is worth its time, and selecting where a limited PCM request will be useful. Current uncertainty alone does not capture the value of a retrieval.

The first design decision is whether to learn the full REPORT / WAIT / REFINE policy or start with request-position selection. The latter has a direct oracle experiment to build on; the former must optimize the timely metric and handle sequential effects on the reporting queue and shared byte budget. This is a proposed next step, not implemented progress.

A candidate model could receive current probabilities, active-event state, recent probability changes, remaining slack, buffer lifetime, request cost, and available budget. Its observations must exclude future features, ground truth, and the full-CNN result that would only exist after a request. Deterministic code should continue to enforce valid audio intervals and resource limits.

For training, generate per-decision observations and action outcomes, split by recording, and preserve held-out recordings for policy evaluation. The committed oracle JSON contains aggregate scores and recording names, not a ready-to-train collection of every candidate's state and outcome. The generator would need to save those examples. The development set has already informed several choices, so an improvement on those same clips needs separate validation.

A comparison should include immediate REPORT, the existing adaptive policy, and guarded adaptive without PCM. Match deadlines, feature coverage, model, and communication limits. If selecting REFINE positions, repeat the headroom comparison with real modeled delays and the timely metric before interpreting 38.73% as a deployable target.

**11. Remaining work and limits of the evidence**

- **Longer operation:** prove stable throughput and bounded backlog over recordings longer than the current 2.224 s hardware fixture.
- **Timing calibration:** repeat measurements and map device audio time to host report time more accurately. The USB stream marker is currently an approximate origin.
- **Contention modeling:** the replay keeps a one-time measured penalty on all later scheduled batches; the hardware trace shows some recovery. The model is not a measured delay distribution.
- **Continuous-stream state:** normalization resets per recording, the budget is per recording, and the laptop reruns the BiGRU over all received features. Long-running operation needs explicit state/window and resource handling.
- **Real capture and transport scope:** microphone capture, BLE, and power measurements remain unsupported by the current saved evidence.
- **Accuracy:** the narrower student loses substantial macro F1; the current teacher-chunk normalization and request policy offer limited measured recovery.
- **Evaluation:** current replay excludes boundaries outside emitted coverage. Preserve the distinction between event F1, boundary F1, timely boundary F1, and nominal frame lateness.
- **Controller learning:** no learned policy architecture, training dataset, training runner, or controller checkpoint exists yet.
- **Final evaluation:** freeze the new controller/configuration before final public-set evaluation; the historical reference detector already has public-set scores.

Some documentation is stale. `firmware/README.md` still opens by saying replay/link work is next, while its later sections implement it. `docs/distillation_refine.md` still contains statements that Nano timing is pending. `docs/controller.md` largely describes the older experiment. Prefer implementation and corresponding JSON files, then the newer `docs/nano_encoder_benchmark.md` and `docs/controller_usb_replay.md`.

**12. Where to read and how to resume**

| Read first | Why |
|---|---|
| [architecture](ECE-M202A-Project/docs/architecture.md) | Current division of Nano and laptop work |
| [Nano benchmark](ECE-M202A-Project/docs/nano_encoder_benchmark.md) | Why batching and the narrower encoder were necessary |
| [USB controller evaluation](ECE-M202A-Project/docs/controller_usb_replay.md) | Current policy results and follow-ups |
| [controller.py](ECE-M202A-Project/receiver/controller.py) | The small function a learned controller would replace |
| [usb_detect.py](ECE-M202A-Project/receiver/usb_detect.py) | Live feature ingestion, action execution, and event reports |
| [replay_controller_eval.py](ECE-M202A-Project/receiver/replay_controller_eval.py) | Desktop experiments and oracle generation |
| [score_usb_traces.py](ECE-M202A-Project/receiver/score_usb_traces.py) | Exact boundary/timing scoring rules |
| [receiver guide](ECE-M202A-Project/receiver/README.md) | Reproduction commands and protocol |

The current desktop evaluation entry point is `receiver/replay_controller_eval.py`; `scripts/controller_sim.py` remains the older experimental path. After restoring the project dependencies, validation WAVs/annotations, upstream detector code, and official checkpoint, a small current-path run is:

```bash
cd ECE-M202A-Project
.conda/bin/python -u receiver/replay_controller_eval.py --limit 25
```

The current student and its block-five TFLite export are committed, so retraining that encoder is not required merely to run the replay. Board reproduction additionally needs the firmware toolchain, fixture generation, flashing, and the actual connected Nano, as documented in the receiver and firmware guides.
