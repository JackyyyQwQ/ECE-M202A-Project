# Controller evaluation with measured USB timing

This development-set experiment compares five policies on 916 labeled
recordings. Each run uses the released width-0.125 int8 CNN, the frozen DCASE
2023 BiGRU, five-feature batches, and chunk-local normalization for REFINE.
The desktop encoder reproduced all 3,200 int8 values from the short hardware
fixture. [Hardware benchmark](nano_encoder_benchmark.md#usb-pcm-retrieval).

Replay assumes the first feature batch arrives at 1,146 ms and later batches
arrive 320 ms apart. A REFINE request costs 105.421 ms including host
recomputation, and adds the measured 61.704 ms contention penalty to scheduled
future batches. The latter holds the penalty constant after a request and
therefore omits the short recovery seen in the hardware trace. The replay
uses a 2 s PCM history and a 9,000-byte PCM wire budget per recording. Timing
is modeled from one board and USB trace pair. It excludes loss, live mic
capture, and clock calibration.

Boundaries match by class and onset or offset. The tolerance is 200 ms for
onsets and the greater of 200 ms and 20% of event duration for offsets. A
match is timely when its report falls within the deadline after the annotated
boundary. Only boundaries inside feature coverage are scored. Bootstrap
intervals resample the same recordings for both compared policies.

| Deadline | Policy | Boundary F1 | Timely boundary F1 | Mean frame delay | PCM wire bytes |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1.0 s | Immediate report | 35.68% | **33.20%** | 700 ms | 0 |
| 1.0 s | Fixed wait one batch | 36.85% | 10.53% | 1,009 ms | 0 |
| 1.0 s | Uncertainty-only REFINE | 35.88% | 29.74% | 755 ms | 7.58 MB |
| 1.0 s | Adaptive, PCM disabled | 36.48% | 30.46% | 719 ms | 0 |
| 1.0 s | Adaptive | 36.21% | 28.25% | 760 ms | 7.44 MB |
| 1.2 s | Immediate report | 35.68% | 35.42% | 700 ms | 0 |
| 1.2 s | Fixed wait one batch | 36.85% | 28.73% | 1,009 ms | 0 |
| 1.2 s | Uncertainty-only REFINE | 35.88% | 35.52% | 755 ms | 7.58 MB |
| 1.2 s | Adaptive, PCM disabled | 37.46% | 31.28% | 765 ms | 0 |
| 1.2 s | Adaptive | 37.28% | 31.47% | 789 ms | 6.44 MB |

Against immediate reporting, adaptive timely boundary F1 fell by 4.95
percentage points at 1.0 s (95% paired interval −5.64 to −4.26) and 3.94 points
at 1.2 s (−4.83 to −3.10). Adaptive audio-frame deadlines were met in the
replay. Matching the annotated boundary can impose an earlier deadline
because the predicted boundary may occur after the annotation and the
controller starts its clock at the end of the predicted frame. Additional
context can also change which boundaries are predicted.

At 1.0 s, adaptive reduced unmatched predictions from 5,861 to 5,419,
which raised boundary F1 even though it matched fewer annotated boundaries
(2,360 versus 2,414). Adding the deadline reduced adaptive matches to 1,841,
versus 2,246 for immediate report.

The hardware fixture contains one eligible annotated boundary. Immediate
reporting and both adaptive runs each scored one timely match with three
unmatched predictions. Those runs verify the transport and live policy
decisions. The 916-recording comparison uses the modeled arrival schedule.
[Replay data](../results/distill/ds_w0125_window2_controller_replay.json) ·
[Short hardware fixture scoring](../results/distill/ds_w0125_window2_usb_fixture_boundary_scores.json).

## Timing guard follow-up

On the same 916 recordings, an exploratory variant reserves 200 ms of the
reported frame's slack before allowing a wait or REFINE. The guard is the
onset matching tolerance. This experiment leaves the scoring deadline and
the live USB policy unchanged.

| Deadline | Policy | Timely boundary F1 | Mean frame delay | PCM wire bytes |
| ---: | --- | ---: | ---: | ---: |
| 1.0 s | Immediate report | 33.20% | 700 ms | 0 |
| 1.0 s | Guarded adaptive, PCM disabled | 33.20% | 700 ms | 0 |
| 1.0 s | Guarded adaptive | 29.91% | 748 ms | 7.39 MB |
| 1.2 s | Immediate report | 35.42% | 700 ms | 0 |
| 1.2 s | Guarded adaptive, PCM disabled | 35.98% | 719 ms | 0 |
| 1.2 s | Guarded adaptive | 35.63% | 760 ms | 7.44 MB |

At 1.2 s the guarded policy without PCM gained 0.56 percentage points over
immediate report (95% paired interval +0.10 to +1.01) and added about 18 ms
of mean frame delay. The guarded policy with PCM gained 0.21 points
(−0.31 to +0.68) and spent 7.44 MB of PCM traffic across the collection.
These are development results from a follow-up prompted by the primary
comparison. The guarded policy without PCM is the candidate for subsequent
hardware and held-out verification.
[Guard follow-up data](../results/distill/ds_w0125_window2_controller_replay_guard200.json).

## Accuracy before reporting deadlines

The fixed policies do not use the deadline to choose an action. Ignoring
report times gives the same boundary scores at both deadlines.

| Policy | Boundary micro F1 | Matched | Unmatched predictions | Missed annotations |
| --- | ---: | ---: | ---: | ---: |
| Immediate report | 35.68% | 2,414 | 5,861 | 2,842 |
| Fixed wait one batch | 36.85% | 2,181 | 4,399 | 3,075 |
| Uncertainty-only REFINE | 35.88% | 2,409 | 5,763 | 2,847 |

Waiting improved pooled F1 by reducing unmatched predictions, with fewer
matched annotations. The one-request REFINE policy showed a 0.20 percentage
point gain. It used the ring and byte limits from the replay above. This
small change does not establish a reliable benefit from that REFINE policy.

### One feature versus the available PCM span

On the same 916 clips, both uncertainty-only REFINE variants requested the
same 887 intervals of 4,096 PCM samples. Each used 7,579,475 application
bytes. The wider replacement updated 2,985 features, or 3.37 per request on
average. It updated any feature in the requested interval whose batch had
arrived, without revising earlier reports.

| Policy | Boundary micro F1 | Matched | Unmatched predictions | Missed annotations |
| --- | ---: | ---: | ---: | ---: |
| Immediate report | 35.68% | 2,414 | 5,861 | 2,842 |
| REFINE, replace one feature | 35.88% | 2,409 | 5,763 | 2,847 |
| REFINE, replace the available span | 35.80% | 2,409 | 5,794 | 2,847 |

Span replacement changed boundary F1 by −0.08 percentage points versus
single-feature replacement (95% paired interval −0.43 to +0.27). The
comparison holds the PCM segment and chunk-local normalization fixed. It
measures replacement width within a 256 ms request.
[Paired replacement experiment](../results/distill/ds_w0125_window2_controller_refine_span.json).

### 256 ms versus 448 ms of PCM context

Both variants selected the same 887 frames across the 916 recordings and
replaced only the selected feature. The longer interval had to be available
for either variant to act. The BiGRU saw the same batches in both runs.
Report timing was excluded from the comparison and the replay added no
PCM transfer delay or contention. Both variants used chunk-local min/max.

| Policy | Boundary micro F1 | Matched | Unmatched predictions | PCM wire bytes (estimated) |
| --- | ---: | ---: | ---: | ---: |
| Immediate report | 35.68% | 2,414 | 5,861 | 0 |
| REFINE, 256 ms | 35.88% | 2,409 | 5,763 | 7,579,475 |
| REFINE, 448 ms | 35.63% | 2,403 | 5,831 | 13,247,123 |

The 448 ms variant changed F1 by −0.25 percentage points versus 256 ms
(95% paired interval −0.58 to +0.05) and used about 75% more bytes.
Lengthening this request did not show an accuracy benefit in this test.
[Paired context experiment](../results/distill/ds_w0125_window2_controller_refine_context.json).

### Does choosing a different request position help?

This desktop replay tests up to six positions per recording where a 256 ms
PCM request would fit the modeled ring buffer and the byte budget. It includes
the first eligible position below the uncertainty threshold and spreads the
other trials across the eligible frames. Each trial replaces one feature and
preserves earlier reports. All trials have the same feature arrival schedule.
The evaluation omits deadline checks and the cost of waiting for the PCM.

The position oracle uses the labels to pick the trial with the highest F1
for each recording. The matched-request comparison lets it change only the
position in recordings where the uncertainty policy sent a request. A second
comparison also lets the oracle skip a request or make one on a different
recording. The oracle scores describe the trials on this development set.

| Policy | Boundary micro F1 | Matched | Unmatched predictions | Requests | PCM wire bytes (estimated) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Immediate report | 35.68% | 2,414 | 5,861 | 0 | 0 |
| Uncertainty-only REFINE | 35.88% | 2,409 | 5,763 | 887 | 7,579,475 |
| Position oracle, same requesting clips | 38.73% | 2,527 | 5,266 | 887 | 7,576,149 |
| Position oracle, optional request | 38.73% | 2,527 | 5,265 | 337 | 2,879,104 |

The same-request oracle gained 2.85 percentage points over uncertainty-only
REFINE (95% paired interval +2.49 to +3.22). Clip-level F1 improved on 208
recordings. Selecting better positions recovered 118 more boundaries and
removed 497 unmatched predictions. The same-request policies fetched identical
PCM payload sizes. Protocol headers account for the small wire-byte difference.
The 5,496 trials show room to improve request placement with the current
encoder. Reaching that accuracy online would require a selector that works
from the features and buffer state available before retrieval.
[Position experiment data](../results/distill/ds_w0125_window2_controller_refine_position.json).
