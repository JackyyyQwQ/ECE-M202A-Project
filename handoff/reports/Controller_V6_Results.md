# Controller V6 results

Causal observation study · frozen REPORT/WAIT backbone · 2,000 ms · 9,000 bytes

**Completed:** five input configurations, three seeds each, training-only labels/scalers, causal feature reconstruction and perturbation checks, 15 BCE classifier fits, 60 complete validation controller operating points, matched V2/V5/uncertainty/random controls, an exploratory combination, and preservation audit. No internal-test or reserved public-evaluation recording was accessed.

**Decision: do not proceed to full policy optimization yet.** No richer representation consistently improves both prediction quality and actual causal performance across the three seeds under the declared gate. The five-frame history does not justify a three-/nine-frame extension, so those fits were not launched. No architecture or reward-coefficient sweep was performed.

The findings are mixed rather than uniformly negative. V6-2 (already-arrived subsequent compact features) improves traffic-averaged timely F1 by **0.50 percentage points** relative to V6-0, but lowers candidate average precision in all three seeds. V6-3 (temporal predictions) raises mean average precision from **14.80% to 15.25%** and helps at low traffic, but loses F1 at 90% requesting traffic and does not improve AP in every seed. The combined V6-4 inputs do not resolve this mismatch.

**Context from V2–V5**

V2 found substantial single-refinement oracle headroom but weak regression-based acquisition. V3’s unified ranker favored REPORT under a delay-heavy reward. V4 corrected that reward ordering without establishing robust refinement improvements. V5 optimized recording-level expected counts directly; its accuracy-only gate reached 38.41% validation F1 with high traffic, roughly matching uncertainty retrieval at similar traffic and remaining below guarded no-PCM. V6 isolates whether better causal observations make the useful opportunities easier to identify, using one shared BCE protocol rather than another reward change.

**Input definitions and available information**

Every configuration retains the original 190 inputs: 61 environment/hysteresis/probability/timing values, 128 standardized current compact CNN features, and current frame-start time divided by fixed ten seconds. Additional inputs are appended; the 190 values and their original training-only scaler are unchanged. Frame spacing is 64 ms. Masks are binary, and unavailable normalized feature values are zero.

| Variant | Dimensions | Added inputs | Parameters |
|---|---:|---|---:|
| V6-0 | 190 | None; existing 190-dimensional observation. | 41,089 |
| V6-1 | 706 | Compact vectors at offsets −1, −2, −3, −4, each with a mask. Together with current compact input this is a five-frame window. | 107,137 |
| V6-2 | 706 | Compact vectors at offsets +1, +2, +3, +4, each with a mask requiring frame+offset < 5×received_batches at this decision. | 107,137 |
| V6-3 | 341 | Same-frame probabilities and current-minus-old differences at the previous three observed prefixes (3×[10+10+mask]); probabilities of four preceding and four subsequent frames at the current observed prefix (8×[10+mask]). | 60,417 |
| V6-4 | 857 | Temporal prediction additions from V6-3 plus five-frame compact history from V6-1, selected after independent comparison. | 126,465 |

The laptop caches retain original compact vectors and unrefined Model 2 predictions keyed by received-prefix count. V2 saved each exact decision frame, received prefix, clock and history identity. Those values reconstruct the observations without regenerating any refinement outcome or invoking new audio inference. Runtime accessors reject unreceived frames/prefixes and never read large-CNN replacements. All full controller replays build their features from the actual environment state, rather than looking up an input by a future request decision.

A later audio frame is admissible only when its compact packet has already arrived at the current reporting decision. It is not a future unreceived feature. Similarly, a prior same-frame probability is available only if that frame already existed in an earlier received prefix. No labels, branch outcomes, candidate count, remaining recording duration or new Nano messages enter the MLP.

| Added information | Training availability | Validation availability |
|---|---:|---:|
| Compact at frame−4 | 97.21% | 97.20% |
| Compact at frame+1 | 90.47% | 90.35% |
| Compact at frame+2 | 75.23% | 75.23% |
| Compact at frame+3 | 57.19% | 57.50% |
| Compact at frame+4 | 37.88% | 38.37% |
| Same-frame probability at previous prefix | 17.89% | 18.38% |
| Same-frame probability two prefixes earlier | 0.00% | 0.00% |
| Same-frame probability three prefixes earlier | 0.00% | 0.00% |

The frozen backbone exposes at most one earlier same-frame revision at these decision states. The two older revision blocks are entirely masked, not synthesized using future or replacement predictions. Their zero-valued slots are retained in the declared schema; they add no information in this dataset.

For each appended numeric dimension, mean and standard deviation are fit only on training candidates where its group is available, with standard-deviation floor 1e−6. Missing entries do not influence the fit. Masks remain 0/1, and unavailable normalized values are reset to zero. Combined inputs reuse the independently fitted component scalers. The audit recomputes these statistics and confirms exact equality. Constant/unavailable blocks are documented rather than treated as observed data.

**Training labels and shared classifier protocol**

The no-refinement training baseline has TP/FP/FN = **1601/3507/2018**, pooled timely F1 **36.69%**. For a candidate, let δ=(δTP,δFP,δFN) be its saved complete REFINE outcome minus its never-REFINE outcome. The binary label is positive exactly when F1(Ctrain+δ)>F1(Ctrain). The same training reference defines validation labels; validation totals do not calibrate the target.

The implementation uses the exact integer sign:

```text
Dtrain = 2 TP_train + FP_train + FN_train
positive iff 2 δTP Dtrain − 2 TP_train (2 δTP + δFP + δFN) > 0
```

The unchanged source-group partitions contain 639 training and 137 validation recordings from the existing real development corpus; synthetic recordings are not added. There are 6,197 positives among 91,695 training candidates (6.76%), and 1,531 among 19,580 validation candidates (7.82%). These are accuracy labels, not positive old-reward labels. Byte charges and complete reporting delays remain in the outcome tables for evaluation but do not enter the loss, label or input. Neither validation nor test outcomes enter the training buffer.

All variants use input→128→128→1, ReLU hidden activations, unweighted binary cross-entropy with logits, Adam 1e−4, batch 256, at most 30 epochs and five stale validation-AP epochs. Each unique legal candidate appears once per shuffled epoch; there is no oversampling or positive-class weight. Seeds are 2026/2027/2028. Input dimensions change the first-layer parameter count, but the hidden architecture and optimization protocol stay fixed.

Checkpoint selection uses pooled validation **average precision**, the step-integral form of PR-AUC, then lower BCE and earlier epoch. Trapezoidal PR area is also reported. It does not select a checkpoint by causal F1 or by a favorable request threshold. Small pilots used 12 training/four validation recordings and two epochs for each independent input configuration.

| Variant | Seed | Epochs / selected | AP | Trapezoidal PR-AUC | Precision / recall at 0.5 |
|---|---:|---:|---:|---:|---:|
| V6-0 | 2026 | 13 / 8 | 14.71% | 14.68% | — / 0.00% |
| V6-0 | 2027 | 11 / 6 | 14.64% | 14.60% | — / 0.00% |
| V6-0 | 2028 | 7 / 2 | 15.03% | 14.97% | — / 0.00% |
| V6-1 | 2026 | 7 / 2 | 14.27% | 14.22% | — / 0.00% |
| V6-1 | 2027 | 6 / 1 | 14.25% | 14.20% | — / 0.00% |
| V6-1 | 2028 | 6 / 1 | 13.55% | 13.49% | — / 0.00% |
| V6-2 | 2026 | 15 / 10 | 13.47% | 13.43% | 0.00% / 0.00% |
| V6-2 | 2027 | 14 / 9 | 14.25% | 14.21% | — / 0.00% |
| V6-2 | 2028 | 7 / 2 | 13.68% | 13.62% | — / 0.00% |
| V6-3 | 2026 | 6 / 1 | 14.60% | 14.55% | — / 0.00% |
| V6-3 | 2027 | 14 / 9 | 15.13% | 15.08% | 14.29% / 0.13% |
| V6-3 | 2028 | 21 / 16 | 16.02% | 15.98% | 12.50% / 0.20% |
| V6-4 | 2026 | 6 / 1 | 14.52% | 14.47% | — / 0.00% |
| V6-4 | 2027 | 6 / 1 | 14.51% | 14.46% | — / 0.00% |
| V6-4 | 2028 | 6 / 1 | 13.69% | 13.64% | — / 0.00% |

**Prediction quality versus retrospective recording ranking**

The following ranking measures inspect all eligible positions of a recording after it has finished. They are diagnostics of the score representation, not deployable selection rules. Macro AP, top-one hit rate and NDCG@5 are calculated on the 91 validation recordings containing a positive option. Continuous relevance is the nonnegative marginal F1 gain against the fixed training reference. Regret and rank correlations are retained in the machine-readable files.

| Variant | Candidate AP mean ± SD | Within-positive-record AP mean | Top-one positive hit rate | NDCG@5 |
|---|---:|---:|---:|---:|
| V6-0 | 14.80 ± 0.21% | 23.82% | 22.34% | 17.43% |
| V6-1 | 14.02 ± 0.41% | 27.24% | 31.14% | 24.02% |
| V6-2 | 13.80 ± 0.41% | 23.17% | 20.51% | 15.95% |
| V6-3 | 15.25 ± 0.71% | 26.22% | 25.27% | 19.81% |
| V6-4 | 14.24 ± 0.47% | 27.59% | 31.87% | 23.89% |

The five-frame history and the combination improve retrospective within-recording ranking, despite lowering global AP. The subsequent-feature variant improves causal F1 despite lower AP and weaker top-one ranking. These differences show why candidate ranking, eventual best-position selection and the first-threshold-crossing policy must be evaluated separately.

![Prediction quality](ECE-M202A-Project/output/controller_v6/prediction_quality.png)

![Precision recall](ECE-M202A-Project/output/controller_v6/precision_recall.png)

**Causal gates and traffic calibration**

At deployment the gate chooses the first legal opportunity with sigmoid score strictly above one global threshold. Otherwise the frozen V1 backbone chooses REPORT/WAIT. After the single request, REFINE is unavailable and the same backbone completes the recording. No recording-wide argmax or future score is used online.

For each model and desired rate r∈{25%,50%,75%,90%}, the target is r×137×8,555 wire bytes, using the median single-request charge from training only. Calibration considers midpoints between validation recording-maximum scores and chooses the threshold with closest total wire traffic; ties prefer fewer bytes and a larger threshold. F1, labels and gains are not consulted. Recording maxima are used only to choose this fixed validation operating point; they are not model inputs or per-recording runtime decisions. Integer requests and framing differences prevent exact byte equality, so actual totals are reported.

| Policy | 25% timely F1 mean ± SD | 50% | 75% | 90% |
|---|---:|---:|---:|---:|
| V6-0 | 37.55 ± 0.37 | 37.66 ± 0.41 | 37.55 ± 0.40 | 37.57 ± 0.02 |
| V6-1 | 37.89 ± 0.32 | 37.90 ± 0.12 | 37.63 ± 0.15 | 37.52 ± 0.03 |
| V6-2 | 38.05 ± 0.24 | 38.13 ± 0.19 | 38.15 ± 0.23 | 37.99 ± 0.12 |
| V6-3 | 38.35 ± 0.12 | 38.22 ± 0.24 | 37.74 ± 0.15 | 37.17 ± 0.14 |
| V6-4 | 37.95 ± 0.19 | 37.80 ± 0.22 | 37.49 ± 0.07 | 37.45 ± 0.09 |
| V2-A-190 | 37.81 ± 0.02 | 37.81 ± 0.08 | 37.63 ± 0.24 | 37.75 ± 0.18 |
| V2-B-190 | 37.81 ± 0.01 | 37.92 ± 0.16 | 37.78 ± 0.10 | 37.49 ± 0.03 |
| V5-accuracy | 37.65 ± 0.04 | 37.87 ± 0.09 | 37.48 ± 0.04 | 38.17 ± 0.33 |
| V5-communication | 37.83 ± 0.05 | 37.65 ± 0.07 | 37.56 ± 0.05 | 37.73 ± 0.32 |

F1 entries are percentages; SD is the sample standard deviation across the three training seeds. V2/V5 curves use their frozen selected checkpoints with thresholds recalibrated by the same traffic rule, not retraining. V2 regression scores receive a monotonic sigmoid for a common threshold representation, preserving score order and first crossing. The originally selected baseline policies are listed separately below.

| Fixed policy / diagnostic | Timely / ordinary F1 | Mean / p95 ms | Wire bytes | Requests |
|---|---:|---:|---:|---:|
| V1 | 37.85% / 37.85% | 792.3 / 1020.0 | 0 | 0 |
| guarded | 38.56% / 38.56% | 821.9 / 1340.0 | 0 | 0 |
| V2-A-190 | 37.96% / 37.96% | 792.9 / 1020.0 | 137,147 | 16 |
| V2-B-190 | 38.04% / 38.04% | 795.5 / 1020.0 | 505,505 | 59 |
| V5-accuracy-2026 | 38.43% / 38.43% | 819.9 / 1017.7 | 1,119,054 | 131 |
| V5-communication-2026 | 37.85% / 37.85% | 792.3 / 1020.0 | 0 | 0 |
| Privileged pooled-F1 oracle | 46.71% / 46.71% | 807.1 / 1020.0 | 777,994 | 91 |

The oracle is V5’s exact pooled-F1 maximization over every saved single-refinement/never outcome. It respects deadline and per-recording byte legality, but uses labels and complete outcomes and is not a matched-traffic deployable baseline. Its large gap is diagnostic headroom, not a claim that these inputs can predict the optimal request.

| Variant | Target requests | Achieved requests range | Actual bytes range | Mean / p95 delay, averaged across seeds | Positive-request precision | Recording opportunity recall |
|---|---:|---:|---:|---:|---:|---:|
| V6-0 | 25% | 34–34 / 137 | 290,608–290,719 | 798.3 / 1020.0 | 18.63% | 6.96% |
| V6-0 | 50% | 69–69 / 137 | 589,613–589,974 | 804.9 / 1020.0 | 20.29% | 15.38% |
| V6-0 | 75% | 103–103 / 137 | 879,912–880,314 | 811.5 / 1018.5 | 19.42% | 21.98% |
| V6-0 | 90% | 123–123 / 137 | 1,050,556–1,050,843 | 817.3 / 1017.7 | 20.05% | 27.11% |
| V6-1 | 25% | 34–34 / 137 | 290,224–290,262 | 799.3 / 1020.0 | 28.43% | 10.62% |
| V6-1 | 50% | 69–69 / 137 | 588,984–589,003 | 806.8 / 1020.0 | 28.02% | 21.25% |
| V6-1 | 75% | 103–103 / 137 | 879,227–879,285 | 816.2 / 1017.7 | 23.95% | 27.11% |
| V6-1 | 90% | 124–124 / 137 | 1,058,502–1,058,540 | 821.4 / 1017.7 | 22.85% | 31.14% |
| V6-2 | 25% | 34–34 / 137 | 290,625–290,814 | 798.7 / 1020.0 | 23.53% | 8.79% |
| V6-2 | 50% | 69–69 / 137 | 589,652–590,163 | 805.3 / 1020.0 | 22.71% | 17.22% |
| V6-2 | 75% | 103–103 / 137 | 880,028–880,520 | 811.7 / 1018.5 | 22.65% | 25.64% |
| V6-2 | 90% | 123–123 / 137 | 1,050,595–1,051,183 | 816.4 / 1017.7 | 21.95% | 29.67% |
| V6-3 | 25% | 34–34 / 137 | 290,454–290,604 | 799.2 / 1020.0 | 32.35% | 12.09% |
| V6-3 | 50% | 69–69 / 137 | 589,441–589,630 | 805.1 / 1020.0 | 26.09% | 19.78% |
| V6-3 | 75% | 103–103 / 137 | 879,664–879,988 | 813.6 / 1017.7 | 24.60% | 27.84% |
| V6-3 | 90% | 123–124 / 137 | 1,050,671–1,058,959 | 818.5 / 1017.7 | 21.56% | 29.30% |
| V6-4 | 25% | 34–34 / 137 | 290,224–290,224 | 799.4 / 1020.0 | 29.41% | 10.99% |
| V6-4 | 50% | 69–69 / 137 | 588,984–589,003 | 806.9 / 1020.0 | 28.50% | 21.61% |
| V6-4 | 75% | 103–103 / 137 | 879,227–879,246 | 815.9 / 1017.7 | 24.27% | 27.47% |
| V6-4 | 90% | 124–124 / 137 | 1,058,483–1,058,559 | 821.2 / 1017.7 | 23.12% | 31.50% |

Ordinary F1 equals timely F1 at all selected V6 operating points: **True**. Both metrics, each seed, exact thresholds, action counts, candidate-level threshold precision/recall and achieved request fractions are retained in controller_comparison.csv. The 850 ms mean and 1,400 ms p95 limits were checked after traffic-only calibration; no threshold was moved to obtain favorable F1. All 60 nominal operating points meet both limits.

Positive-request precision uses the fixed training-reference binary labels. Recording opportunity recall is the number of recordings receiving a positive request divided by the 91 recordings with at least one positive option. It is distinct from candidate-level recall, because the budget allows only one request per recording. A separate realized-useful precision follows V5: remove one actual request while holding the other recordings fixed and check whether pooled validation timely F1 decreases. Both definitions are saved and should not be mixed.

![Causal trade-off](ECE-M202A-Project/output/controller_v6/causal_tradeoff.png)

![Request quality](ECE-M202A-Project/output/controller_v6/request_quality.png)

**Matched uncertainty and random retrieval controls**

Each V6 operating point is compared to an uncertainty gate and five random hazards (seeds 8101–8105), matched to that policy’s achieved wire total without F1-based calibration. The uncertainty score is the minimum absolute signed hysteresis margin; this control requests when that margin falls below its calibrated threshold. Random draws depend only on a fixed seed, recording identity and current frame; there is no remaining-length input. Every unique control is causally replayed and checked against the saved outcomes. Identical controls share a cache.

| Variant | Target | V6 mean timely F1 | Matched uncertainty mean F1 | Random mean F1 | V6 realized-useful precision | Max control byte mismatch |
|---|---:|---:|---:|---:|---:|---:|
| V6-0 | 25% | 37.55% | 37.38% | 37.75% | 18.63% | 471 |
| V6-0 | 50% | 37.66% | 37.77% | 37.56% | 20.29% | 968 |
| V6-0 | 75% | 37.55% | 38.49% | 37.65% | 19.42% | 1,445 |
| V6-0 | 90% | 37.57% | 38.43% | 37.65% | 20.05% | 1,807 |
| V6-1 | 25% | 37.89% | 37.38% | 37.75% | 28.43% | 855 |
| V6-1 | 50% | 37.90% | 37.77% | 37.56% | 28.02% | 1,597 |
| V6-1 | 75% | 37.63% | 38.49% | 37.65% | 23.95% | 2,130 |
| V6-1 | 90% | 37.52% | 38.50% | 37.62% | 22.85% | 2,397 |
| V6-2 | 25% | 38.05% | 37.38% | 37.75% | 23.53% | 454 |
| V6-2 | 50% | 38.13% | 37.77% | 37.56% | 22.71% | 929 |
| V6-2 | 75% | 38.15% | 38.49% | 37.65% | 22.65% | 1,329 |
| V6-2 | 90% | 37.99% | 38.43% | 37.65% | 21.95% | 1,768 |
| V6-3 | 25% | 38.35% | 37.38% | 37.75% | 32.35% | 625 |
| V6-3 | 50% | 38.22% | 37.77% | 37.56% | 26.09% | 1,140 |
| V6-3 | 75% | 37.74% | 38.49% | 37.65% | 24.60% | 1,693 |
| V6-3 | 90% | 37.17% | 38.47% | 37.63% | 21.56% | 2,226 |
| V6-4 | 25% | 37.95% | 37.38% | 37.75% | 29.41% | 855 |
| V6-4 | 50% | 37.80% | 37.77% | 37.56% | 28.50% | 1,597 |
| V6-4 | 75% | 37.49% | 38.49% | 37.65% | 24.27% | 2,130 |
| V6-4 | 90% | 37.45% | 38.50% | 37.62% | 23.12% | 2,416 |

Random means above average the five random seeds at each of the three learned-seed traffic targets. Per-random-seed results and paired source-group bootstrap comparisons are retained. The table does not present all candidates as independent examples or treat repeated validation tuning as a confirmatory test. matched_controls.csv also includes ordinary F1, delay and actual bytes for every control.

**Combination, optional windows and Stage 4 decision**

The pre-fit protocol requires AP improvement in all three seeds, a mean AP gain of at least 0.005, positive traffic-averaged F1 gain in every seed, at least 0.002 mean F1 gain, positive mean F1 gain at three of four traffic levels, and compliance with latency limits, relative to V6-0. These are development-screen criteria, not significance tests. The same conservative screen governs the optional three-/nine-frame history extensions.

V6-1 fails that screen: candidate AP decreases in every seed, and causal performance is not consistently better. No three- or nine-frame classifier was fitted. The caches were inspected with up to eight past slots to support a possible extension; preparing those raw vectors is not a trained nine-frame experiment.

V6-4 combines temporal predictions and five-frame compact history, the top two independent addition families by mean validation AP. This is an exploratory combination selected after independent results; neither family had passed the Stage 4 gate. The combined model is not evidence from an independent holdout, and no alternative combination search was launched.

| Variant | Mean AP difference vs V6-0, pp | Mean F1 difference across rates, pp | AP improves in all seeds? | F1 average improves in all seeds? | Proceed? |
|---|---:|---:|---|---|---|
| V6-1 | -0.773 | +0.155 | False | False | False |
| V6-2 | -0.995 | +0.495 | False | True | False |
| V6-3 | +0.454 | +0.287 | False | True | False |
| V6-4 | -0.559 | +0.093 | False | False | False |

No representation passes. In particular, V6-2 has the strongest average causal improvement but uniformly worse AP; V6-3 has the highest mean AP but its primary seed is slightly below V6-0 and its high-traffic causal performance deteriorates. Full policy optimization was therefore not launched.

**Checks, overhead and limitations**

The audit verified all **111,275 labels and availability masks**, recomputed training-only scaler statistics, verified **15 selected checkpoints** against their AP logs, and checked **60 full validation operating points**. Original backbone clocks/history identities and reconstructed feature arrays agree exactly in causal checks, including the combined representation. Perturbing ground truth, unreceived compact features, future-prefix predictions and large-CNN replacement tensors leaves the model input unchanged.

Selected lookup and replay agree on complete event/action/request traces, counts, reporting times and wire charges. Observation-plus-gate CPU time is measured and a separate replay charges its p95 per frame. The frozen hardware timing model is unchanged; no Nano communication or physical hardware run was added.

| Variant | Observed controller p95 range, ms | Overhead mean-delay range, ms | Overhead p95-delay range, ms | All overhead points feasible? |
|---|---:|---:|---:|---|
| V6-0 | 0.0488–0.0522 | 798.2–818.4 | 1017.8–1020.1 | True |
| V6-1 | 0.0764–0.0901 | 798.5–821.7 | 1017.8–1020.0 | True |
| V6-2 | 0.0669–0.0730 | 798.9–818.2 | 1017.8–1020.1 | True |
| V6-3 | 0.0784–0.0900 | 797.6–819.8 | 1017.8–1020.1 | True |
| V6-4 | 0.1056–0.1153 | 799.6–822.3 | 1017.8–1020.0 | True |

- These findings apply to this fixed classifier/training protocol. A lower AP does not prove that the added observations contain no useful information. More input dimensions increase first-layer parameters, and several runs select early checkpoints before AP declines; capacity and fitting behavior remain possible explanations.
- Binary labels discard gain magnitude and future opportunity cost. Global candidate AP weights every eligible position, whereas the deployable gate stops at the first threshold crossing. Better retrospective ranking need not improve that stopping rule.
- Same-frame probability history is sparse: one prior revision exists at about 18% of states; older revisions are unavailable. A different backbone could expose different history, but would invalidate direct reuse of these exact outcomes.
- Traffic calibration uses validation score distributions. A fixed threshold need not yield the same request rate on a new population. Byte matching is approximate because requests are indivisible and framing varies.
- The oracle has access to labels and all positions; it is not a realizable future-aware gate. All reported causal controllers and controls use current information only.
- The same development corpus and validation recordings have informed several project versions. Seed spread is optimization variability; it does not establish generalization. No internal-test or reserved public-evaluation recording was used.
- Frozen models, deterministic hardware calibration, per-recording resets, finite coverage and a single request remain simulator assumptions. Full policy optimization, extra windows and architecture sweeps were deliberately not launched after the failed gate.

**Recommended next steps**

Keep V6-2 and V6-3 as candidates for targeted diagnosis, while retaining V6-0 as the controlled reference. Inspect early false crossings and missed later positives at fixed traffic, and separate states with/without an observed same-frame revision. The current evidence points to a mismatch between global classification ranking and causal stopping quality; it does not yet justify another full policy optimizer or a larger network. Any next protocol should be frozen before additional validation-driven changes, with eventual confirmation on a separately authorized untouched partition.

**Artifacts and reproduction**

- [Implementation](ECE-M202A-Project/learned_controller_v6/README.md), [pre-fit protocol](ECE-M202A-Project/output/controller_v6/protocol.json), [training-only label reference](ECE-M202A-Project/output/controller_v6/label_reference.json).
- [feature availability and scaler provenance](ECE-M202A-Project/output/controller_v6/data_complete.json), [pilot causal checks](ECE-M202A-Project/output/controller_v6/correctness.json), [final audit](ECE-M202A-Project/output/controller_v6/acceptance_audit.json).
- [all V6 metrics](ECE-M202A-Project/output/controller_v6/comparison.json), [frozen baseline comparisons](ECE-M202A-Project/output/controller_v6/baseline_comparison.json), [controller CSV](ECE-M202A-Project/output/controller_v6/controller_comparison.csv), [prediction CSV](ECE-M202A-Project/output/controller_v6/prediction_comparison.csv), [matched controls CSV](ECE-M202A-Project/output/controller_v6/matched_controls.csv).
- [history extension decision](ECE-M202A-Project/output/controller_v6/history_extension_decision.json), [combination selection](ECE-M202A-Project/output/controller_v6/combination_decision.json), [Stage 4 decision](ECE-M202A-Project/output/controller_v6/stage4_decision.json), [paired V6-0 differences](ECE-M202A-Project/output/controller_v6/paired_vs_v6_0.json).
- `raw/{train,validation}` contains masked raw feature groups, labels, marginal F1 differences and saved causal-state identities; `scalers` contains training-only statistics. Original complete outcomes remain in V2/V5 and are referenced by hashes.
- Each `V6-*/{seed}` directory retains configuration, all epoch logs, best/last optimizer checkpoints, train/validation prediction metrics and scores, exact inference scores, thresholds, full recording traces, overhead traces, and matched-control results. `baselines` and `comparators` retain the corresponding complete control traces.

```bash
cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project
export MPLCONFIGDIR="$PWD/cache/matplotlib"
export OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
./.conda/bin/python -u -m learned_controller_v6.run --stage prepare
./.conda/bin/python -u -m learned_controller_v6.run --stage pilot
./.conda/bin/python -u -m learned_controller_v6.run --stage all
./.conda/bin/python scripts/evaluate_controller_v6_baselines.py
./.conda/bin/python scripts/audit_controller_v6.py
./.conda/bin/python scripts/report_controller_v6.py
```

Completed stages are reused. Archive only V6 output under a new name for a fresh reproduction; keep every prior version and prepared resource. Previous sources, results and checkpoints pass preservation hashes. No commit or push was performed.
