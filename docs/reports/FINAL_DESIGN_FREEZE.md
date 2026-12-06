# Final design freeze

December 5, 2026 · P13 / ECE M202A · `feasibility-checkpoint`

**Primary research controller: V1.3 Round 1, seed 2026, full-training epoch 1.** This is the user's explicit final design decision. It demonstrates a single deadline-aware controller using REPORT, WAIT and REFINE with acceptable measured **desktop replay** costs. It is not a claim of statistically significant superiority, a new experimental result, or evidence of successful physical deployment.

The original [V1.3 report](Controller_V1_3_Results.md) still recommends retaining original V1: neither improvement round passed its declared evidence screen. That conclusion, all confidence intervals, unsuccessful experiments and checkpoints remain unchanged. The present choice prioritizes demonstrating collaborative refinement. Seeds 2027 and 2028 of the same Round-1/full/epoch-1 configuration remain frozen for final evaluation; seed 2026 is not the best-performing seed selected after comparison.

Original V1-2000 remains the learned no-retrieval comparator, with an explicit REFINE-disabled comparison. V6-3 retains its original 25%-validation-traffic operating point and all three seeds as a refinement comparator. Immediate REPORT, fixed one-batch WAIT, guarded no-PCM, uncertainty retrieval and the historical adaptive policies are preserved. V5 accuracy-only remains an archived final-evaluation comparator. No further controller development, reward/architecture/threshold sweep or retraining is part of this freeze.

**Authority, source identity and review scope**

The Git revision is `1cf5eaecb47aed4e5705b3ee1d4396b6c5926417`. Tracked files are unchanged; the revision alone does **not** identify the complete working system. Controller packages and streaming integration are untracked, and most learned weights/configurations are ignored. [FINAL_DESIGN_FREEZE.json](FINAL_DESIGN_FREEZE.json) records the complete working-tree status, individually hashed source/configuration artifacts, selected weights, dependencies, environment and known gaps. Paths below are relative to `ECE-M202A-Project` unless explicitly stated otherwise.

The review covers the repository source/configuration/documentation inventory, original [proposal](ECE-M202A-Project/docs/proposal.md), [P13 handoff](P13-handoff.md), [December 3 progress report](Project_Progress_feasibility-checkpoint_2026-12-03.md), preparation reports, V1/V2 designs and controller reports through V1.3, including the deadline sweep, final evaluation, overlooked directions and refinement verification. Deployment code was inspected directly. Installed dependency trees and bulk generated trajectories were not reviewed line by line; protected evaluation recordings were not opened. Historical PDFs and dated README summaries do not override executable code and matched experiment artifacts.

**Motivation and research objective**

A small acoustic sensor must report what happened and when events started/ended before a reporting deadline. Continuous 16 kHz mono PCM16 costs 32,000 payload bytes/s, while the accurate frozen CNN+BiGRU detector is too expensive for the intended Nano path. A distilled compact encoder transmits inexpensive features. The laptop can exploit temporal context or request a short, expiring piece of raw audio when more evidence may improve detection.

The research question is the accuracy–reporting-delay–communication trade-off between reporting immediately, waiting for additional received context, and retrieving historical PCM before it leaves the ring. The contribution is the integrated resource-aware decision problem and its empirical evaluation, not a new audio architecture or an established novelty claim. ALERT motivated separating the pretrained predictor from the decision controller; these controllers are independent adaptations, not reproductions of the unavailable official ALERT implementation. V1.3 ultimately uses supervised complete-rollout advantages rather than DDQN bootstrapping.

The original proposal emphasized timely event detection. The actual controller studies freeze **pooled timely boundary micro-F1** as primary; ordinary boundary F1 and supplementary event F1 are distinct metrics. Early custom CNN/causal-GRU experiments, full-clip detector scores, wide-student distillation and token-bucket simulations are historical configurations, not this deployment contract.

**End-to-end architecture**

```mermaid
flowchart LR
    A[16 kHz PCM source] --> B[Nano: 2 s PCM ring]
    B --> C[Log-mel and causal rolling normalization]
    C --> D[Compact int8 DS-CNN / CMSIS-NN]
    D --> E[USB: five 128D feature vectors]
    E --> F[Laptop: dequantize and frozen BiGRU + sigmoid head]
    F --> G[V1.3 61D controller + legal-action mask]
    G -->|REPORT| H[Ordered hysteresis boundaries and timestamps]
    G -->|WAIT| E
    G -->|REFINE request| B
    B -->|4096 PCM samples over USB| I[Laptop: frozen large CNN]
    I -->|replace one feature and rerun head| F
```

The implemented physical source is **paced prerecorded PCM stored in firmware**, not a working microphone driver. Live microphone capture is an implementation milestone. The laptop owns reporting order, event state, optional-action scheduling and the additional-PCM budget. The Nano owns acquisition/replay, bounded PCM storage, DSP, compact inference and USB packet service. Wireless operation and energy claims are not established.

**Frozen MCU, DSP and compact encoder**

| Item | Frozen value / implementation |
|---|---|
| Board | Arduino Nano 33 BLE Sense, nRF52840 Cortex-M4F, nominal 64 MHz /1 MiB flash /256 KiB RAM; Zephyr target `arduino_nano_33_ble/nrf52840/sense` |
| Toolchain lineage | Course checkout `83a3ac6ccf585b2b647d3d6c654b616de8c29cb8`; image `m202a-zephyr:4.4.2` extended by `firmware/Dockerfile` |
| Active application | `firmware/tflm_probe`, PCM + paced + USB stream flags; `firmware/app` alone is a ring self-test |
| PCM | 16,000 samples/s, mono signed PCM16, little-endian on USB; replay writes 256 samples every 16 ms |
| STFT | 2,048-point FFT, 256-sample hop (16 ms), saved symmetric Hamming window (`periodic=False`), centered with startup reflection |
| Spectrum/mel | Magnitude, not squared-power; saved 128-filter mel matrix, 0–8,000 Hz |
| Log magnitude | `clip(20*log10(max(mel_magnitude,1e-5)), -50, 80)` dB |
| Rolling scale | Min/max over **all bands and the most recent 125 mel frames including current**, using available history at startup; `(db-low)/(high-low+1e-8)` |
| Compact model | `ds_w0125_window2`, width 0.125; channels 8/8/16; 3,776 parameters; output 128D |
| Architecture | Conv/BN/ReLU stem; five depthwise/pointwise blocks, temporal pooling twice; frequency mean and linear 128D projection |
| Input block | 56×128 mel values; retain 36 old normalized frames and compute 20 new frames per block after startup |
| Int8 input | `[1,56,128,1]`; scale `0.003921568859368563`, zero point `-128`; round and clamp to [-128,127] |
| Int8 output | `[1,14,1,128]`; retain `[0,4:9,0,:]`; scale `0.11483673751354218`, zero point `9` |
| Dequantization | `f=(q-9)*0.11483673751354218` |
| Transmission | Five vectors = 640 payload bytes every 320 ms; each feature represents a 1,024-sample/64 ms interval |
| Feature timestamps | First frame starts at sample 4,096 (256 ms); frame i starts `4096+1024*i`, ends 1,024 samples later |
| Tensor arena | 81,920 bytes reserved for block-five build; historical narrow PCM profile used 62,660 bytes |
| TFLite file | 17,712 bytes; TFLM with CMSIS-NN, CMSIS-DSP FFT; exported array matches the file exactly |

Normalization uses one rolling global low/high pair, **not independently normalized frequency bands**. Previously normalized mel frames remain unchanged when extrema change. The 125-frame normalization history and 32,000-sample PCM ring are separate structures. Centered STFT/CNN context incurs delay; the device waits until required samples exist. “Causal” here means no input unavailable at the actual computation/decision time, not zero lookahead relative to the feature timestamp.

The compact model was distilled from frozen teacher 128D features using 2,045 synthetic recordings (1,943 fitting / 102 holdout), seed 2026, 40 epochs, batch 32, Adam learning rate 0.003, feature MSE, no output-loss weight. These are **historical encoder training parameters**, not instructions to retrain. Calibration uses synthetic training windows; BN is folded for export. Teacher targets use whole-clip [0,1] normalization. The compact model uses causal 2 s normalization, while REFINE uses its retrieved crop's normalization; that distribution mismatch is preserved and remains a limitation.

**USB, ring buffer and refinement**

`pcm_ring.[ch]` stores 32,000 samples (64,000 payload bytes), addressed by absolute sample index; callers serialize access with a mutex. Reads distinguish available, overwritten, not-yet-recorded and invalid intervals. Each transmitted chunk is checked again, so an initially valid request can fail while being sent. Host acceptance requires a complete successful response.

| Wire message | Meaning |
|---|---|
| `P13 TFLM model=ds_w0125_window2_block5 kernels=cmsis-nn` | Startup identity; host checks the model name, but this is not an on-wire weight hash |
| `PCM STREAM\n` | Approximate stream time origin |
| `FEAT <first_sample> <captured_samples> <ready_ms> 640\n` + 640 binary bytes | Five int8 vectors; sample and ready-time metadata |
| `READ <id> <first_sample> 4096\n` | Host crop request |
| `PCM DATA <id> <offset_samples> <count>\n` + `2*count` binary bytes | PCM16LE, up to 256 samples/chunk; a 4,096-sample request has 16 full chunks |
| `PCM END <id> OK\n` | Successful completion; failure statuses include `OVERWRITTEN`, `FUTURE`, `INVALID` |
| `PCM STREAM_END PASS\n` / `FAIL\n` | Ordered prerecorded stream completion/check status |

Binary payload must never be parsed as text. Feature packets may appear between PCM chunks. Firmware uses USB CDC polling with transmit backpressure, a three-packet feature queue, a higher-priority USB worker, and a separate paced producer. The protocol accepts nonzero 16-bit request IDs and at most 8,000 requested samples; the **controller freezes the smaller 4,096-sample request**. Serial setup uses 115200 as CDC line coding; it is not an assumed physical USB bit-rate limit.

For current frame i, retrieve `[max(0,4096+1024*i-2048), first+4096)`: 256 ms, 8,192 PCM payload bytes plus READ/DATA/END framing, typically about 8.54 KB. Convert to float PCM `/32768`, compute the saved log-mel frontend, normalize the crop globally to [0,1], trim to `len(crop)//256` mel frames, and run the **frozen full DCASE CNN**. Replace exactly the corresponding one 128D compact feature. This is alpha=1, with no blend, acceptance verifier, batch candidate selector or separate learned gate. Rerun the BiGRU on the available prefix; keep the replacement for later prefixes. Reports already committed remain immutable.

The cap is **9,000 additional bidirectional PCM protocol bytes per recording/session**, not 9,000 total bytes, not payload only, and not bytes/s. Both the 8,192-byte payload and the unchanged `remaining>=9000` legality condition enforce a single successful opportunity. Physical failed requests must also consume their actual wire charge and attempt eligibility. The continuously sent compact stream is counted separately in total communication. USB transaction overhead is outside the historical application-protocol accounting.

**Host detector and ordered reports**

The official DCASE 2023 plain legacy student checkpoint supplies the large CNN and Model 2. It is loaded strictly from a clean pinned upstream checkout. Its CNN has seven 3×3 GLU stages with filters 16/32/64/128/128/128/128; time downsampling is ×4. The recurrent component has two bidirectional GRU layers, hidden size 128 per direction, followed by the frozen ten-output dense sigmoid head. The online path calls `model.rnn.rnn` and `model.dense`; the checkpoint's attention/weak-clip output is not the online reporting rule.

Every arrived prefix is recomputed, including backward context within that prefix. This is not a causal GRU with an interchangeable carried hidden state. Prefix probabilities can change when new features arrive, but emitted reports cannot. Hysteresis activates at `p>=0.5`, remains active at `p>=0.3`, and emits offset only below 0.3. No offline median filter is added. EOF does not produce a free online offset report; incomplete final feature blocks are omitted consistently with existing coverage.

Class order, used in every ten-value observation block:

```text
Alarm_bell_ringing, Blender, Cat, Dishes, Dog,
Electric_shaver_toothbrush, Frying, Running_water, Speech, Vacuum_cleaner
```

**Exact 61-dimensional controller observation**

Use `learned_controller_v1/core.py:Environment.observation`, float32, without a fitted scaler or additional clipping. At the earliest unreported frame i, let n be the received batch count, p the current-prefix probabilities, a the last committed hysteresis flags, t the current clock, and `e_i=(4096+(i+1)*1024)/16` in milliseconds. Missing probability deltas are zero; availability flags distinguish them. The legal mask is separate.

| Zero-based index | Definition |
|---|---|
| 0–9 | `p[i]` |
| 10–19 | `a` as 0/1 |
| 20–29 | `p[i] - where(a,0.3,0.5)` |
| 30–39 | `p[i]-p[i-1]` from the **same current prefix**, if i>0 |
| 40–49 | `p[i+1]-p[i]`, only if `i+1<5*n` |
| 50 | `(t-e_i)/1000` |
| 51 | `(e_i+2000-t)/1000` |
| 52 | `max(0,next_estimated_arrival-t)/1000`; zero after observed EOF |
| 53 | `105.421/1000` estimated REFINE duration |
| 54 | `(i mod 5)/4` |
| 55 | `(5*n-i)/5`, including current; can exceed 1 |
| 56 | `(9000-charged_PCM_bytes)/9000` |
| 57 | Signed conservative remaining crop lifetime /1000, including the 100 ms expiry cushion |
| 58 | Current crop available flag |
| 59 | `i>0` |
| 60 | `i+1<5*n` |

In calibrated replay, lifetime is `(crop_first+32000)/16-t-100` ms. Captured samples and oldest retained samples are separately bounded by actual finite PCM length for legality. In the physical adapter, derive availability/lifetime from the latest received captured-sample count and elapsed host/board-aligned time; future unreceived packet contents cannot supply them. The existing streaming adapter delegates the 61D assembly but estimates these resources conservatively. Its observation equivalence to the chosen V1.3 policy remains an integration acceptance requirement.

No ground truth, complete return, unreceived feature, unobserved large-CNN feature, remaining recording duration or future packet time enters this vector. The compact 128D feature additions used by V2–V6 are **not V1.3 inputs**.

**Controller network, actions and legality**

One float32 `Linear(61,128) → ReLU → Linear(128,128) → ReLU → Linear(128,3)`, 24,835 parameters, is deployed in evaluation mode on the laptop. The three outputs are relative action scores; after rollout fitting they should not be advertised as calibrated optimal Q-values. Select the maximum legal score, tie order REPORT, WAIT, REFINE. There is no sigmoid/softmax decision threshold, added margin, ensemble, retrieval quota or verification model.

| ID | Action | Eligibility and completion |
|---|---|---|
| 0 | REPORT | Always legal for a nonterminal state; immediately finalize current frame |
| 1 | WAIT (`LOOKAHEAD` in saved code/counters) | Slack ≥335 ms and no observed EOF; receive the next batch, update the head, drain already-arrived packets, finalize current frame |
| 2 | REFINE | Slack ≥125 ms; exact crop currently available with expiry cushion; remaining PCM budget ≥9,000 and ≥computed request charge; fetch/replace/update/drain, finalize current frame |

Each action finalizes exactly one frame. No WAIT→REFINE sequence or repeated optional action is allowed for that frame. Reporting is chronological; arrival draining and all later effects of retrieval remain part of the state. End-of-stream is known only through the ordered marker. REPORT being legal after expiry is necessary for progress and is not a guarantee of timeliness. The old rule controller's uncertainty/WAIT-first preference is not a neural-controller mask.

Physical execution also needs a legality recheck after controller computation, conservative PCM availability, a one-attempt guard, error accounting, and late/report counters. Those protections exist in `streaming_integration/engine.py` for its current policy modes. They do not replace physical timing verification.

**Frozen numerical timing, reward and training identities**

| Parameter | Final value |
|---|---|
| Decision deadline | 2,000 ms after current frame end |
| Timely scoring deadline | 2,000 ms after the matched **reference boundary** |
| Proposed validation operating limits | Mean frame delay ≤850 ms; pooled p95 ≤1,400 ms; summary limits, not new action deadlines |
| First feature arrival / subsequent spacing | 1,146 / 320 ms |
| BiGRU modeled allowance | 14 ms first prefix, 2 ms subsequent prefix |
| REFINE modeled total | 105.421 ms, already including retrieval and host recomputation |
| Contention | 61.704 ms per request carried to later scheduled feature arrivals |
| Buffer / request / cap | 32,000 samples / 4,096 samples / 9,000 protocol bytes |
| Rho | `0.3499098716997137`, training-only immediate-REPORT reference |
| Complete-return delay / communication prices | 0.005 / 0.05 |
| F1 collars | Onset 200 ms; offset max(200 ms, 20% reference event duration) |

The costs are deterministic **desktop calibration constants**, not hardware bounds. The new streaming receiver uses actual packet receive times and measured host compute time; it must not add the desktop compute allowances again. Its prerecorded packet transport is a software integration fixture, not a replica of calibrated contention: it schedules a synthetic PCM response using half the REFINE allowance and does not carry the replay's contention penalty. Do not use that transport's performance as another controller benchmark.

V1.3 starts from original V1-2000 seed-2026 epoch-2 weights. Original DDQN used Adam 1e−4, batch 256, Huber beta=1, gamma=1, Polyak tau=0.003, maximum 30 epochs, patience five; that history is retained, not used as the final fine-tuning algorithm. All three V1.3 seeds begin with the same original weights and measure **fine-tuning order variability**, not independent original DDQN training.

For each sampled history h, execute each legal first action a and continue to recording end with the frozen original V1 policy π. With b=π(h), train relative advantages `A_a=G(h,a;π)-G(h,b;π)`:

```text
U = 2 TP - rho*(2 TP + FP + FN)
G = U_final - U_empty
    - 0.005 * sum_frame(max(0, report_ms - immediate_REPORT_ms)/320)
    - 0.05 * PCM_protocol_bytes/9000
d_a = score_a - score_b
loss = mean_state(mean_legal_nonbase SmoothL1_beta=0.1(d_a - A_a))
       + 0.02 * mean_state KL(softmax(anchor_scores/0.05) || softmax(scores/0.05))
```

Masks apply to both loss terms; no illegal gradient or bootstrap target is used. The anchor is training-only. Delay cost sums additional per-frame delays; it is not mean latency. The original environment's step reward still contains historical 0.02: V1.3 reconstructs the 0.005 complete-return targets separately. Do not modify the original environment to deploy this inference-only network.

Fine-tuning: Adam 1e−5, batch 256, no weight decay, gradient-norm clip 1, maximum 12 epochs, four stale feasible-validation-F1 epochs. All full Round-1 runs stopped after five epochs and selected epoch 1. Primary selection maximized pooled validation timely F1 subject to 850/1,400 ms, ties lower mean delay, fewer PCM bytes, earlier epoch. Unconstrained selection chose the same epoch. No new selection occurred during this freeze.

Round 1 used 45,472 states over 639 training recordings, including 11,983 post-refinement states and 119,506 legal complete-action outcomes. Sampled current paths included every fifth frame, selected optional actions and endpoints; exploration included a middle eligible WAIT and 25th/75th eligible REFINE positions with sparse subsequent states. Reuse of 104,374 V3/V2-derived outcomes required exact starting history and full suffix equivalence. Pilot/safety screens, target provenance and loss tests are preserved in `output/controller_v1_3/protocol.json` and the report. Round 2 refreshed states and continuations, but is **not selected** for deployment.

**Exact deployment artifacts**

| Identity | Canonical path | SHA-256 |
|---|---|---|
| **Primary V1.3 R1/2026/e1** | `output/controller_v1_3/round1/full/2026/best_constrained.pt` | `d8f0624ae62f6079e4a318aae37bbf342844a6dd59ba6d015f18ee4e67c4929f` |
| Retained V1.3 R1/2027/e1 | `output/controller_v1_3/round1/full/2027/best_constrained.pt` | `17eb90716e513d6fb75ce2bb308e5aa73ccb4a296c24d7b1ad254d5db7d3993e` |
| Retained V1.3 R1/2028/e1 | `output/controller_v1_3/round1/full/2028/best_constrained.pt` | `7176474b986c398bc5ecba006eb07630c6764f7dd78d3dd2afeb87ae6e539b31` |
| Original V1-2000, e2 | `output/controller_deadline_sweep/2000/training/best.pt` | `bdcbdc934fad1b73dfc0b74d727413009d4d046829cc54ebe4a4396b402aa0a6` |
| Compact float reference | `models/distill/ds_w0125_window2/student.pt` | `44a17127290d0197f6848913b19cda019cbcb4d93da87b17a4a310ac11da0aca` |
| Compact deployment int8 | `models/distill/ds_w0125_window2/student_int8_block5.tflite` | `94ff10d1e983ca529249372ce2db44f603b827d94f6bf6255fceb9cf60406a6e` |
| Large CNN + BiGRU/head | `checkpoints/dcase2023/legacy_epoch=176-step=20886.ckpt` | `16a7f4cef26265ce68623bc275a0dac0cdac1d0aa72c1ace4d89ff6c4d5fc4ce` |
| V6-3/2026 | `output/controller_v6/V6-3/2026/best.pt` | `a3e3792f22ed7eae5a35ea77b884c138019de65ae1c7764d8d0f5d27d3c98ca9` |
| V6-3/2027 | `output/controller_v6/V6-3/2027/best.pt` | `b1e2957ba84e71560bc63b89eb3f04ed0de8398fd14300ea0d036fee6329f8ca` |
| V6-3/2028 | `output/controller_v6/V6-3/2028/best.pt` | `17d56fb58986c339cb834e0324de0111dd58d7e530a8904b60fa9642cce13946` |

For each Round-1 seed, `epoch_1.pt` and `best_unconstrained.pt` have exactly equal loaded model weights to the canonical file; container hashes need not match. Load `online` strictly into the original network, evaluation mode, CPU float32. No optimizer or anchor is needed at inference. Keep the original container for provenance. The freeze verifier tested all three canonical models and their aliases.

V6-3 retains thresholds **0.17463687062263489 / 0.388067826628685 / 0.38494651019573212** for seeds 2026/2027/2028, strict `score>threshold`, with frozen V1 REPORT/WAIT continuation. It has 341 inputs and needs both `output/controller_v2/ablations/input190/scaler.npz` (SHA `b7257511138d15d56a4cdc7e8fea6295cc463b28f52ac443ed479a57a757a18e`) and `output/controller_v6/scalers/temporal.npz` (SHA `2787a7bfb7d402357f80a1091e1699059c3d92c1b9f23f99b5d41a45288e37fa`). No threshold is recalibrated. V1.3 needs neither scaler.

Shared dependencies include the int8 quantization JSON, embedded model header, saved DSP constants in the fixture, clean upstream `cache/DESED_task` at `c6bcb45b8b986ccde5c56bb86eefaf9d19b2320c`, and project loader/receiver code. The historical [final protocol](ECE-M202A-Project/output/final_evaluation/protocol.json), SHA `ace44bdd57b3f90ee59c0ed20cd48ad80eb68c7de6d694fe04d20a638f19ff41`, remains unchanged; the existing streaming adapter verifies its dependency hashes, including V5 files even when V5 is not selected. Copy the full manifest dependency closure rather than only one `.pt` file. The official detector loader corrects 2023 [0,1] input scaling explicitly; do not substitute the newer upstream [-1,1] scaler.

**Data and experiment history**

Controller partitions remain 639 training / 137 validation / 138 internal test, source-video grouped, seed 2026, from 915 locally recovered real development recordings with one public-overlapping source excluded. Split SHA-256: `117cc90b38f921fc9d4a106795a72f2ec1c477fa5729abf6a078d4c4ffbc8de1`. Synthetic audio trained the compact encoder, not these controller variants. The unavailable historical 916th recording is not silently replaced.

| Experiment | Preserved finding; relation to this freeze |
|---|---|
| Original prototype / handoff | Distillation, int8 and three physical action paths work on a short fixture; old full-clip and token-bucket scores are not final controller evidence |
| [V1](Controller_V1_Results.md) | 61D DDQN at 1,000/1,200 ms did not establish an improvement over REPORT; sparse successor support |
| [Deadline sweep](Controller_Deadline_Sweep.md) | 2,000 ms V1 learned selective WAIT, zero observed retrieval; original initialization/comparator retained |
| [V2](Controller_V2_Results.md) | Fixed-backbone refinement regression; large privileged headroom, weak deployable benefit; complete outcomes enabled later work |
| [V3](Controller_V3_Results.md) | Unified 190D reward-weighted ranking favored REPORT; exposed reward/F1 mismatch and continuation shift |
| [V4](Controller_V4_Results.md) | Lower delay price improved reward ordering, not reliable superiority; 0.005 family mean 37.17% validation F1 |
| [V5](Controller_V5_Results.md) | Direct expected pooled-count optimization: 38.41% validation mean with high PCM traffic; retained comparator |
| [V6](Controller_V6_Results.md) | Richer causal observations had mixed predictability/performance; V6-3 low-traffic comparator retained, no further optimization gate passed |
| [Earlier final evaluation](Controller_Final_Evaluation.md) | Internal-test V6-3 mean approximately equal to V1; V5 below V1; no demonstrated refinement advantage |
| [Public preparation](Controller_Public_Evaluation.md) | Adapter prepared; download failed; no public controller results in that report |
| [Overlooked directions](Controller_Overlooked_Directions.md) | Batch selection and partial feature blending did not establish robust improvements; keep current-frame alpha=1 replacement |
| [V1.1](Controller_V1_1_Results.md) | Original seed reproduced exactly; reduced-delay DDQN mean 37.971% but 943.8 ms mean delay, no feasible updated checkpoints |
| [Verification](Controller_Refinement_Verification.md) | Post-retrieval acceptance oracle headroom did not yield robust learned benefit; no verifier deployed |
| [V1.2](Controller_V1_2_Results.md) | Q margins traded accuracy for feasibility; no stronger feasible replacement; no margin deployed |
| [V1.3](Controller_V1_3_Results.md) | Bounded complete-rollout fine-tuning plus one refresh; R1 chosen by user for unified three-action demonstration, not its failed statistical evidence screen |

**Final comparison available for V1.3: validation only**

All rows below reuse saved **137-recording** results with equivalent V1 arrival-draining/scoring mechanics. They are not new runs. F1 values are percentages; family rows average separate policies, not an ensemble.

| Policy | Timely / ordinary boundary F1 | Event micro F1 | Mean / p95 frame delay ms | PCM bytes/recording |
|---|---|---|---|---|
| Immediate REPORT | 35.777 / 35.777 | 26.993 | 700.4 / 828.0 | 0 |
| Fixed one-batch WAIT | 36.505 / 36.505 | 29.448 | 1008.8 / 1148.0 | 0 |
| Guarded no-PCM | 38.557 / 38.557 | 30.655 | 821.9 / 1340.0 | 0 |
| Uncertainty REFINE on V1 backbone | 37.801 / 37.801 | 29.981 | 819.9 / 1017.7 | 8233.9 |
| Original V1-2000 | 37.850 / 37.850 | 29.923 | 792.3 / 1020.0 | 0 |
| V5 accuracy-only, three-seed mean | 38.410 / 38.410 | 30.779 | 818.6 / 1017.7 | 7877.9 |
| V6-3 25%, three-seed mean | 38.352 / 38.352 | 30.204 | 799.2 / 1020.0 | 2120.7 |
| **V1.3 R1/2026/e1** | **38.369 / 38.369** | **31.361** | **818.4 / 1084.0** | **3681.1** |
| V1.3 R1/2027/e1 | 38.369 / 38.369 | 31.361 | 821.4 / 1084.0 | 3681.1 |
| V1.3 R1/2028/e1 | 38.413 / 38.413 | 31.392 | 819.6 / 1084.0 | 3681.0 |
| V1.3 R1 mean ± seed SD | 38.383 ±0.025 / same | 31.371 ±0.018 | 819.8 / 1084.0 | 3681.0 |
| V1.3 R2 mean, not selected | 38.457 ±0.157 / same | 30.633 | 805.7 / 1084.0 | 5410.4 |

Primary seed 2026 has TP/FP/FN **334/676/397**; REPORT/WAIT/REFINE **17,534/1,987/59** across 19,580 frames (89.55% / 10.15% / 0.30%). Retrieval occurs on **59/137=43.07%** of recordings. Additional PCM protocol traffic is **504,308 bytes**, of which **483,328** is PCM payload. The common compact stream is **2,615,215 modeled protocol bytes**, giving **3,119,523 total**. Nominal late frames, deadline-lost boundary matches and invalid requests are all zero in this validation replay. These are simulation outcomes, not hard deployment guarantees.

Primary REFINE-on/off timely F1 is **38.369/37.742%**, difference **+0.626 pp [−0.058,+1.446]**; mean delay 818.4/804.5 ms. Useful/harmful/neutral requests are **13/7/39**, useful precision **22.03%**. This ablation keeps the same network and masks REFINE; downstream decisions may change, so it is a complete-policy comparison rather than a local feature-only causal effect. Saved selected-epoch controller observation/selection overhead is about **0.0225 ms mean / 0.0246 ms p95**; it is environment-specific and not charged in primary nominal timing.

The R1 family gain over original V1 is **+0.534 pp [−0.295,+1.351]**, with +27.557 ms mean delay and additional traffic. Its paired differences versus guarded no-PCM, V5 mean and V6-3 mean are respectively **−0.174 [−2.291,+2.126]**, **−0.026 [−1.067,+0.996]**, **+0.031 [−0.945,+0.979] pp**. These intervals include zero. R2's increment over R1 is only +0.074 [−0.573,+0.774] pp with more requests and lower supplementary event F1. No Pareto dominance or significant learned-refinement superiority is claimed.

The selected primary seed alone differs from original V1 by **+0.519 pp [−0.298,+1.313]**. Fixed-WAIT and uncertainty rows come from the earlier final protocol's saved **validation preflight**, not its internal-test directory. The uncertainty gate requests at the first legal minimum absolute hysteresis margin <0.15 and otherwise uses frozen V1 REPORT/WAIT; the legacy uncertainty policy with immediate-REPORT fallback is a different comparator.

Boundary scoring matches onsets and offsets independently, one-to-one within class/type and the frozen collars: one boundary can be a TP even when the other fails. Timely matching also requires the report by the reference boundary plus 2,000 ms. Supplementary event F1 instead requires both collars, clips reference events to common observed coverage and closes still-active predictions offline at coverage end; that closure creates no online report. Latency pools `frame_finalization-frame_end` over frames, not event-onset delay. Zero late frames and zero deadline-lost boundary matches are distinct observations.

Paired intervals use 2,000 source-video-group resamples, seed 2026. They are descriptive after repeated validation reuse, checkpoint selection and multiple experiments; they omit hardware timing and full training-data uncertainty. See [original comparison artifacts](ECE-M202A-Project/output/controller_v1_3/comparison.json) for all rows and limitations.

**Historical internal-test evidence must remain separate**

The earlier 138-recording final evaluation reported original V1 **39.84%**, REPORT **38.40%**, guarded **37.63% timely /37.74% ordinary**, V5 mean **39.48%**, V6-3 mean **39.83%**. V6-3 minus V1 was −0.007 [−0.232,+0.239] pp. Original V1 minus REPORT was +1.44 [+0.11,+2.70] pp, while its comparison with guarded included zero. These historical findings and limitations remain intact. **V1.3 has not been evaluated on that internal test**, and its validation 38.369% must not be compared numerically against those test values as if they shared a population.

The internal test was already used earlier in the project, and the real development corpus informed audio/model choices. Group splitting does not erase that history or establish absence of pretrained-model exposure. No internal-test recording or reserved public waveform was accessed for this freeze.

The last public preparation report is blocked by archive download. Its planned populations are 692 primary /688 known-overlap sensitivity, with incomplete 2023 training-source provenance. This freeze does not inspect or consume the reserved corpus. The old public adapter still seals the old eleven-policy protocol; a future authorized evaluation must add the frozen V1.3 family through a separately declared protocol extension, preserving the old protocol and results. No public-result-driven adaptation is allowed.

**Readiness and outstanding verification**

Load-only checks passed for all three chosen V1.3 models, original V1, all frozen V5/V6 comparators, both V6 scalers, float compact CNN, deployment int8 CNN and official large-CNN/BiGRU. The model array embedded in firmware is byte-identical to the 17,712-byte TFLite file. Package consistency, 17 receiver software tests and the native ring test passed. [Checks](ECE-M202A-Project/output/final_design_freeze/load_checks.json) and [software results](ECE-M202A-Project/output/final_design_freeze/software_checks.json) are saved separately.

This is a reproducible **design and artifact freeze**, ready for the next implementation stage. It is not a finished physical product. Required remaining work is the V1.3 streaming policy adapter, explicit no-retrieval/REFINE-off controls, an available pinned firmware toolchain and build, short/long Nano reproduction, actual arrival/clock/traffic/PCM failure measurements, sustained load and microphone capture. Unbounded prefix computation, long-session counters and per-session budget resets need explicit treatment without silently changing this frozen experiment. Follow [PHYSICAL_IMPLEMENTATION_HANDOFF.md](PHYSICAL_IMPLEMENTATION_HANDOFF.md). No previous firmware, receiver behavior, model, report or result was modified, and nothing was committed or pushed.
