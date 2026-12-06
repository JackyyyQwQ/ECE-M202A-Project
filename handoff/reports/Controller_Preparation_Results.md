# Controller resource preparation results

December 4, 2026 · `ECE-M202A-Project` · branch `feasibility-checkpoint` · commit `1cf5eaecb47aed4e5705b3ee1d4396b6c5926417`

**Ready for controller development against the working desktop replay.** Following the manual downloads, TensorFlow, checkpoint integrity, all environment/model checks, the single-recording replay, and the 25-recording comparison passed. No required resource blocker remains for this replay configuration. The existing environment and datasets were reused without recreation or recopying.

**Completed work and tests**

| Task | Result |
|---|---|
| Clone compatible Conda environment | Completed at `ECE-M202A-Project/.conda`; Python 3.11.18 runs from the new prefix |
| Dependencies | Manually installed TensorFlow **2.18.1** verified in the existing project environment; no package installation was needed during this follow-up |
| Verify packages | All 12 imports passed: TensorFlow, torch/torchaudio 2.11.0, NumPy 1.26.4, SciPy 1.17.1, pandas 2.3.3, soundfile 0.14.0, librosa 0.11.0, sed_eval 0.2.1, dcase_util 0.2.20, yt-dlp 2026.10.26, and pkg_resources from setuptools 81.0.0 |
| Installed-package consistency | `pip check` passed: no broken requirements |
| DCASE model source | Clean independent clone at `cache/DESED_task`, pinned to `c6bcb45b8b986ccde5c56bb86eefaf9d19b2320c` |
| DCASE2019 metadata source | Clean independent clone at `cache/DCASE2019_task4`, pinned to `90d35b6191a5d8de05bca816ebc1a836e4a83a00` |
| Official checkpoint | Manually downloaded archive verified, legacy checkpoint extracted and SHA-256 verified; details below |
| Small CNN, PyTorch release | Strictly loaded existing weights and executed in evaluation/inference mode; input `[1,1,56,128]`, finite output `[1,14,128]`, 3,776 parameters |
| Small CNN, deployed int8 release | Integrity and TFLite execution passed; input `[1,56,128,1]`, output `[1,14,1,128]`; replay selects the existing five-frame output slice |
| Large CNN and BiGRU | Frozen checkpoint loaded successfully; 4,096 PCM samples produced finite CNN features `[4,128]` and BiGRU/head probabilities `[4,10]` |
| Audio stack | Read the real 44.1 kHz fixture WAV, resampled to 160,000 samples at 16 kHz, and checked finite outputs |
| One-recording hardware-calibrated replay | Passed, exit 0; one recording, two policies × two deadlines; 3.48 s wall time |
| 25-recording comparison | Passed, exit 0; 25 recordings, five policies × two deadlines; 7.45 s wall time |
| ALERT reference | Still absent locally. Previous clone failed on DNS; source inspection remains pending and is not required for existing replay execution. No new clone was attempted in this follow-up |

The previously prepared Conda environment and clean source copies were retained. `MPLCONFIGDIR` was set to the project's ignored `cache/matplotlib` directory for the checks and replay runs. TensorFlow emitted a LiteRT migration warning, but its pinned TFLite interpreter worked; no interpreter or model changes were made.

Use the prepared interpreter directly:

```bash
cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project
./.conda/bin/python --version
```

**Datasets and integrity**

Both corpora were copied from `/Users/weizz/UCLA/2026_Fall/M202/Project/ECE-M202A-feasibility/data/raw/` into the current project's corresponding `data/raw/` paths. Existing data was not downloaded.

| Corpus | Copied WAVs | Events in available audio | Verification |
|---|---:|---:|---|
| Synthetic, `dcase2019` | 2,045 | 6,032 | Every WAV SHA-256 matches both the source file and its existing manifest; annotation hash matches; archive MD5 verified |
| Real validation, `dcase2019_validation_youtube` | 915 | 3,364 | Every WAV SHA-256 matches both the source file and its existing manifest; annotation hash matches |

All 2,960 WAV headers were readable during the original integrity audit. This follow-up rechecked recording identities/counts and annotation hashes against the saved manifest, and rehashed all 25 selected evaluation WAVs successfully. The complete validation TSV contains 1,168 recording identities and 4,236 nonempty event annotations. The available 915 recordings are an exact subset of the historical 916, missing only `Yw4-k89IIsLw_160.000_170.000.wav`; no replacement was attempted. Results below use a 25-recording subset of this 915-recording population, not the historical full benchmark.

The [dataset manifest](ECE-M202A-Project/output/preparation/resource_setup/dataset_manifest.json) records source/destination paths, per-file hashes, sizes, audio formats, durations, annotation hashes, counts, and the historical-population difference. This manifest records provenance, **not** a controller training/validation split. The leakage considerations in [the preparation audit](Controller_Training_Preparation.md) still apply.

Frozen model hashes verified:

- `student.pt`: `44a17127290d0197f6848913b19cda019cbcb4d93da87b17a4a310ac11da0aca`
- `student_int8_block5.tflite`: `94ff10d1e983ca529249372ce2db44f603b827d94f6bf6255fceb9cf60406a6e`

The downloaded `checkpoints/dcase2023/baseline.zip` is 69,254,691 bytes and matches expected MD5 `65e89bb452e141267e41e5c849e05ac8`. Only `ckpt/legacy_epoch=176-step=20886.ckpt` was extracted into `checkpoints/dcase2023/legacy_epoch=176-step=20886.ckpt`: 18,511,525 bytes, expected SHA-256 `16a7f4cef26265ce68623bc275a0dac0cdac1d0aa72c1ace4d89ff6c4d5fc4ce`. See [checkpoint verification](ECE-M202A-Project/output/preparation/resource_setup/checkpoint_verification.json).

**Baseline results and saved evidence**

Both successful commands used the current hardware-calibrated runner and the existing measured timing:

```bash
export MPLCONFIGDIR="$PWD/cache/matplotlib"
./.conda/bin/python -u receiver/replay_controller_eval.py \
  --clip YzY_7jujh3t4_300.000_310.000.wav \
  --deadlines 1000 1200 --pcm-budget-bytes 9000 \
  --policies report adaptive --seed 2026 \
  --output output/controller/preparation_one_clip.json

./.conda/bin/python -u receiver/replay_controller_eval.py \
  --limit 25 --seed 2026 --deadlines 1000 1200 \
  --pcm-budget-bytes 9000 --adaptive-guard-ms 0 \
  --policies report lookahead-one-batch uncertainty-refine adaptive-no-pcm adaptive \
  --output output/controller/preparation_smoke25.json
```

The single-recording run exercised both optional actions: adaptive made seven LOOKAHEAD decisions at 1.0 s and ten at 1.2 s, plus one REFINE request at each deadline. REPORT timely boundary F1 was 0.533333 at both deadlines; adaptive scored 0.615385 and 0.461538 respectively. Increasing the deadline changes adaptive's actions, so its score need not improve monotonically.

The 25-recording run produced all ten expected policy/deadline rows. Selection was independently checked against the seed-2026 sampling of the current 915 files. Each row evaluated 3,625 frames. Results are **timely boundary micro-F1**, not historical event F1:

| Policy | F1, 1.0 s | F1, 1.2 s | Mean frame delay, 1.0 / 1.2 s (ms) | Total PCM wire bytes, 1.0 / 1.2 s |
|---|---:|---:|---:|---:|
| REPORT | 0.445652 | 0.478261 | 700.4 / 700.4 | 0 / 0 |
| LOOKAHEAD one batch | 0.162651 | 0.379518 | 1009.0 / 1009.0 | 0 / 0 |
| Uncertainty REFINE | 0.397759 | 0.476190 | 754.2 / 754.2 | 205,111 / 205,111 |
| Adaptive without PCM | 0.420455 | 0.387500 | 712.4 / 749.7 | 0 / 0 |
| Adaptive | 0.385475 | 0.406154 | 757.7 / 775.8 | 205,149 / 171,119 |

Immediate REPORT had the highest timely F1 in this sample. Adaptive issued 24 REFINE requests at 1.0 s and 20 at 1.2 s; the uncertainty policy issued 24 at each deadline. The byte figures are retrieval traffic summed across the 25 clips, not all system communication. These runs validate the complete inference/action/scoring path; they do not replace a full-population benchmark or establish a learned policy's value.

Artifacts are separate from committed results:

- [Package and model checks](ECE-M202A-Project/output/preparation/resource_setup/environment_model_checks.json), [execution log](ECE-M202A-Project/output/preparation/resource_setup/environment_model_checks.log), and [installed package snapshot](ECE-M202A-Project/output/preparation/resource_setup/pip_freeze.txt).
- [Single-recording results](ECE-M202A-Project/output/controller/preparation_one_clip.json), [log](ECE-M202A-Project/output/preparation/resource_setup/replay_one_clip.log), and [command/exit status/timing](ECE-M202A-Project/output/preparation/resource_setup/replay_one_clip_status.json).
- [25-recording results](ECE-M202A-Project/output/controller/preparation_smoke25.json), including per-policy counts and paired bootstrap intervals; [log](ECE-M202A-Project/output/preparation/resource_setup/replay_smoke25.log), [command/exit status/timing](ECE-M202A-Project/output/preparation/resource_setup/replay_smoke25_status.json), and [result validation](ECE-M202A-Project/output/preparation/resource_setup/replay_smoke25_validation.json).
- Earlier blocked checks and the failed one-recording log were preserved under `output/preparation/resource_setup/before_manual_downloads/`. Original download/clone failure logs remain as historical evidence, not current blocker status.

**Readiness and remaining decisions**

- **Desktop preparation is complete for the requested checks.** All frozen components and three actions run on the laptop; no Nano connection is needed.
- The missing historical clip is accepted and does not prevent development. The complete 915-recording benchmark was not run in this task.
- ALERT source inspection remains pending and is optional for replay readiness; it is still needed before directly reusing that implementation.
- Controller splits, source-overlap handling, observation/action/episode contracts, architecture, reward, and the experience exporter remain future work. No controller training dataset or learned controller has been produced. Refer to the original audit for leakage and simulator limitations.

The saved verification script, `output/preparation/resource_setup/verify_environment_models.py`, now exits 0. It can be rerun with the existing `.conda/bin/python` if the environment changes.

No learned controller was implemented or trained. No existing model weights, DSP, firmware, controller logic, or committed results were modified. No public evaluation dataset was downloaded; no commit or push was made. The pre-existing untracked `answers.txt` remains untouched.
