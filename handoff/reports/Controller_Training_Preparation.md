# Controller training preparation

Audit date: December 4, 2026. Repository: `ECE-M202A-Project`, branch `feasibility-checkpoint`, HEAD `1cf5eae`. This report uses the current hardware-calibrated desktop replay, `receiver/replay_controller_eval.py`, rather than the older `scripts/controller_sim.py`.

**Status: preparation is feasible entirely on the laptop, but this checkout is not ready to execute the full baseline yet. Most audio already exists in a sibling checkout; the DCASE checkpoint, TensorFlow, and clean upstream model checkout still need preparation. No learned-controller training dataset or training runner exists.**

Scope: inspect resources, methodology, reproduction commands, data provenance, and replay limitations. No packages were installed; no datasets or weights were downloaded; no models, DSP, firmware, or controller logic were changed; no controller was implemented or trained. Architecture, episode definition, reward, and final split allocation remain open. The existing untracked `ECE-M202A-Project/answers.txt` was left untouched.

All setup/generation commands below are instructions for a later preparation run, not actions already completed. Model 1/Model 2 are referred to by their concrete components below to avoid ambiguity: the released compact encoder and the frozen reference CNN/BiGRU/heads remain unchanged.

**1. ALERT: verified methodology and the boundary of this review**

ALERT separates a pretrained classifier from a trigger policy. It constructs an offline interaction buffer by evaluating wait/trigger alternatives at sampled times, then trains Double DQN from that fixed buffer. Candidate observations summarize available classifier outputs and time; trigger forces a classification, and the horizon forces a final decision. Validation rollouts select training checkpoints. Its exhaustive buffer argument relies on both actions being covered in its particular stopping problem. Appendix A.3 separates classifier and trigger training data: 70/30 overall train/test, half of training for each component, and 30% of trigger data for validation. These are reference procedures, not adopted project settings. The paper explores terminal and incremental costs; neither is selected here. Source: [ALERT v2, sections 3.1–3.6 and Appendix A.3](https://arxiv.org/html/2502.06584v2).

The [official implementation link](https://github.com/aurelien-renault/ALERT) is supplied by both the user and paper. The repository, raw README/requirements URLs, and GitHub API could not be retrieved in this session; a second web tool also failed. Shell HTTPS requests failed DNS resolution in this execution environment. This does not establish that the repository is unavailable to the user. Its current commit, license, exact dependencies, files, and executable training commands are **unverified**. No substitute repository was used. Do not infer that Stable-Baselines3, Gymnasium, or a particular package version is required by the official implementation.

Our adaptation introduces additional consequences absent from a simple stop/wait abstraction: REFINE changes detector features, consumes a shared byte budget, and delays later arrivals; REPORT finalizes a frame while the recording continues. A three-action transition buffer must therefore represent reachable histories, not merely attach a third label to a static table of classifier predictions. This is a project-specific inference from the replay code, not a finalized controller design.

**2. What the current laptop replay actually requires**

```text
Validation WAV + strong annotations
        │
        ├─ encode_clip: PCM16 → fixed DSP → rolling 2 s scaling
        │               → released block-five int8 CNN
        │
        ├─ committed hardware measurements → modeled arrival/transfer schedule
        │
        └─ frozen DCASE CNN/BiGRU + rule policy
                        ↓
              boundary and timely-boundary scores
```

The Nano is unnecessary for desktop encoding, replay, scoring, or future controller learning. The runner imports USB helper modules but does not open a serial port. On this Mac those imports use standard-library POSIX facilities; `pyserial` is not required by the current receiver.

Required execution inputs are: compatible Python packages; the current block-five `.tflite`; validation WAVs/TSV; the legacy DCASE 2023 checkpoint; the pinned, clean DESED model-code checkout; and three committed timing JSON files. The `.pt` student weights, synthetic training corpus, and historical distillation caches are **not needed just to run the current baseline**.

Sources: [replay](ECE-M202A-Project/receiver/replay_controller_eval.py), [USB inference and frozen model location](ECE-M202A-Project/receiver/usb_detect.py), [checkpoint loader](ECE-M202A-Project/scripts/pretrained_sed.py).

**3. Local resource inventory**

Useful absolute locations:

```text
Current repo:
/Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project

Reusable audio/2019 metadata checkout:
/Users/weizz/UCLA/2026_Fall/M202/Project/ECE-M202A-feasibility

Existing project Python environment:
/Users/weizz/UCLA/2026_Fall/M202/Project/ECE-M202A-Project/.conda

Existing DCASE model-code clone:
/Users/weizz/UCLA/2026_Fall/M202/Project/Audio_Data/DESED_task
```

| Resource | Current checkout | Elsewhere locally / readiness |
|---|---|---|
| `.conda` environment | Absent | Sibling project environment exists; relevant imports pass, but TensorFlow is absent |
| Validation audio | Absent | 915 WAVs in sibling feasibility checkout; all match their local SHA-256 manifest |
| Validation annotations | Absent from expected runtime path | Complete official TSV exists locally: 1,168 filenames, 4,236 nonempty event rows |
| Historical 916-clip manifest | Present in result JSON | Exactly one historical WAV is missing locally; see below |
| Synthetic audio/labels | Absent from expected runtime path | 2,045 WAVs and 6,032 events locally; all WAV hashes and archive MD5 verified |
| Public evaluation WAVs | Absent | No public audio found in the audited project tree; 692-clip public metadata exists in the 2019 clone |
| DCASE 2023 checkpoint | Absent | No matching `.ckpt` found in the audited project tree |
| Pinned 2023 upstream code | Absent at `cache/DESED_task` | Local `Audio_Data/DESED_task` has correct commit, but untracked `.DS_Store` files make the loader reject that checkout |
| Pinned 2019 metadata/code | Absent at `cache/DCASE2019_task4` | Clean clone exists in sibling feasibility checkout at the required commit |
| Compact `.pt` weights | Present | Four committed student runs, including current width 0.125 |
| Current block-five TFLite + metadata | Present | SHA-256 matches the committed deployment metadata |
| Per-frame/older quantized exports | Present for newer rolling-normalization runs | Do not substitute these for the current block-five model |
| Timing measurements and result summaries | Present | Sufficient to parameterize desktop replay without hardware |
| `cache/distill/*.npz` | Absent | No current-path distillation caches found in the audited project tree; optional for this task |
| Historical custom-model arrays | Not in current checkout | Old feasibility arrays exist in `Audio_Data/runs/`; incompatible with the current encoder/protocol |
| Controller split manifests | Absent | Must be defined separately from old encoder/custom-model splits |
| Controller transition/experience buffer | Absent | Must be generated after the observation/action/episode contract is agreed |
| ALERT source checkout | Not found in inspected project tree | Retrieval and dependency inspection remain pending |

Search scope was the M202 project tree, registered Conda environments, and relevant local metadata. Access to `~/Downloads` was denied, so “missing locally” here is scoped to the inspected locations, not a claim about every directory or teammate machine.

The missing historical validation recording is:

```text
Yw4-k89IIsLw_160.000_170.000.wav
YouTube source: w4-k89IIsLw, interval 160–170 seconds
```

The 915 local names are an exact subset of the saved 916 names, with no extras. They contain 3,364 annotated events; the missing clip contributes seven, making the historical 3,371. Local manifest checks verify the local copies, but the current committed replay summary does not contain original audio hashes. Matching filenames alone cannot establish byte-identical reproduction of the original team's audio.

**4. Python environment and dependencies**

Host: macOS ARM64. The shell's `python3` is Apple Python 3.9.6 and lacks the ML/audio dependencies. Use a Python 3.11 project environment. Conda, `uv`, FFmpeg, Git, curl, and unzip are installed. Approximately 202 GiB was available on the volume during inspection.

| Package | Repository requirement | Existing sibling project environment |
|---|---|---|
| Python | 3.11 | 3.11.18 |
| torch / torchaudio | 2.11.0 / 2.11.0 | Both installed; imports passed |
| numpy | >=1.26,<2 | 1.26.4; import passed |
| scipy | 1.17.1 | Installed; import passed |
| pandas | >=2,<3 | 2.3.3; import passed |
| soundfile | 0.14.0 | Installed; import passed |
| librosa | 0.11.0 | Installed; import passed |
| sed_eval | 0.2.1 | Installed; import passed |
| tensorflow | 2.18.1 | **Missing** |
| yt-dlp | 2026.10.26 | Installed; import passed |
| setuptools / pkg_resources | Not pinned in project | 81.0.0; `pkg_resources` import passed, with deprecation warning |

`sed_eval` is indirectly needed even by the newer replay because `encode_clip` imports `distill_cnn`, which imports `lookahead_sweep`. `dcase_util` uses the deprecated `pkg_resources`; retaining the locally verified setuptools version avoids silently losing that API. A separate environment, `/opt/anaconda3/envs/m202a-audio-fixed`, has torch 2.14.1, NumPy 2.4.6, pandas 3.1.0, and several missing packages; it is not equivalent to the recorded requirements.

The current desktop replay uses TensorFlow's TFLite interpreter and PyTorch on CPU. A GPU, CUDA, Zephyr, Docker, flashing utilities, and a connected Nano are not required. Future learning-framework dependencies remain undecided. Full upstream DCASE training dependencies, BEATs weights, and its training entry points are not required to instantiate this frozen legacy detector.

Choose **one** environment setup route, from the current repo:

```bash
cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project

# Route A: create a fresh environment from the repository configuration.
conda env create --prefix ./.conda --file environment.yml
./.conda/bin/python -m pip install 'setuptools==81.0.0'
./.conda/bin/python -m pip check
```

Alternatively, clone the compatible local environment into this checkout, then complete it. This leaves the original environment unchanged:

```bash
conda create --yes --prefix ./.conda --clone \
  /Users/weizz/UCLA/2026_Fall/M202/Project/ECE-M202A-Project/.conda
./.conda/bin/python -m pip install -r requirements.txt 'setuptools==81.0.0'
./.conda/bin/python -m pip check
```

Neither package installation nor fresh dependency resolution was tested in this audit. Preserve repository pins first; diagnose installation errors rather than silently upgrading the frozen inference stack. Verify afterward:

```bash
./.conda/bin/python - <<'PY'
import sys
import numpy, scipy, pandas, soundfile, torch, torchaudio, tensorflow, sed_eval
Interpreter = tensorflow.lite.Interpreter
print(sys.version)
print('torch', torch.__version__, 'torchaudio', torchaudio.__version__)
print('tensorflow', tensorflow.__version__, 'numpy', numpy.__version__)
PY
```

Sources: [environment.yml](ECE-M202A-Project/environment.yml), [requirements.txt](ECE-M202A-Project/requirements.txt), local package metadata and import checks.

**5. Frozen model assets and exact recovery commands**

The active compact encoder is:

```text
models/distill/ds_w0125_window2/student_int8_block5.tflite
size: 17,712 bytes
SHA-256: 94ff10d1e983ca529249372ce2db44f603b827d94f6bf6255fceb9cf60406a6e
metadata: models/distill/ds_w0125_window2/student_int8_block5.json
output scale: 0.11483673751354218
output zero point: 9
feature dimension: 128
sample rate: 16,000 Hz
feature stride: 1,024 samples (64 ms)
```

The current `.pt` student is also present (37,143 bytes; SHA-256 `44a17127290d0197f6848913b19cda019cbcb4d93da87b17a4a310ac11da0aca`). Older `ds_mse`, `ds_w025`, and `ds_w025_window2` weights are present for historical experiments. No encoder retraining or re-export is necessary. In particular, do not run `export_tflite.py` as a preparation shortcut: it can rewrite firmware headers and produce a different calibration/export.

The DCASE loader requires a **clean checkout** at commit `c6bcb45b8b986ccde5c56bb86eefaf9d19b2320c`. It loads the legacy checkpoint's `sed_student` weights and exact mel-filter/window buffers. The full CNN is needed for REFINE; the BiGRU and heads are needed for all policies. Preserve the existing [0,1] normalization logic.

To obtain a clean local clone without changing the existing clone or its `.DS_Store` files:

```bash
mkdir -p cache
git clone --no-hardlinks \
  /Users/weizz/UCLA/2026_Fall/M202/Project/Audio_Data/DESED_task \
  cache/DESED_task
git -C cache/DESED_task checkout --detach c6bcb45b8b986ccde5c56bb86eefaf9d19b2320c
git -C cache/DESED_task status --porcelain
```

The final command must print nothing. If the local source is unavailable, replace the clone command with:

```bash
git clone https://github.com/DCASE-REPO/DESED_task.git cache/DESED_task
git -C cache/DESED_task checkout --detach c6bcb45b8b986ccde5c56bb86eefaf9d19b2320c
```

Download and verify the missing official checkpoint:

```bash
mkdir -p checkpoints/dcase2023
curl --fail --location --retry 3 \
  --output checkpoints/dcase2023/baseline.zip \
  https://zenodo.org/records/7759146/files/dcase2023_task4_baseline.zip

./.conda/bin/python - <<'PY'
from pathlib import Path
import hashlib, zipfile
folder = Path('checkpoints/dcase2023')
archive = folder / 'baseline.zip'
assert hashlib.md5(archive.read_bytes()).hexdigest() == '65e89bb452e141267e41e5c849e05ac8'
name = 'legacy_epoch=176-step=20886.ckpt'
with zipfile.ZipFile(archive) as z:
    data = z.read('ckpt/' + name)
assert hashlib.sha256(data).hexdigest() == '16a7f4cef26265ce68623bc275a0dac0cdac1d0aa72c1ace4d89ff6c4d5fc4ce'
dest = folder / name
if dest.exists():
    assert dest.read_bytes() == data, 'Existing checkpoint differs; stop and inspect'
else:
    dest.write_bytes(data)
print('Checkpoint verified:', dest)
PY
```

Archive source and MD5 were verified against the [official Zenodo model record](https://zenodo.org/records/7759146), approximately 69.3 MB. The expected extracted checkpoint SHA-256 and archive member path come from the repository's [reproduction notes](ECE-M202A-Project/docs/dcase2019_model_comparison.md) and [saved public evaluation metadata](ECE-M202A-Project/results/public_eval_summary.json). No 2019 detector weights are needed for current controller replay.

Validate frozen assets and model loading after setup:

```bash
./.conda/bin/python - <<'PY'
from pathlib import Path
import hashlib, json
import tensorflow as tf
from scripts.pretrained_sed import load_detector, CHECKPOINT
p = Path('models/distill/ds_w0125_window2/student_int8_block5.tflite')
meta = json.loads(p.with_suffix('.json').read_text())
assert hashlib.sha256(p.read_bytes()).hexdigest() == meta['model_sha256']
tflite = tf.lite.Interpreter(model_path=str(p), experimental_preserve_all_tensors=True)
tflite.allocate_tensors()
assert tuple(tflite.get_input_details()[0]['shape']) == (1, 56, 128, 1)
print('TFLite output:', tflite.get_output_details()[0]['shape'])
model, mel, config = load_detector(Path('cache/DESED_task'), CHECKPOINT)
print('Frozen detector loaded; frontend:', mel.n_fft, mel.hop_length, mel.n_mels)
PY
```

**6. Datasets, sizes, previous use, and leakage**

| Dataset | Size / labels | Local availability | Previous project use and implications |
|---|---|---|---|
| DCASE2019 synthetic | 2,045 ten-second mixtures, 6,032 strongly timed events | Complete in sibling checkout | Compact encoders trained on audio/teacher features: 1,943 fit, 102 holdout; not an untouched encoder-independent test set |
| DCASE2019 real validation | 1,168 official recordings, 4,236 events | Labels complete; 915 WAVs / 3,364 events | Historical 916 available clips repeatedly used for normalization, widths, thresholds, guards, oracle and policy experiments; development data, not fresh test data |
| DCASE2019 public evaluation | 692 recordings, 2,765 events | Labels locally available; audio not found in audited tree | Frozen reference detectors already evaluated here; reserved for frozen controller comparisons, not reward/architecture tuning; overlap caveats apply |
| DCASE2019 weak training metadata | 1,578 recordings, clip-level labels | Metadata only in inspected clone | No onset/offset supervision from these labels alone; not a ready replacement for strongly labeled controller episodes |
| DCASE2019 unlabeled in-domain metadata | 14,412 recordings | Metadata only in inspected clone | No direct supervised boundary reward/evaluation labels |
| Old custom-model processed synthetic copy | Same 2,045 mixtures | `Audio_Data/processed_audio/wav` plus manifests | Legacy split: 1,636 train / 204 val / 205 test; different experiment, not current controller or student split |

The 2018 validation subsets in the 2019 metadata (288 + 880 recordings) make up the same 1,168-recording validation collection. They are not additional independent data. Likewise, multiple local synthetic copies are copies of one corpus, not independent training/evaluation sets.

The encoder's 102 held-out clips were used to choose its best checkpoint by feature loss. The export calibration code samples across the synthetic corpus, including possible holdout clips. The recorded 1,943/102 split is generated by `torch.randperm` with seed 2026 over sorted filenames. Recover and persist those identities before making claims about disjointness; counts alone are insufficient. No original current-controller train/validation/test split exists.

Concrete overlap audit from locally available official metadata:

- No exact filename overlap was found between official validation and public evaluation.
- They **do share source video `L3SIlxdLGxI`**: validation `YL3SIlxdLGxI_340.000_350.000.wav`, public `L3SIlxdLGxI_65_75.wav`. These are different time intervals, but a source-video overlap. Group by video ID if claiming source-disjoint evaluation; retain the public clip for final evaluation and exclude/group the related development clip accordingly when defining future training splits. Historical baseline reproduction should keep its original population and label this caveat.
- The 2019 weak/unlabeled training lists share four source videos with public evaluation: `AaeemnJDijQ`, `W7GdMZgJy64`, `WP8aI1IXNCQ`, `aBA1eEsIktM`. This reproduces the repository's known-overlap warning. The earlier 688-recording sensitivity check excludes those four public clips; it does not account for every possible source overlap.
- No available-validation source-video overlap was found with those published 2019 weak/unlabeled lists. This is a limited metadata audit, not proof that the 2023 pretrained checkpoint never saw related source audio.

The pinned 2023 recipe refers to synthetic21 training/validation, weak and unlabeled audio, and optional strongly labeled AudioSet. Its real `validation.tsv` is used as dev-test. The exact checkpoint's training provenance cannot be fully reconstructed without its configuration and source manifests. Keep pretrained-model exposure distinct from controller train/test leakage.

A future controller split must be by recording/source, not by frames, windows, transition rows, or alternative actions from one clip. Keep all branches, PCM crops, and histories from one source in one partition. Fit any controller scaler, confidence bins, class weights, or calibration only on its training partition. Synthetic source events/backgrounds may recur across mixtures; source-disjoint splitting needs provenance beyond the timed-label CSV, and no JAMS files were found in the inspected synthetic directory.

Possible roles remain to discuss: synthetic audio could supply controller training episodes; a held-out real development partition could support selection. However, synthetic inputs already seen by the frozen encoder differ from ALERT's clean classifier/trigger data separation, and the real validation set has already influenced many project choices. Do not describe a newly carved development subset as historically untouched. Do not use the public evaluation set to choose the state representation, reward, or architecture.

Sources: [student training metadata](ECE-M202A-Project/models/distill/ds_w0125_window2/train.json), [split and normalization implementation](ECE-M202A-Project/scripts/distill_cnn.py), [calibration sampling](ECE-M202A-Project/scripts/export_tflite.py), [historical replay population](ECE-M202A-Project/results/distill/ds_w0125_window2_controller_replay.json), local official TSVs.

**7. Audio/annotation recovery: prefer verified local copies**

From the current repository root, copy the canonical available validation corpus into the expected path. This uses a new directory and refuses to overwrite an existing one:

```bash
./.conda/bin/python - <<'PY'
from pathlib import Path
import shutil
src = Path('/Users/weizz/UCLA/2026_Fall/M202/Project/ECE-M202A-feasibility/data/raw/dcase2019_validation_youtube')
dst = Path('data/raw/dcase2019_validation_youtube')
dst.parent.mkdir(parents=True, exist_ok=True)
shutil.copytree(src, dst)
print('Copied validation corpus to', dst)
PY
```

The verified local validation WAVs total 1,591,975,574 bytes. A copy keeps later downloads and manifest writes from changing the sibling checkout. Do not symlink a directory and then run a downloader that mutates its contents unless that shared-write behavior is explicitly intended.

For official validation metadata and download support, obtain the clean 2019 checkout:

```bash
mkdir -p cache
git clone --no-hardlinks \
  /Users/weizz/UCLA/2026_Fall/M202/Project/ECE-M202A-feasibility/cache/DCASE2019_task4 \
  cache/DCASE2019_task4
git -C cache/DCASE2019_task4 checkout --detach 90d35b6191a5d8de05bca816ebc1a836e4a83a00
```

Remote alternative: `git clone https://github.com/turpaultn/DCASE2019_task4.git cache/DCASE2019_task4`, followed by the same checkout. The labels used by the downloader are `dataset/metadata/validation/validation.tsv` at that revision.

For the missing historical clip, obtaining the team's original WAV and its hash is the strongest reproduction route. To attempt a fresh download of only that clip with the existing downloader helper:

```bash
./.conda/bin/python - <<'PY'
from scripts.fetch_validation import OUT, fetch
import json
(OUT / 'wav').mkdir(parents=True, exist_ok=True)
result = fetch('Yw4-k89IIsLw_160.000_170.000.wav', [], 1)
print(json.dumps(result, indent=2))
if result['status'] != 'ok':
    raise SystemExit('Clip unavailable: retain a clearly labeled 915-clip reproduction')
PY
```

This helper does not rewrite the corpus manifest; record the new file's hash in the preparation manifest below. Downloading a fresh copy cannot guarantee it matches the historical audio. Do not fabricate or substitute a different recording if it is unavailable.

To download/retry the full official validation list instead:

```bash
./.conda/bin/python scripts/fetch_validation.py --workers 3 --retries 1
```

This requires FFmpeg and the pinned yt-dlp package, reads official start/end times from filenames, and writes `wav/`, `validation.tsv`, `manifest.json`, `missing.tsv`, and `log.jsonl`. It may produce a different available population than either 915 or 916; the replay CLI otherwise uses all locally available labeled WAVs. The `--cookies-from-browser` option exists if a user elects to provide authenticated browser access; it is not part of the default instructions.

Synthetic audio is optional for baseline reproduction but potentially useful for later controller experiences. Copy its verified corpus if needed:

```bash
./.conda/bin/python - <<'PY'
from pathlib import Path
import shutil
src = Path('/Users/weizz/UCLA/2026_Fall/M202/Project/ECE-M202A-feasibility/data/raw/dcase2019')
dst = Path('data/raw/dcase2019')
dst.parent.mkdir(parents=True, exist_ok=True)
shutil.copytree(src, dst)
PY
```

Remote alternative, using the repository's existing script:

```bash
./.conda/bin/python scripts/fetch_dcase_pilot.py --all
```

Source: [DCASE2019 synthetic archive](https://zenodo.org/records/2583796/files/Synthetic_dataset.zip), as specified in the downloader. Size 1,190,326,055 bytes; MD5 `06ebea7cc467ace800752bd21ec7178d`. The locally available archive matches both. Extracted WAVs total 1,803,780,314 bytes. Strong labels are `synthetic_dataset.csv` and use tab separation despite the extension. The source landing page was not retrievable through the web tool during this audit; the download URL and integrity values are independently present in local source records and code.

Public evaluation audio is not needed for initial training preparation. When preparing a frozen final evaluation:

```bash
./.conda/bin/python scripts/fetch_public_eval.py
```

This downloads [DESED_public_eval.tar.gz](https://zenodo.org/records/4560759/files/DESED_public_eval.tar.gz), verifies MD5 `c1bf328257523f7e93244f3c1b160eb4`, extracts 692 WAVs plus `public.tsv`, and writes per-file SHA-256 values. The [official record](https://zenodo.org/records/4560759) confirms the archive and checksum; size is 889,698,336 bytes. Downloading it does not make the current replay CLI support that dataset: its input root is hard-coded to validation. A future separate wrapper/data-source interface is needed for current-path public or synthetic evaluation; do not rename datasets to masquerade as validation.

**8. Freeze a reproduction manifest before comparing scores**

After copying/downloading audio, save names, annotation hash, and audio hashes independently of the downloader. This command also exposes the 915/916 mismatch and any newly available extras:

```bash
mkdir -p output/preparation
./.conda/bin/python - <<'PY'
from pathlib import Path
import csv, hashlib, json
root = Path('data/raw/dcase2019_validation_youtube')
labels = root / 'validation.tsv'
names = {r['filename'] for r in csv.DictReader(labels.open(), delimiter='\t')}
paths = sorted(p for p in (root / 'wav').glob('*.wav') if p.name in names)
expected = set(json.loads(Path('results/distill/ds_w0125_window2_controller_replay.json').read_text())['recordings'])
actual = {p.name for p in paths}
payload = {
    'repository_commit': '1cf5eae',
    'annotation_sha256': hashlib.sha256(labels.read_bytes()).hexdigest(),
    'recordings': [{'filename': p.name, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths],
    'missing_from_historical_916': sorted(expected - actual),
    'additional_to_historical_916': sorted(actual - expected),
}
Path('output/preparation/validation_manifest.json').write_text(json.dumps(payload, indent=2) + '\n')
print('Available:', len(actual))
print('Missing historical files:', payload['missing_from_historical_916'])
print('Additional files:', payload['additional_to_historical_916'])
PY
```

Do not claim exact historical reproduction unless the population matches. Even with matching population, document audio hashes and package versions because re-downloaded waveforms can differ. The existing `--limit 25` draws a seeded random subset of sorted paths; changing the full population changes that subset.

**9. Exact baseline commands using the current replay**

The following need the prepared environment, checkpoint, upstream code, and validation data. They do not connect to a device. The CLI and its flags were verified by running `--help` under the existing compatible environment; full inference was not run because TensorFlow/checkpoint are missing.

Start with the known hardware-fixture recording, evaluated here as a desktop WAV rather than truncated hardware fixture:

```bash
./.conda/bin/python -u receiver/replay_controller_eval.py \
  --clip YzY_7jujh3t4_300.000_310.000.wav \
  --deadlines 1000 1200 --pcm-budget-bytes 9000 \
  --policies report adaptive --seed 2026 \
  --output output/controller/preparation_one_clip.json
```

A 25-recording smoke run of the full baseline suite:

```bash
./.conda/bin/python -u receiver/replay_controller_eval.py \
  --limit 25 --seed 2026 --deadlines 1000 1200 \
  --pcm-budget-bytes 9000 --adaptive-guard-ms 0 \
  --policies report lookahead-one-batch uncertainty-refine adaptive-no-pcm adaptive \
  --output output/controller/preparation_smoke25.json
```

Immediate REPORT alone, across the available collection:

```bash
./.conda/bin/python -u receiver/replay_controller_eval.py \
  --seed 2026 --deadlines 1000 1200 --policies report \
  --output output/controller/preparation_report.json
```

Current rule-based adaptive policy and REPORT on identical recordings:

```bash
./.conda/bin/python -u receiver/replay_controller_eval.py \
  --seed 2026 --deadlines 1000 1200 --pcm-budget-bytes 9000 \
  --adaptive-guard-ms 0 --policies report adaptive \
  --output output/controller/preparation_report_adaptive.json
```

Reproduce the saved five-policy experiment across the available collection:

```bash
./.conda/bin/python -u receiver/replay_controller_eval.py \
  --seed 2026 --deadlines 1000 1200 \
  --pcm-budget-bytes 9000 --adaptive-guard-ms 0 \
  --policies report lookahead-one-batch uncertainty-refine adaptive-no-pcm adaptive \
  --output output/controller/preparation_full_suite.json
```

To reproduce the guard follow-up separately:

```bash
./.conda/bin/python -u receiver/replay_controller_eval.py \
  --seed 2026 --deadlines 1000 1200 --pcm-budget-bytes 9000 \
  --adaptive-guard-ms 200 --policies report adaptive-no-pcm adaptive \
  --output output/controller/preparation_guard200.json
```

`report` must be included in every `--policies` list because the runner computes paired differences against it. The default budget is **per recording**, not kB/s. Use separate output files; do not overwrite committed reference JSONs. These commands reproduce the protocol on the available population; they do not bypass the missing historical recording.

Historical targets for the saved 916 recordings, useful for diagnosing reproduction:

| Policy | Timely boundary F1 at 1.0 s | At 1.2 s |
|---|---:|---:|
| REPORT | 0.331978 | 0.354150 |
| Fixed wait one batch | 0.105272 | 0.287259 |
| Uncertainty REFINE | 0.297438 | 0.355228 |
| Adaptive without PCM | 0.304584 | 0.312805 |
| Adaptive | 0.282470 | 0.314726 |
| Guarded adaptive without PCM | 0.331978 | 0.359777 |

The last row belongs to the separate 200 ms guard experiment. It is a useful additional comparator, not a replacement for reporting the original rule baseline.

The fixed timing inputs are already committed:

```text
results/distill/ds_w0125_window2_pcm_usb_stream_no_request.json
results/distill/ds_w0125_window2_pcm_usb_stream.json
results/distill/ds_w0125_window2_usb_detect_refine.json

Derived values:
first arrival: 1,146 ms
batch interval: 320 ms
REFINE retrieval + host recomputation: 105.421 ms
later-batch contention penalty per request: 61.704 ms
BiGRU compute allowance: 14 ms first prefix, 2 ms later prefixes
```

Source: [timings() and CLI](ECE-M202A-Project/receiver/replay_controller_eval.py), [saved primary comparison](ECE-M202A-Project/results/distill/ds_w0125_window2_controller_replay.json), [guard results](ECE-M202A-Project/results/distill/ds_w0125_window2_controller_replay_guard200.json).

**10. Feature caches and generated data: required versus optional**

| Artifact | Needed now? | Existing generator / status |
|---|---|---|
| Current block-five features from WAVs | Yes, computed automatically in replay | `encode_clip()`; currently held in memory, not persisted |
| BiGRU prefix predictions | Yes, computed automatically | Per-clip in-memory cache; must depend on arrival prefix and refinement history |
| Raw PCM for feasible REFINE actions | Yes | Loaded/resampled by `encode_clip`; entire PCM stays in the simulator, though policy visibility must remain restricted |
| `cache/distill/synthetic.npz`, `validation.npz` | No for new replay | `scripts/distill_cnn.py cache` |
| `synthetic_db.npz`, `validation_db.npz`, `db_stats.npz` | No for new replay | `scripts/distill_cnn.py cache-db`, after `cache` |
| `output/distill/<run>/validation_features.npz` | No for new replay | `scripts/distill_cnn.py eval --run <run>`; historical float/student path, not deployed block-five cache |
| Hardware `pcm_fixture.h` and expected vectors | No for laptop baseline | `scripts/prepare_pcm_probe.py`; hardware fixture generation is optional |
| Frozen-controller transitions and episode outcomes | Yes for later learning | **No current exporter or CLI command** |
| Split/provenance/configuration manifests | Yes before learning | Must be created after split policy is agreed |

If historical diagnostic caches are needed later, the existing commands are:

```bash
./.conda/bin/python scripts/distill_cnn.py cache
./.conda/bin/python scripts/distill_cnn.py cache-db
./.conda/bin/python scripts/distill_cnn.py eval --run ds_w0125_window2
```

These require the synthetic and real corpora plus the reference detector. They do not train the encoder, but are unnecessary for current baseline execution. Whole-clip teacher/student score arrays must not be treated as online controller observations. A new cache for the current path should use the exact released block-five int8 model and record audio/model/DSP hashes, sample timestamps, normalization resets, and arrival schedule.

**11. Experiences that will need to be generated later**

The current runner chooses hard-coded policy names internally and returns boundary reports, request locations, delays, action counts, and byte counts. Its output JSON stores recording names, aggregate metrics, and bootstrap intervals. It does not persist every observation, action alternative, next observation, or per-recording trajectory. The position-oracle summary also lacks the per-candidate examples needed to train a controller.

Before generating training data, agree on an environment/observation contract while keeping frozen inference components unchanged. Preparation requirements, not architecture choices, are:

1. **Recording identities and split membership.** Every transition must trace back to one recording/source group, label file, and data checksum.
2. **Information available before an action.** Save arrived compact features/prefix probabilities, active-event hysteresis state, reporting cursor, prior optional-action status, available PCM interval, remaining bytes, and clocks/deadline slack. Which of these become model inputs is a later design decision.
3. **Feasible alternatives and their consequences.** For a reachable state, simulate legal REPORT, LOOKAHEAD, and REFINE alternatives. Preserve feature changes, queue order, request/arrival timing, byte consumption, and subsequent event-state updates. A previously refined history cannot reuse an unrefined next-state prediction.
4. **Raw outcome components.** Save time elapsed, report timestamps, PCM/application bytes, boundary outputs, and evaluation labels/counts separately. A scalar reward can then be defined later without regenerating audio inference merely because tradeoff weights changed.
5. **Next-state and termination information.** Record action duration, recording end, frame finalization, forced decisions, and validity masks. A REPORT does not end the full recording. The eventual episode unit and discount/time handling remain undecided.
6. **Frozen-model provenance.** Log compact-model and checkpoint hashes, upstream commit, DSP constants, quantization, package versions, and timing-model version with the cache/buffer.

A rule-policy-only trajectory dataset covers its own choices; it does not show what omitted actions would have done. Conversely, enumerating three actions on only the unrefined path does not cover all histories reachable after earlier REFINE or WAIT decisions. The scope of branching/coverage must be specified before applying an offline-RL training method. No exhaustive-coverage guarantee follows from having three action columns.

Labels, future evidence, oracle choices, and after-retrieval teacher outputs may be used to evaluate simulated outcomes, but must not be leaked into pre-action observations. The ten detector outputs are independent multilabel sigmoid scores; treating them as a mutually exclusive class distribution or using a single argmax label would discard simultaneous sounds. Audio duration/remaining future clip length is also privileged information for a truly live stream unless the task explicitly supplies a known horizon.

Training and validation experiences need to be generated from their own partitions. Keep validation as complete policy rollouts for selection rather than evaluating training-table prediction accuracy alone. Preserve event/boundary metrics alongside resource costs so that later reward selection is distinguishable from evaluation.

No exact existing command can produce this new experience dataset; adding a separate exporter/environment interface is future implementation work. This report does not invent an unavailable training command.

**12. Replay limitations that can distort learned-controller results**

| Limitation | Consequence for preparation/training |
|---|---|
| Fixed timing calibrated from a short 2.224 s board fixture and a small number of USB runs | A controller can overfit a deterministic schedule that does not represent jitter, sustained backlog, or different hosts |
| Contention penalty carried permanently to later batches | Hardware showed some recovery; learned decisions may exploit or be penalized by a modeling simplification |
| Hard-coded 14/2 ms BiGRU allowances | Actual prefix cost grows with context; learned-controller inference cost is currently unmodeled and must eventually be charged |
| Entire WAV/features precomputed in memory | Enforce arrival visibility and PCM expiry; availability of a Python array is not permission to expose it to the controller |
| Finite recordings and special end-of-stream behavior | Do not let a policy exploit an impossible wait, known future ending, or free terminal flush; test action validity near EOF |
| Per-clip resets and 9,000-byte cap | Different from continuous audio, replenishing budgets, and repeated requests; current experience coverage supports only the declared setting |
| At most one optional action per frame in existing adaptive rules | Repeated waits/refines would change the process and need explicit future decisions, not just a learned action replacement |
| REFINE replaces one feature from a locally normalized 256 ms chunk | Older whole-clip or longer/multi-feature REFINE gains are not valid transition targets for this frozen action |
| Prefix inference and sequential reporting coupled | A refined feature affects later probabilities; one frame's action can affect later boundaries and budget |
| No packet loss or transfer-failure distribution | Runtime errors/partial responses/expiry during transfer are not fully represented by the replay's simple availability checks |
| Current CLI has no arbitrary dataset root or split-manifest argument | Synthetic episodes, held-out subsets, and current-path public evaluation need a future separate adapter; random `--limit` is not a training split |
| Summary-only output | Cannot construct counterfactual transitions or re-score arbitrary rewards from current aggregate JSONs |
| Full growing BiGRU prefix, no continuous-stream bound | Longer operational horizons may change memory and compute requirements |
| Limited golden-vector coverage | Agreement on 3,200 fixture values is strong local evidence, not an exhaustive check across audio and platforms |

Metric semantics require special care. The current [scorer](ECE-M202A-Project/receiver/score_usb_traces.py) matches onsets and offsets **separately**, by class/type and timestamp tolerance. Timely matches additionally require report time no later than annotated boundary time plus deadline. This differs from historical event F1, which requires both boundaries of an event to match. Only annotated boundaries in emitted coverage count; coverage starts at sample 4,096 and stops at the final complete five-frame block, leaving beginning/tail regions unscored. Predictions still active at EOF do not automatically create an offset transition in `EventReporter`.

A policy's nominal frame-end deadline and the scorer's annotated-boundary deadline can differ. Zero late-frame rate therefore does not guarantee high timely boundary F1. The 200 ms guard is a tested heuristic, not a hard guarantee for all offset tolerances. Do not silently replace these metrics with each other when developing a training objective. Boundary F1 is a sequence-level matching result, so independent per-frame correctness labels are not already a defined reward for it.

The request-position oracle and longer-context comparisons deliberately omit transfer delay/deadline costs in parts of their execution. Their apparent accuracy gains should not be used as measured timely-action returns. The six-position oracle is not an exhaustive optimum over all positions and future trajectories.

All these issues can be investigated on the laptop. None requires changing the frozen encoder, DSP, or Nano firmware during this preparation task.

**13. ALERT source recovery and readiness criteria**

When network access to the official repository is available, obtain a separate reference checkout outside the project:

```bash
cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec
git clone https://github.com/aurelien-renault/ALERT.git ALERT-reference
git -C ALERT-reference rev-parse HEAD
rg --files ALERT-reference -g 'README*' -g 'requirements*' \
  -g 'environment*' -g 'pyproject.toml' -g 'setup.py' -g '*LICENSE*'
```

Record the actual commit before installing anything. Review its README, license, environment definition, experience-buffer construction, terminal masks, DDQN target, and validation selection code against the paper. Use a separate environment if its benchmark dependencies conflict with this project's frozen inference stack. Exact ALERT package-install/run commands cannot be responsibly supplied until those files are accessible. Cloning the reference is optional for running the project's existing baselines, but source verification remains a preparation item before reusing its code.

Ready to start controller design discussions when:

- The new project environment imports the full frozen inference stack and passes `pip check`.
- The correct DCASE checkpoint loads with the clean pinned upstream clone; current TFLite hash and shapes match.
- The data manifest explicitly records 915 available recordings or a recovered 916, with hashes and overlap notes.
- REPORT and adaptive run on the same population; results are saved under new names and interpreted with current boundary/timing metrics.
- Data roles/source grouping are agreed before generating controller training examples; public labels remain outside tuning.
- The unresolved ALERT implementation audit is completed or clearly accepted as paper-only methodological guidance.
- The observation/experience contract is discussed; architecture and reward are still open until that separate decision.

**Audit validation performed:** inspected the current branch and dependencies; ran relevant imports in the sibling environment and the current replay `--help`; verified all 915 local validation hashes, all 2,045 synthetic WAV hashes, and synthetic archive MD5; checked the deployed TFLite hash; compared dataset identities and video-source overlaps. No full baseline, learning run, firmware build, or hardware test was performed. The only new deliverable from this task is this report.
