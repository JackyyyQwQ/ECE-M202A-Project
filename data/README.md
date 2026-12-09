# Data and artifact access

Start with the [Mac setup](../README.md#1-set-up-the-mac). Run the commands
below from the repository root in the project Python environment. Audio files
and downloaded archives go under `data/raw/`, which Git ignores.

The [results index](../results/README.md) links the committed tables, figures,
hardware audits and demo. The [model inventory](../models/README.md) lists
the team's compact encoders and controller checkpoints included in Git.
For a small example without third-party audio, the
[desktop smoke test](../README.md#3-run-a-desktop-smoke-test) generates three seconds of silence.

The event annotations use ten domestic sound classes. Each labeled row gives
a WAV filename, onset and offset in seconds from the start of that clip, and
an event label. In the deployed path the host converts input WAVs to 16 kHz
mono PCM for playback. The Nano computes 128 log-mel bands, applies rolling
two-second normalization and sends five 128-value INT8 feature vectors per
batch. Feature caches and replay traces are generated from these inputs.
The [architecture](../docs/architecture.md) and [results map](../results/README.md)
identify the processing steps and saved outputs.

## Official DESED public evaluation recordings

Download the official [DESED public archive](https://zenodo.org/records/4560759)
for the pretrained detector comparison and the board demo.

```bash
python scripts/project.py fetch-public
```

The downloader checks the archive MD5 and extracts 692 WAV files from 677
source videos. The public annotations contain 2,765 labeled events. Look for
`data/raw/dcase2019_public_eval/wav/`, `public.tsv`, and `manifest.json`.
The TSV records event classes and onset and offset times in seconds. Use the
[detector reproduction steps](../docs/dcase2019_model_comparison.md#evidence-and-reproduction),
[run one recording on the Nano](../README.md#5-run-one-recording-from-terminal), or
[run the frozen controller replay](../README.md#run-the-frozen-controller-on-the-official-public-recordings).

The frozen controller scores against the public labels. Its verifier checks
the pinned public TSV, and its runtime also hashes the development TSV when
identifying the model and cache configuration. Install both small metadata
files from the same checkout. Public replay does not require development WAVs.
If you already have this checkout at the revision below, skip the clone.

```bash
mkdir -p cache
git clone https://github.com/turpaultn/DCASE2019_task4.git cache/DCASE2019_task4
git -C cache/DCASE2019_task4 checkout 90d35b6191a5d8de05bca816ebc1a836e4a83a00
metadata_dir=cache/DCASE2019_task4/dataset/metadata
public_metadata=data/metadata/DCASE2019_task4/dataset/metadata/eval
dev_metadata=data/raw/dcase2019_validation_youtube
mkdir -p "$public_metadata" "$dev_metadata"
test -f "$public_metadata/public.tsv" || cp "$metadata_dir/eval/public.tsv" "$public_metadata/public.tsv"
test -f "$dev_metadata/validation.tsv" || cp "$metadata_dir/validation/validation.tsv" "$dev_metadata/validation.tsv"
printf '%s  %s\n' \
  'da3f978674311b6a7a86224a58ebab9e45d66c1d0b32ad3bd6c126cb4af76f5d' "$public_metadata/public.tsv" \
  '88f492cb543356e4ff11e5b0575a5edc78a66d885e80bc30ba3f2ec58ca5074c' "$dev_metadata/validation.tsv" | shasum -a 256 -c -
```

## DESED synthetic recordings

Download the [DCASE 2019 synthetic archive](https://zenodo.org/records/2583796)
to regenerate teacher features and retrain the compact CNN.

```bash
python scripts/fetch_dcase_pilot.py --all
```

This extracts 2,045 mono 44.1 kHz PCM16 mixtures under `data/raw/dcase2019/`.
The event table `synthetic_dataset.csv` is tab-separated despite its extension.
For the deployed encoder the team used 1,943 clips to fit the student to the
teacher's features and held out 102. These counts belong to encoder distillation.
See the [training record](../models/distill/ds_w0125_window2/train.json) and
[distillation commands](../docs/distillation_refine.md#reproduce).

## Real development recordings

This downloader also needs FFmpeg (`brew install ffmpeg` on a Mac with
Homebrew). The project environment supplies yt-dlp. On a fresh checkout,
fetch the pinned DCASE 2019 metadata, then download the corresponding clips.
If you already completed the public metadata step, start at the Python command.

```bash
mkdir -p cache
git clone https://github.com/turpaultn/DCASE2019_task4.git cache/DCASE2019_task4
git -C cache/DCASE2019_task4 checkout 90d35b6191a5d8de05bca816ebc1a836e4a83a00
python scripts/fetch_validation.py
```

The downloader writes the WAVs to `data/raw/dcase2019_validation_youtube/wav/`
and the event labels to `data/raw/dcase2019_validation_youtube/validation.tsv`.
The official TSV names 1,168 clips. The team recovered 915 as 44.1 kHz PCM16
WAVs with the available source channels. Deleted or private videos can leave
gaps. The downloader records failures in `missing.tsv`.

### Controller data split

We started with 915 development recordings recovered from YouTube. We excluded
one clip whose source also appears in the official public evaluation set and
grouped the remaining clips by original YouTube video ID. We sorted the source
IDs, shuffled them with NumPy's `default_rng(2026)`, and took the first 70% of
groups for training, the next 15% for validation and the rest for internal
testing. The training and validation group counts were rounded down.

| Partition | Recordings |
| --- | ---: |
| Training | 639 |
| Validation | 137 |
| Internal test | 138 |

After downloading the development recordings, run from the repository root:

```bash
python scripts/verify_controller_split.py
```

This rebuilds the assignments from the recovered inventory in the checked-in
[split manifest](../configs/frozen/controller_v1/splits.json), checks the public
source exclusion, and verifies the SHA-256 of the 138 test WAVs and their labels.
On success it prints the three partition counts and `PASS`. If it reports a
missing file or a hash mismatch, get the original WAV or annotation file before
running the historical evaluation. A newly downloaded clip can have the same
filename and different audio bytes.

[Reproduce the internal test table](../results/README.md#reproduce-the-internal-test-table).

## Which original files does a grader need?

| Goal | Files and access |
|---|---|
| Inspect the main results, run the desktop example or reproduce the four-policy public evaluation | No team file transfer is required. Use the committed results and weights, the [official model setup](../README.md#2-install-the-frozen-model-and-fixture-assets) and, for evaluation, the public audio and labels above. The historical 2019 detector comparison also uses the [author-provided checkpoint](../docs/dcase2019_model_comparison.md#model-and-input). |
| Regenerate the historical 138-recording internal table | Obtain the 30 original comparator JSON files under `output/final_evaluation/test/` in the team's evidence archive. Supply the 138 WAVs listed under `partitions.test` in the split manifest. Team WAVs are needed only for files that cannot be recovered with matching hashes. The labels are public. Follow the [selective restore and replay instructions](../results/README.md#reproduce-the-internal-test-table). |
| Independently recheck the original adaptive USB packets | Obtain both adaptive `wire.jsonl` files from the evidence archive and the matching adaptive `pcm_fixture.h` from the deployment archive. These are the inputs to the [wire check](../docs/REPRODUCE.md#inspect-original-usb-captures-without-a-nano). The [saved audit](../results/physical/adaptive_artifact_verification.json) is in Git. |
| Repeat a historical board pilot with the same input | Use the development WAVs named in the [USB batch pilot](../results/physical/batch_replay_pilot.json) or the [USB/BLE pilot](../docs/REPRODUCE.md#repeat-the-paired-physical-transport-pilot). Only unmatched pilot WAVs need separate access. A new board demonstration can use public audio. |

The team holds the archives indexed in the [SHA-256 manifests](../configs/artifacts/).
There is currently no confirmed grader-access link for the archives or the
historical WAVs. Fixture headers and fixture-specific binaries contain audio
samples, and USB payloads can contain reconstructible PCM. Permission to
redistribute these materials or recovered development clips is unconfirmed.
The evaluation-support archive supplies 1,242 saved decision traces and two
annotation files for inspecting an earlier run. A fresh internal replay
regenerates those traces. Training buffers and inference caches need no transfer
for the final comparisons. The [historical encoder study](../results/README.md#development-experiments)
identifies the additional WAV missing from the recovered 915.

## Source credits

- **DESED public audio and annotations.** Nicolas Turpault, Romain Serizel, Ankit Shah and Justin Salamon published the public release under CC BY 4.0 and identify its source material as Creative Commons YouTube clips. The recorded hardware demo shows excerpts from `YMZ1Y6r_9Jc_205_215.wav`, `-dJ-9S6PdYM_498_508.wav` and `JT34KB_DYk8_86_96.wav`. Each filename identifies the source video and start/end seconds. Individual uploader credits and any clip-specific notices for the demo remain unverified. [Public archive and license](https://zenodo.org/records/4560759) · [Official clip annotations](https://github.com/turpaultn/DCASE2019_task4/blob/90d35b6191a5d8de05bca816ebc1a836e4a83a00/dataset/metadata/eval/public.tsv)
- **DCASE 2019 training and development audio.** The organizers used Scaper to mix Freesound foreground events with SINS backgrounds. The synthetic release is cataloged as CC BY-NC 4.0. The organizers’ 2019 notice describes competition-only use pending a full list of component licenses. We have not verified a later per-clip permission list. The real development clips come from AudioSet/YouTube. Use the official sources for the recordings and attribution. [Synthetic release record](https://datasetcatalog.nlm.nih.gov/dataset?q=0002034759) · [DCASE dataset and source notes](https://github.com/turpaultn/DCASE2019_task4/blob/90d35b6191a5d8de05bca816ebc1a836e4a83a00/README.md)
- **Pretrained detector and software.** The project reuses the DCASE 2023 CNN and BiGRU. David Perera and coauthors published the weights under CC BY 4.0. The pinned DESED code carries Romain Serizel's MIT notice. P13 trained the compact CNN and controllers and integrated the course Zephyr environment, TensorFlow Lite Micro and Arm CMSIS libraries. [Official weights](https://zenodo.org/records/7759146) · [Upstream code license](https://github.com/DCASE-REPO/DESED_task/blob/c6bcb45b8b986ccde5c56bb86eefaf9d19b2320c/LICENSE) · [Firmware dependencies](../firmware/Dockerfile) · [Team contributions](../CONTRIBUTIONS.md)
