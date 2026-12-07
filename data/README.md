# Download the audio datasets

Start with the [Mac setup](../README.md#1-set-up-the-mac). Run the commands
below from the repository root in the project Python environment. Audio files
and downloaded archives go under `data/raw/`, which Git ignores.

## Official DESED public evaluation recordings

Download the official [DESED public archive](https://zenodo.org/records/4560759)
for the pretrained detector comparison and the board demo.

```bash
python scripts/project.py fetch-public
```

The downloader checks the archive MD5 and extracts 692 WAV files. Look for
`data/raw/dcase2019_public_eval/wav/`, `public.tsv`, and `manifest.json`.
The TSV records event classes and onset and offset times in seconds. Use the
[detector reproduction steps](../docs/dcase2019_model_comparison.md#evidence-and-reproduction),
[run one recording on the Nano](../README.md#5-run-one-recording-from-terminal), or
[run the frozen controller replay](../README.md#run-the-frozen-controller-on-the-official-public-recordings).

For the frozen controller evaluator, also obtain the pinned official
`public.tsv`. If you already have the pinned checkout from the development
data section below, start at the `public_metadata=` line.

```bash
mkdir -p cache
git clone https://github.com/turpaultn/DCASE2019_task4.git cache/DCASE2019_task4
git -C cache/DCASE2019_task4 checkout 90d35b6191a5d8de05bca816ebc1a836e4a83a00
public_metadata=data/metadata/DCASE2019_task4/dataset/metadata/eval
mkdir -p "$public_metadata"
cp cache/DCASE2019_task4/dataset/metadata/eval/public.tsv "$public_metadata/public.tsv"
printf '%s  %s\n' \
  'da3f978674311b6a7a86224a58ebab9e45d66c1d0b32ad3bd6c126cb4af76f5d' \
  "$public_metadata/public.tsv" | shasum -a 256 -c -
```

## DESED synthetic recordings

Download the [DCASE 2019 synthetic archive](https://zenodo.org/records/2583796)
to regenerate teacher features and retrain the compact CNN.

```bash
python scripts/fetch_dcase_pilot.py --all
```

This extracts 2,045 labeled recordings under `data/raw/dcase2019/`.
The distillation code uses the waveforms and teacher features as training
targets. See the [distillation commands](../docs/distillation_refine.md#reproduce).

## Real development recordings

Install FFmpeg and use the project environment's yt-dlp. On a fresh checkout,
fetch the pinned DCASE 2019 metadata, then download the corresponding clips.

```bash
mkdir -p cache
git clone https://github.com/turpaultn/DCASE2019_task4.git cache/DCASE2019_task4
git -C cache/DCASE2019_task4 checkout 90d35b6191a5d8de05bca816ebc1a836e4a83a00
python scripts/fetch_validation.py
```

The downloader writes the WAVs to `data/raw/dcase2019_validation_youtube/wav/`
and the event labels to `data/raw/dcase2019_validation_youtube/validation.tsv`.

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
