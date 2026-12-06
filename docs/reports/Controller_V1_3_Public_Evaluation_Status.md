# Frozen V1.3 public evaluation — prepared, download blocked

December 5, 2026. **No public-controller accuracy result is claimed.** The separate V1.3 protocol is implemented and sealed, development-only checks passed, and the internal evaluation completed. The official public data fetch was attempted with the existing downloader, but this execution environment could not resolve `zenodo.org`.

Exact failure:

```text
urllib.error.URLError: <urlopen error [Errno 8] nodename nor servname provided, or not known>
```

The archive, extracted manifest and annotation file remain absent. The subsequent `--stage verify-public` check stopped before decoding any public audio or running a public controller. The download and verification errors are retained in `ECE-M202A-Project/output/final_frozen_v13_evaluation/{public_download.log,public_verify.log,public/download_status.json,public/resource_status.json}`. No internal score is substituted for a public result.

## Frozen implementation and readiness

The new package is [frozen_v13_evaluation](ECE-M202A-Project/frozen_v13_evaluation/README.md), separate from every previous experiment and evaluation. Protocol SHA-256:

`fafec6d28e11f042554955423df78c255188206686346bae99fdd3677952a227`

It was sealed at **2026-12-05T22:15:24.363616+00:00** after development checks. It fixes primary V1.3 Round-1 seed 2026, epoch 1; retains seeds 2027/2028; and includes immediate REPORT, Fixed-WAIT, guarded no-PCM, uncertainty REFINE, original V1, three V5 accuracy-only seeds and three V6-3 seeds with their original validation-selected thresholds. There are fourteen enabled configurations, eleven applicable REFINE-disabled comparisons and fourteen fixed-overhead sensitivities: **39 configurations per recording**.

All 411 previously saved seed-specific validation recordings were exactly reproduced before protected evaluation access. The preflight checked 58,740 original/streaming equivalent-state controller decisions and scores, including 19,804 post-refinement states; fifteen deterministic repeats; fifteen complete disabled comparisons; fifteen supplementary event-matching checks against sed_eval; twenty-two historical baseline/gate dispatch comparisons; and six public-adapter checks on development audio. Six small adapter/annotation tests also passed. There was no checkpoint, architecture, reward or threshold selection.

The public stage reuses the existing official archive/audio/annotation/source verifier and frozen calibrated simulator, with output paths redirected into the new evaluation directory. It does not use the historical eleven-policy public runner as a substitute for V1.3. It enforces the same sealed weights, normalization, 2,000 ms deadline, 9,000-byte PCM cap, scoring, causal reporting, thresholds and predeclared overhead charges.

## Exact Mac Terminal continuation

Run the following in normal Mac Terminal with network access. It reuses the existing `.conda` environment and downloader; no environment reinstallation, retraining or controller changes are required. The function stops on a failed download or integrity check and retains logs in a new directory.

```bash
cd /Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project

p13_complete_public_evaluation() (
  set -eu
  export OMP_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  export PYTHONDONTWRITEBYTECODE=1
  export MPLCONFIGDIR="$PWD/output/final_frozen_v13_evaluation/matplotlib"
  p13_public_log=$(mktemp -d "$PWD/output/final_frozen_v13_evaluation/public-terminal.XXXXXX")
  printf 'Logs: %s\n' "$p13_public_log"
  .conda/bin/python -u -m frozen_v13_evaluation.run --stage seal \
    > "$p13_public_log/seal-check.log" 2>&1
  .conda/bin/python -u scripts/fetch_public_eval.py \
    > "$p13_public_log/download.log" 2>&1
  .conda/bin/python -u -m frozen_v13_evaluation.run --stage verify-public \
    > "$p13_public_log/dataset-verification.log" 2>&1
  .conda/bin/python -u -m frozen_v13_evaluation.run --stage all-public \
    > "$p13_public_log/evaluation.log" 2>&1
)
p13_complete_public_evaluation
```

`--stage seal` verifies the existing sealed protocol; it does not repeat selection or change its contents. The downloader reuses any existing valid chunks/archive. `verify-public` checks integrity before inference. `all-public` runs the frozen policies, creates both population analyses, audits the results, writes `Controller_V1_3_Public_Evaluation.md`, and checks preservation. It resumes completed recording files in the new output root; no prior experiment results are overwritten. Do not edit the sealed implementation or manifest to bypass a mismatch. If another network or dataset inconsistency arises, retain the error for diagnosis.

For progress inspection from another Terminal, use the actual directory printed above, for example `tail -f <printed-directory>/evaluation.log`. The evaluation does 26,988 complete recording-policy runs if no results are yet present; allow it to finish. This status report and earlier download failure remain historical evidence even after a later successful completion.

## Required populations and validation

The primary population remains **all 692 official DESED public recordings**, with **677 source-video groups** in the pinned metadata. The sensitivity population is **688 recordings**, excluding only:

```text
AaeemnJDijQ_250_260.wav
W7GdMZgJy64_480_490.wav
WP8aI1IXNCQ_0_5.wav
aBA1eEsIktM_19_29.wav
```

The archive identity fixed by `scripts/fetch_public_eval.py` is `DESED_public_eval.tar.gz`, **889,698,336 bytes**, MD5 **`c1bf328257523f7e93244f3c1b160eb4`**, from `https://zenodo.org/records/4560759/files/DESED_public_eval.tar.gz`. These are pinned expected values, not claims that an archive was obtained here.

Before public inference, the verifier requires exact archive size/checksum; manifest/source identity; exactly 692 unique audio/annotation filenames; every extracted WAV's size/SHA-256 and complete finite decoding; sample rates/channels/durations; valid annotations equal to the pinned official metadata; and source disjointness from all controller partitions. The expected metadata identity is commit `90d35b6191a5d8de05bca816ebc1a836e4a83a00`, SHA-256 `da3f978674311b6a7a86224a58ebab9e45d66c1d0b32ad3bd6c126cb4af76f5d`. Short clips retain their actual feature coverage; no silent exclusion is permitted.

The 688 view is computed by filtering the same completed 692-population traces. It does not change model decisions or calibrate traffic/F1 thresholds. Public coverage/annotation checks remain unexecuted against actual audio until download succeeds; the development adapter tests cannot establish public data integrity.

## Reporting and limitations retained

The executable analysis reports timely and ordinary boundary F1; supplementary event micro/macro F1; mean/p95/maximum delay; deadline misses and deadline-lost boundary matches; compact/PCM/total modeled communication; requests and action frequencies; useful-request precision; all seeds and equal-weight family means/SD; complete REFINE-on/off effects; and controller overhead sensitivity.

Paired 95% intervals use 2,000 source-video-group bootstrap draws with seed 2026, pooled counts and weighted latency quantiles. The predeclared primary contrasts remain seed-2026 V1.3 versus original V1 with REFINE disabled, and seed-2026 V1.3 enabled versus disabled. No public result may select a seed, checkpoint, threshold or new controller. Secondary comparisons remain descriptive and unadjusted for multiplicity.

Known provenance limitations remain: published 2019 weak/unlabeled lists identify four overlaps, but cannot establish all pretrained-2023 or synthetic-source exposures. The reference audio models were previously evaluated on this corpus. It is reserved for frozen controller comparisons, not globally untouched project data. The sensitivity exclusions do not prove complete absence of training exposure. Actual physical packet jitter/failures and indefinite-operation costs remain outside the fixed replay model.

The completed physical system remains prerecorded Nano–Mac replay; its successful autonomous REFINE demonstration is documented in [PHYSICAL_TEST_RESULTS_FINAL.md](PHYSICAL_TEST_RESULTS_FINAL.md). It is separate from public accuracy evaluation. Physical implementation is closed; microphone acquisition and indefinite operation remain future work. No commit or push was performed.
