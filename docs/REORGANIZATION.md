> Historical packaging record for the December 5 frozen snapshot. The current submission layout and restored checkpoint materials are indexed in the [project README](../README.md).

# Final repository organization and review

This is a normal cleanup on local `main`, based on `4db796562bd3a4f59182f4863d3eacd2ddeefd6d`.
The earlier handoff commit is present in cached `origin/main`; no history is reset
or rewritten. A fresh fetch failed DNS, so newer teammate changes remain unverified.
No cleanup commit or push has been executed.

## Published layout

The published tree contains **222 files**, down from 463 in the previous handoff (241 fewer, about 52%). Only the original nine top-level directories are retained:

```text
configs/
  artifacts/                 separate bundle inventories
  environment/               tested platform provenance
  frozen/                    exact protocols, splits and training configuration
  timing/                    original hardware calibration
  layout.json                historical → canonical runtime mapping
  relocation.json            retained hashes and archived-path inventory
data/                        data helpers and provenance instructions
docs/
  proposal.md
  REPRODUCE.md
  REORGANIZATION.md
  reports/                   essential original reports, unchanged
firmware/                    final Zephyr/DSP/TFLM/USB/PCM source
models/
  distill/ds_w0125_window2/   final compact encoder
  controllers/v1_2000/
  controllers/v1_3/           seeds 2026, 2027 and 2028
  controllers/comparators/   frozen V5/V6/scaler dependencies
receiver/
  controllers/v1/
  controllers/v1_3/
  controllers/_compat/       required immutable shared dependencies only
  streaming/                 actual-arrival Mac receiver
results/
  internal/                  final comparisons, confidence intervals and plots
  physical/                  final audit, earlier audit and figures
  verification/              cleanup verification evidence
scripts/
  project.py                 supported launcher
  setup_assets.py            verified external bundle installer
  deployment/
  evaluation/
  firmware/
  training/
tests/
  streaming/
  test_layout.py
  verify_relocated_models.py
README.md
requirements.txt
environment.yml
.gitignore
```

External assets, raw wire logs, fixture PCM, builds, generated runtime files and
optional full recording evidence are ignored **within** these directories. No
root-level `output/`, `cache/`, `checkpoints/`, `handoff/`, controller-version or
integration-stage package is published or required at the top level.

## Analysis performed before relocation

The dependency analysis examined Python imports (including relative imports and
module aliases), `__file__`-derived roots, firmware/script paths, original checkpoint
references, the receiver's unconditional comparator loading, parent-level design
manifests and all 90 final evaluation seal inputs. Its complete record is saved
locally under `HANDOFF_PREPARATION/reorganization/dependency_analysis.json`.
`configs/relocation.json` records the exact retained paths and reasons in the new tree.

A direct rename would break `learned_controller_v1`/`streaming_integration` imports,
root-relative model paths, frozen hash lookups, and the existing build scripts.
Editing those frozen modules would invalidate the original source seal. The new
launcher instead assembles a verified compatibility layout inside ignored
`results/runtime/frozen/ECE-M202A-Project/`. The published source files stay in the
nine directories above; original module names exist only in this disposable runtime.
No symlinks or imports are required outside the repository's top level. The three
required parent manifests are placed inside `results/runtime/frozen/`.

This is an explicit **path-compatibility exception**, not a new controller or new
research freeze. The original manifest and protocol JSON bytes are unchanged. The
new mapping is separate and transparent. Canonical code/model/config inputs are
copied into the runtime so legacy output commands cannot overwrite their published
originals. Large datasets are linked rather than copied. Optional raw evidence and
old build exports are linked; new builds use fresh runtime directories and omit old
exports. Do not directly execute the relocated legacy modules; use `scripts/project.py`.

## Retained dependencies and scope

- Original V1: observation/environment, masking, DDQN network/targets, experience
  generation, training, inference and scoring; the original 2,000 ms runner/config.
- Final V1.3: complete-rollout generation, conservative fine-tuning, inference and
  exact three selected epoch-1 checkpoints. Its sealed source also describes the
  historical bounded second round; retaining it does not reopen that experiment.
- Frozen compact CNN/TFLite/configuration, large-CNN/BiGRU loader, final Nano firmware,
  transport, actual-arrival scheduling and immutable event reporting.
- Shared final evaluation/scoring, original rule-based policies, V5 and V6-3 comparator
  weights/scalers and required V2–V6 utility modules. Some otherwise-unused V2/V5/V6
  source files remain solely because their byte identities are part of the immutable
  final seal. V3/V4 common utilities remain transitively imported. Stripping these
  definitions or resealing to hide them would change the promised frozen dependency
  identity; they are isolated under `_compat`, not presented as active experiments.
- Twelve essential reports/seal files, the original proposal, final quantitative
  and physical summaries, failed-run evidence in the optional archive and five plots.

Intermediate V1.1/V1.2 experiments, overlooked-direction and verification studies,
redundant reports/configs, historical model exports, superseded web content and
unnecessary generated research outputs are archived locally. No model, algorithm,
reward, threshold, partition, scoring definition or experimental result was changed.

## Preservation

Before relocation, all 463 files of the previous committed tree were verified
against `main-4db7965-before-cleanup.tar.gz`, and a complete Git bundle was verified.
The entire earlier handoff working tree, including its ignored resources, was then
moved intact to this local archive:

```text
/Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/HANDOFF_PREPARATION/reorganization/archive/worktree-before-cleanup/
```

The original research checkout remains at:

```text
/Users/weizz/UCLA/2026_Fall/M202/Project/Teamwork_Dec/ECE-M202A-Project/
```

It remains on `feasibility-checkpoint`, with its original untracked source and
ignored training artifacts. Raw datasets and large buffers were not recopied.
The three previously prepared external bundles are reused unchanged from
`HANDOFF_PREPARATION/artifacts/`; no large new dependency bundle was created.
All earlier published history remains available through the original commits.
A normal cleanup reduces the current tree, not the existing Git object history.
The superseded root `index.html` is also archived; if GitHub Pages is configured to
serve that file from main/root, its entrypoint would need a separate publishing
decision after this cleanup. No hosted Pages setting was inspected or changed.

## Verification and one test-only adaptation

195 of the 196 retained prior files are byte-identical. The only changed retained
file is the provenance **test fixture**: it now asks Git for the real checkout root
instead of treating the generated runtime directory as an installed Git checkout.
Original and updated hashes are both recorded in the relocation manifest. The
production provenance exporter and every sealed source file remain unchanged.

The initial packaging check exposed a repeated-launch symlink-validation issue;
the new packaging helper was corrected without changing frozen code. Failed
packaging logs are retained locally in the reorganization archive area.

Verification passed:

- All 90 original sealed input identities and original protocol checksum.
- Original V1 and all three V1.3 checkpoints; 280 deterministic masked score/action checks.
- All frozen comparator loaders, compact TFLite and official large CNN/BiGRU loading.
- 39 receiver/provenance/final-adapter tests, 14 existing project tests and five new
  packaging safety tests: **58 Python tests**, plus the strict native C PCM ring test.
- **32** real-model development-fixture cases with simulated packet delivery,
  **1,000** exact controller score/action parity states and **zero INT8 error**.
- Existing training function imports only; no training orchestrator executed.
- All 1,455 external bundle member paths have explicit, unique canonical destinations.

See `results/verification/summary.json` and its logs. No physical Nano, firmware
build, internal-test waveform or reserved public waveform was used for cleanup.
No quantitative results were recomputed. The public controller evaluation remains
incomplete. Existing experimental caveats and confidence intervals are preserved.

## Remaining distribution requirements

Use the separate deployment bundle for the exact DCASE weight/upstream source and
PCM-bearing fixtures/binaries. Their redistribution rights are not inferred from
the source-code MIT license; these are controlled team transfers, not public Git
assets. Full internal/public reproduction needs exact original waveform data and
optional annotation/evidence bundles. Legacy full-workspace preservation checks
expect the complete original archive and are intentionally not exposed by the launcher.

The GitHub fetch must succeed and any new remote changes must be reviewed before
committing/pushing this cleanup. A normal push is required; no force push or history
rewrite is authorized. The final staged inventory and file counts are recorded in
`results/verification/repository_inventory.json` after staging review.
