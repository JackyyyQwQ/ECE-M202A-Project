# Data and provenance

Raw recordings are not committed. The final source-group split is retained verbatim
under `configs/frozen/controller_v1/splits.json`: 639 training, 137 validation and
138 internal-test recordings. The original available real development collection
contained 915 recordings; one public-source overlap was excluded before splitting.
Do not replace missing files or regenerate the split to fit available audio.

The frozen replay expects `data/raw/dcase2019_validation_youtube/wav/` and its exact
`validation.tsv`. This directory is linked into the ignored compatibility runtime,
so waveforms are never copied by the packaging launcher. Setup/receiver smoke tests
need only the separate development fixture headers, not a dataset.

The public controller evaluation is incomplete. `scripts/project.py fetch-public`
invokes the unchanged official downloader only on explicit execution. Its archive
and extracted recordings remain in ignored `data/raw/dcase2019_public_eval/`.
See [evaluation setup](../README.md#7-reproduce-the-reported-results) and the preserved final evaluation plan for integrity and
source-overlap requirements. Previous exposure of pretrained audio models and prior
internal evaluations prevents claims of globally unseen project data.
