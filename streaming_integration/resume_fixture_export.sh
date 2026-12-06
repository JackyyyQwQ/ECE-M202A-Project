#!/usr/bin/env bash
# Recover metadata after compilation succeeded. No rebuild, setup or flashing.
set -euo pipefail
integration_root="$(cd "$(dirname "$0")/.." && pwd)"
fixture_name="${1:-short}"
case "$fixture_name" in short|long|adaptive) ;; *) echo 'Usage: bash streaming_integration/resume_fixture_export.sh short|long|adaptive' >&2; exit 2 ;; esac
build_export="$integration_root/output/hardware_integration/build/$fixture_name"
for artifact in zephyr.bin zephyr.elf zephyr.map zephyr.dts .config CMakeCache.txt; do
  [[ -s "$build_export/$artifact" ]] || { echo "Missing compiled artifact: $artifact" >&2; exit 2; }
done
grep -qx 'CONFIG_FLASH_LOAD_OFFSET=0x10000' "$build_export/.config"
grep -qx 'CONFIG_TENSORFLOW_LITE_MICRO_CMSIS_NN_KERNELS=y' "$build_export/.config"
grep -qx 'P13_MODEL:STRING=ds_w0125_window2_block5' "$build_export/CMakeCache.txt"
firmware_image="${P13_FIRMWARE_IMAGE:-p13-firmware}"
image_id=$(docker image inspect --format '{{.Id}}' "$firmware_image")
provenance_dir=$(mktemp -d "$build_export/provenance-resume.XXXXXX")
docker image inspect "$image_id" > "$provenance_dir/project-image.json"
shasum -a 256 "$integration_root/streaming_integration/export_provenance.sh" \
  "$integration_root/streaming_integration/dependency_provenance.py" \
  "$integration_root/streaming_integration/resume_fixture_export.sh" > "$provenance_dir/export-scripts.sha256"
# Read-only exported artifacts, no shared build volume: a later build cannot
# accidentally supply a different fixture's binary/cache to this recovery.
docker run --rm --pull=never -v "$build_export:/artifacts:ro" \
  -v "$provenance_dir:/export" \
  -v "$integration_root/streaming_integration:/integration:ro" \
  "$image_id" sh /integration/export_provenance.sh /artifacts /export
(cd "$build_export" && shasum -a 256 -c "$provenance_dir/SHA256SUMS")
if [[ -e "$build_export/SHA256SUMS" ]]; then
  cmp "$build_export/SHA256SUMS" "$provenance_dir/SHA256SUMS"
else
  (set -C; cat "$provenance_dir/SHA256SUMS" > "$build_export/SHA256SUMS")
fi
echo "Export checked: $provenance_dir (see PROVENANCE_STATUS.txt or OPTIONAL_EXPORT_FAILURE.txt for limitations)"
echo 'Existing firmware and earlier exports preserved; no compilation or flashing performed.'
