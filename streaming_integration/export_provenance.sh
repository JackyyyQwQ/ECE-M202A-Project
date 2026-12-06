#!/bin/sh
# Container-side metadata export only: never builds or modifies firmware.
# A fresh metadata destination is required; retain failed/partial exports.
set -euC
artifact_dir="${1:?compiled artifact directory}"
provenance_dir="${2:?fresh provenance destination}"
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
workspace=$(CDPATH= cd -- "$ZEPHYR_BASE/.." && pwd)
# Mandatory validation and checksums run BEFORE optional metadata. None of these
# failures are suppressed by the manifest fallback.
for artifact in zephyr.bin zephyr.elf zephyr.map zephyr.dts .config CMakeCache.txt; do
  test -s "$artifact_dir/$artifact"
done
grep -qx 'CONFIG_FLASH_LOAD_OFFSET=0x10000' "$artifact_dir/.config"
grep -qx 'CONFIG_TENSORFLOW_LITE_MICRO_CMSIS_NN_KERNELS=y' "$artifact_dir/.config"
grep -qx 'P13_MODEL:STRING=ds_w0125_window2_block5' "$artifact_dir/CMakeCache.txt"
cd "$artifact_dir"
sha256sum zephyr.bin zephyr.elf .config > "$provenance_dir/SHA256SUMS"
sha256sum -c "$provenance_dir/SHA256SUMS"
python3 "$script_dir/dependency_provenance.py" check-required --workspace "$workspace" \
  --config "$artifact_dir/.config" --output "$provenance_dir/required-modules.json"
compiler=$(sed -n 's/^CMAKE_C_COMPILER:[^=]*=//p' "$artifact_dir/CMakeCache.txt")
test -x "$compiler"
if ! "$compiler" --version > "$provenance_dir/compiler-version.txt" 2> "$provenance_dir/compiler-version.stderr.txt"; then
  printf '%s\n' 'Compiler version export failed; compiled artifacts preserved.' > "$provenance_dir/compiler-version-limitation.txt"
fi
if ! cat "$ZEPHYR_BASE/VERSION" > "$provenance_dir/zephyr-version.txt"; then
  printf '%s\n' 'Zephyr VERSION export failed.' > "$provenance_dir/zephyr-version-limitation.txt"
fi
# Selectively cloned workspaces may fail even with --active-only. The exporter
# inventories installed Git checkouts and lists absent projects without {sha}.
if ! python3 "$script_dir/dependency_provenance.py" export --workspace "$workspace" \
  --output "$provenance_dir" > "$provenance_dir/export.log" 2> "$provenance_dir/export.stderr.txt"; then
  printf '%s\n' 'PARTIAL: optional provenance exporter failed; see export.stderr.txt. Binary/configuration and required-module checks passed. No complete manifest is claimed.' > "$provenance_dir/OPTIONAL_EXPORT_FAILURE.txt"
  cat "$provenance_dir/OPTIONAL_EXPORT_FAILURE.txt" >&2
fi
cat "$provenance_dir/export.log"
printf '%s\n' "Mandatory build checks passed. Provenance and any limitations: $provenance_dir"
