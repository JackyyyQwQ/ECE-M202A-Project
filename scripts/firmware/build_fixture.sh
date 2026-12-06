#!/usr/bin/env bash
# Build unchanged firmware against an isolated generated PCM fixture. No flashing.
set -euo pipefail
integration_root="$(cd "$(dirname "$0")/.." && pwd)"
fixture_name="${1:-short}"
case "$fixture_name" in short|long|adaptive) ;; *) echo 'Usage: bash streaming_integration/build_fixture.sh short|long|adaptive' >&2; exit 2 ;; esac
fixture_dir="$integration_root/output/hardware_integration/fixtures/$fixture_name"
course_common="${COURSE_ZEPHYR_DIR:?Set COURSE_ZEPHYR_DIR to the course zephyr directory}/common"
build_export="$integration_root/output/hardware_integration/build/$fixture_name"
firmware_image="${P13_FIRMWARE_IMAGE:-p13-firmware}"
[[ -f "$course_common/arduino_bootloader_touch.c" ]] || { echo 'Course common source missing' >&2; exit 2; }
[[ -f "$fixture_dir/pcm_fixture.h" ]] || { echo 'Generate the fixture first' >&2; exit 2; }
[[ ! -e "$build_export/zephyr.bin" ]] || { echo 'Build artifact already exists; preserve it before rebuilding' >&2; exit 2; }
image_id=$(docker image inspect --format '{{.Id}}' "$firmware_image")
mkdir -p "$build_export"
docker run --rm --pull=never -e CMAKE_BUILD_PARALLEL_LEVEL=2 \
  -v "$integration_root/firmware:/work:ro" -v "$course_common:/course:ro" \
  -v "$fixture_dir:/fixtures:ro" -v "$build_export:/export" \
  -v "$integration_root/streaming_integration:/integration:ro" \
  -v p13-controller-integration-build:/build "$image_id" sh -ec '
  west build -p always -S cdc-acm-console -b arduino_nano_33_ble/nrf52840/sense /work/tflm_probe -d /build/controller-fixture -- \
    -DP13_MODEL=ds_w0125_window2_block5 -DP13_BLOCK_FRAMES=5 -DP13_ARENA_KB=80 \
    -DCONFIG_REBOOT=y -DP13_COURSE_COMMON=/course -DP13_PCM_FIXTURE_DIR=/fixtures \
    -DP13_PACED_REPLAY=ON -DP13_PCM_USB=ON -DP13_PCM_STREAM=ON \
    -DCONFIG_TENSORFLOW_LITE_MICRO_CMSIS_NN_KERNELS=y
  grep -qx "CONFIG_FLASH_LOAD_OFFSET=0x10000" /build/controller-fixture/zephyr/.config
  grep -qx "CONFIG_TENSORFLOW_LITE_MICRO_CMSIS_NN_KERNELS=y" /build/controller-fixture/zephyr/.config
  cp /build/controller-fixture/zephyr/zephyr.bin /build/controller-fixture/zephyr/.config /export/
  # Preserve build provenance for the physical handoff; no firmware flags change.
  cp /build/controller-fixture/zephyr/zephyr.elf /build/controller-fixture/zephyr/zephyr.map /export/
  cp /build/controller-fixture/CMakeCache.txt /export/
  cp /build/controller-fixture/zephyr/zephyr.dts /export/
  sh /integration/export_provenance.sh /export /export
  '
(cd "$build_export" && shasum -a 256 -c SHA256SUMS)
echo "Built $build_export/zephyr.bin; no device flashed"
echo 'Optional West-manifest failures are recorded in PROVENANCE_STATUS.txt; mandatory checks remain enforced.'
