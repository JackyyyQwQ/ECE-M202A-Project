#!/usr/bin/env bash
# Run from normal Mac Terminal when the agent cannot access OrbStack.
# Reuses the installed course base image; never runs the course ./zephyr setup.
set -euo pipefail
integration_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$integration_root"
course_zephyr="${COURSE_ZEPHYR_DIR:?Set COURSE_ZEPHYR_DIR to the pinned course checkout zephyr directory}"
course_revision=83a3ac6ccf585b2b647d3d6c654b616de8c29cb8
[[ -f "$course_zephyr/common/arduino_bootloader_touch.c" ]] || { echo 'Pinned course common source is missing' >&2; exit 2; }
[[ "$(git -C "$course_zephyr" rev-parse HEAD)" == "$course_revision" ]] || { echo 'Course revision mismatch; do not reset an unrelated checkout' >&2; exit 2; }
[[ -z "$(git -C "$course_zephyr" status --porcelain --untracked-files=no)" ]] || { echo 'Tracked course source is modified; preserve and inspect it' >&2; exit 2; }
build_record="${P13_BUILD_RECORD:-$integration_root/output/physical_integration/terminal-build-$(date +%Y%m%d-%H%M%S)}"
mkdir "$build_record"
docker context show | tee "$build_record/context.txt"
docker images > "$build_record/images-before.txt"
docker image inspect m202a-zephyr:4.4.2 > "$build_record/base-image.json"
[[ "$(docker image inspect --format '{{.Os}}/{{.Architecture}}' m202a-zephyr:4.4.2)" == linux/arm64 ]] || { echo 'Unexpected course image platform' >&2; exit 2; }
docker run --rm m202a-zephyr:4.4.2 sh -ec 'test "$ZEPHYR_BASE" = /opt/workspace/zephyr; printf "%s\n" "$ZEPHYR_BASE"' > "$build_record/base-zephyr-path.txt"
docker run --rm m202a-zephyr:4.4.2 west --version | tee "$build_record/base-west.txt"
# Docker uses the existing base and its build cache. Only the project extension
# can need missing TFLM/CMSIS modules; never rebuild/reinstall the base here.
bash firmware/run setup 2>&1 | tee "$build_record/project-image-build.log"
docker image inspect p13-firmware > "$build_record/project-image.json"
git -C "$course_zephyr" rev-parse HEAD > "$build_record/course-commit.txt"
git -C "$course_zephyr" status --porcelain -uall > "$build_record/course-status.txt"
shasum -a 256 firmware/Dockerfile streaming_integration/build_fixture.sh \
  "$course_zephyr/common/arduino_bootloader_touch.c" > "$build_record/build-inputs.sha256"
for fixture_name in short long; do
  bash streaming_integration/build_fixture.sh "$fixture_name" 2>&1 | tee "$build_record/$fixture_name.log"
  shasum -a 256 "output/hardware_integration/build/$fixture_name/zephyr.bin" \
    "output/hardware_integration/build/$fixture_name/.config" > "$build_record/$fixture_name.sha256"
done
echo "Build logs, FLASH/RAM linker summaries and warnings: $build_record"
echo 'No device has been flashed. Verify board identity and bootloader port first.'
