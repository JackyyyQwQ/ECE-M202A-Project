#!/usr/bin/env bash
set -eu
if [[ "${1:-}" == --help ]]; then
  echo "Usage: bash firmware/batch/build.sh /path/to/pcm_fixture.h [usb|ble]"
  exit 0
fi
if [[ $# -lt 1 || $# -gt 2 || ! -r "$1" ]]; then
  echo "Provide a readable fixture header and optional usb or ble link mode. See --help." >&2
  exit 2
fi
root=$(cd "$(dirname "$0")/../.." && pwd)
out="$root/output/batch"
mode=${2:-usb}
case "$mode" in
  usb) ble=OFF ;;
  ble) ble=ON; out="$root/output/batch-ble" ;;
  *) echo 'Expected usb or ble' >&2; exit 2 ;;
esac
mkdir -p "$out"
# Only static analysis-window and mel filter constants are reused from the short fixture.
python3 - "$1" "$out/mel_tables.h" <<'PY'
from pathlib import Path
import re,sys
source=Path(sys.argv[1]).read_text()
arrays=[]
for name in ("hamming","mel_first","mel_offset","mel_weights"):
    arrays.append(re.search(r"static const \w+ "+name+r"\[\] = \{[^}]+\};",source).group())
Path(sys.argv[2]).write_text("#pragma once\n"+"\n".join(arrays))
PY
docker run --rm -e P13_BUILD_BLE="$ble" -e CMAKE_BUILD_PARALLEL_LEVEL=3 -v "$root/firmware:/work:ro" -v "$out:/out" -v p13-firmware-build:/build p13-firmware sh -ec '
  build=/build/p13-batch
  if [ "$P13_BUILD_BLE" = ON ]; then build=/build/p13-batch-ble; fi
  west build -p auto -S cdc-acm-console -b arduino_nano_33_ble/nrf52840/sense /work/batch -d "$build" -- -DP13_BLE="$P13_BUILD_BLE"
  grep -qx "CONFIG_FLASH_LOAD_OFFSET=0x10000" "$build"/zephyr/.config
  grep -qx "CONFIG_TENSORFLOW_LITE_MICRO_CMSIS_NN_KERNELS=y" "$build"/zephyr/.config
  cp "$build"/zephyr/zephyr.bin /out/
'
