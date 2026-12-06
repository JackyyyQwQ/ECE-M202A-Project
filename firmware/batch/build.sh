#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
out="$root/output/batch"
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
docker run --rm -e CMAKE_BUILD_PARALLEL_LEVEL=3 -v "$root/firmware:/work:ro" -v "$out:/out" -v p13-firmware-build:/build p13-firmware sh -ec '
  west build -p auto -S cdc-acm-console -b arduino_nano_33_ble/nrf52840/sense /work/batch -d /build/p13-batch
  grep -qx "CONFIG_FLASH_LOAD_OFFSET=0x10000" /build/p13-batch/zephyr/.config
  grep -qx "CONFIG_TENSORFLOW_LITE_MICRO_CMSIS_NN_KERNELS=y" /build/p13-batch/zephyr/.config
  cp /build/p13-batch/zephyr/zephyr.bin /out/
'
