# Local Nano demo

Connect the Arduino Nano over USB. Use the existing project Python environment,
DCASE model assets and one-time [dual-link firmware setup](../../firmware/batch/README.md#select-usb-or-ble-for-inference).
Skip flashing if the Nano already has the dual-link batch firmware. Closing
other serial programs lets the demo use the port. For BLE, keep USB connected
while the timed feature and PCM traffic runs over BLE.

From the repository root:

```bash
.conda/bin/python scripts/project.py demo --serial-port /dev/cu.usbmodem101
```

Open [the local demo](http://127.0.0.1:8765/). Search the locally installed
public evaluation WAVs by filename or label, select one, and use the player
to listen. The board plays the first 9.584 seconds. Shorter recordings are
available for listening. The same excerpt runs twice, using REPORT and frozen
V1.3. The results list annotated events, predicted onsets and offsets, per-frame
actions, and the paired timely boundary F1 difference only when both runs pass.
Feature coverage is narrower than the input excerpt and is shown with results.

The port setting may need updating after reconnecting the Nano. The local web
server does not flash firmware. Follow the firmware guide when setting up a
new board. A cold start includes model loading and an upload to the board
before the timed run begins. Run traces are written to `output/web-demo/`.
The server listens on localhost and uses the installed public WAVs directly.
Individual hardware demos are separate from the frozen corpus-wide public
evaluation.
