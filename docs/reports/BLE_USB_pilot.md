# BLE and USB board pilot

December 6, 2026. The same dual-link firmware ran on an Arduino Nano 33 BLE
Sense paired with a Mac. Each of two labeled development recordings was
replayed under immediate REPORT and frozen V1.3 (seed 2026) over both links.
Each timed replay used the same 9.584 s PCM excerpt and produced 140 frames
in 28 batches. USB supplied power, fixture setup and session reset. In BLE
sessions all timed feature packets, PCM requests and replies used Nordic UART
Service. The first recording ran BLE before USB, and the second ran USB before
BLE. Each configuration was measured once per recording.

## Physical results

| Link | Policy | Frames | Missed deadlines | Mean report delay | Timely boundary F1 |
|---|---|---:|---:|---:|---:|
| USB | REPORT | 280 | 0 | 717 ms | 23.53% |
| USB | V1.3 | 280 | 0 | 809 ms | 25.81% |
| BLE | REPORT | 280 | 0 | 749 ms | 23.53% |
| BLE | V1.3 | 280 | 0 | 852 ms | 25.81% |

All eight sessions passed the reference feature check with zero int8 error and
zero dropped batches. On one recording, V1.3 chose REFINE at frame 72 on both
links. Each request returned 4,096 correct PCM samples and used 8,555 application
bytes. BLE took **736.6 ms** round trip versus **86.1 ms** over USB, about **8.6×**
as long. These measurements exclude host refinement compute and BLE radio
overhead. On the other recording, V1.3 did not request PCM on either link.

On each link V1.3 had four timely matches and 15 false boundaries, versus
four matches and 18 false boundaries for REPORT. The **2.28-point F1 difference**
compares policies on these two clips. The matched counts across links do not
establish equivalent accuracy on other recordings. The RTT measurement comes
from one retrieval per link on this Mac and Nano. The frozen V1.3 still uses its
original timing configuration, so the pilot evaluates that exact policy on BLE.

[Per-run results and firmware SHA-256](../../results/physical/ble_usb_pilot.json) ·
[Build and run instructions](../../firmware/batch/README.md#select-usb-or-ble-for-inference)
