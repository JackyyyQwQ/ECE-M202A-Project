# Physical batch replay pilot

The Nano ran three development recordings under REPORT and frozen V1.3
(seed 2026) using one firmware image. Each upload contained 9.584 s of audio.
Each successful session produced 140 frames. The 2 s reporting deadline and
original USB reference checks were retained. Two recordings were the sources
of earlier fixtures. The third was the first filename in the frozen validation
split and was added after a reference check failed.

| Accepted recordings pooled | Matched | False | Missed | Timely boundary F1 |
| --- | ---: | ---: | ---: | ---: |
| REPORT | 4 | 18 | 8 | 23.53% |
| V1.3 | 4 | 15 | 8 | 25.81% |

Each policy completed 280 frames on these two recordings with zero deadline
misses. V1.3 reduced false boundaries by three. The four matched boundaries had
the same mean absolute error (54.5 ms). V1.3 retrieved PCM once on the accepted
pairs, using 8,555 protocol bytes. This comparison includes both WAIT and REFINE.

Both policies failed the existing ±1 int8 check on the longer excerpt from
Y-8ju6V8B5Oc. In the diagnostic V1.3 run, seven of 17,920 feature values differed
by two units. Both sessions were excluded from pooled scoring. The root cause
remains open. Two accepted recordings are insufficient to establish a general
accuracy gain. [All six runs](../../results/physical/batch_replay_pilot.json) ·
[Run instructions](../../firmware/batch/README.md)
