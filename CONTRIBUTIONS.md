# Team contributions

**P13 · Deadline-Aware Collaborative Audio Inference**

## Junchi Chen

- Trained the distilled depthwise-separable CNNs for the Nano, including the
  width-0.125 encoder used in the final system. Evaluated causal log-mel
  normalization, exported the int8 models, and integrated them into Zephyr
  with TensorFlow Lite Micro and CMSIS-NN.
- Implemented paced PCM replay, the ring buffer and the host-request path.
  Brought up USB and BLE feature streaming and raw-audio retrieval, checked
  host and board outputs against reference values, and measured compute and
  communication delays.
- Built the paired hardware replay runner and the browser demo for comparing
  REPORT and V1.3 event boundaries, decisions and timing.

## Wei Zhang

- Developed and evaluated learned controller variants, including V1 and V1.3.
  Built the causal replay and training experiments that compare REPORT, WAIT
  and REFINE under deadline and PCM-budget constraints.
- Froze policy checkpoints and evaluation settings, ran the internal evaluation
  and REFINE-on/off comparisons, and prepared the deployment and verification
  tooling and experiment provenance.

## Joint work

Both members defined the device–host interface, evaluation metrics and
research questions, reviewed the experimental results, and interpreted the
accuracy, latency and communication trade-offs.

The [architecture](docs/architecture.md) describes where each component runs.
The [references](docs/references.md) credit upstream data, models and tools.
