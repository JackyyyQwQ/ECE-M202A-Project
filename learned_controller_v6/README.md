# Controller V6: causal observation study

Fifteen BCE classifiers compare five input configurations with identical
128/128 ReLU hidden layers, three seeds, training labels and training protocol.
The V1 REPORT/WAIT backbone and V2/V5 complete single-refinement outcomes remain
frozen. No audio model, DSP, firmware, timing, deadline or byte cap is modified.

- V6-0: original 190 inputs.
- V6-1: add four preceding compact vectors and masks (five-frame window total).
- V6-2: add four subsequent compact vectors, only when already received, and masks.
- V6-3: prior-prefix probabilities/differences for the same frame and surrounding
  frame probabilities at the current observed prefix, with availability masks.
- V6-4: combine the two independent additions selected by mean validation AP.

Additional dimensions are standardized using available training candidates only;
missing normalized values are zero and masks remain binary. The original 190
features and scaler are unchanged. A causal input builder is shared by dataset
reconstruction and actual replay. It only reads original compact vectors and
unrefined predictions at prefixes no later than the currently received prefix.

Labels use the exact sign of the change in pooled timely F1 when a saved
REFINE-minus-never count difference is applied to the frozen **training** totals.
Both training and validation use this same reference. Delay and bytes are
evaluation quantities, not BCE weights or input features.

```bash
export MPLCONFIGDIR="$PWD/cache/matplotlib"
export OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
./.conda/bin/python -u -m learned_controller_v6.run --stage prepare
./.conda/bin/python -u -m learned_controller_v6.run --stage pilot
./.conda/bin/python -u -m learned_controller_v6.run --stage all
./.conda/bin/python scripts/evaluate_controller_v6_baselines.py
./.conda/bin/python scripts/audit_controller_v6.py
./.conda/bin/python scripts/report_controller_v6.py
```

The pre-fit protocol defines the optional three-/nine-frame extension and Stage 4
gates. They did not pass in this run; no longer-window training or subsequent
policy optimization was launched. All five primary configurations are retained.

Checkpoint selection uses validation average precision, never causal F1.
Afterward a global gate threshold is calibrated solely by PCM traffic at four
requested operating levels. Actual full replay verifies selected lookup outcomes.
Controls include frozen V2/V5 checkpoints recalibrated by traffic, unchanged fixed
baseline policies, uncertainty retrieval and five random retrieval seeds.

Outputs: `output/controller_v6`. Report: `../Controller_V6_Results.md`.
`--stage independent` trains the independent variants; `--stage evaluate` performs
their replay evaluation; `--stage finish` continues conditional combination work.
Completed stages are reused. Preserve interrupted logs in a separate directory
before restarting; archive only V6 output under a new name for fresh reproduction.

No internal-test or reserved public-evaluation recordings are loaded. Saved
outcomes, normalization, source identities, checkpoints and previous versions are
audited. No commit or push is performed.
