# Overlooked-direction diagnostics

Separate batch-local target selection and single-feature blending experiments.
No controller is trained and no existing model, controller, scorer or firmware is edited.

`common.py` seals the protocol and existing 96-recording training subset.
`core.py` provides trigger-time candidate scores, ordered pending-target handling,
read-only original caches, isolated blend predictions and complete-outcome helpers.
`experiment.py` generates and analyzes training diagnostics, then selects only
predeclared promising family/configuration pairs for validation.
`tests.py` checks the causal selection and pending-request rules.
`check_reconstruction.py` reruns pilot branches with original step rewards enabled
and checks cached large-CNN vectors against fresh inference on the exact PCM crops.
`audit.py` independently reconstructs candidate scores, recounts boundary metrics,
verifies original alpha=1 outcomes, request charges and artifact preservation.
`report.py` writes tables, CSV, plots and the parent results report.

See [Controller_Overlooked_Directions.md](../../Controller_Overlooked_Directions.md)
for the complete definitions, results and reproduction commands. All generated
data lives in `output/controller_overlooked`; original V2 outcomes are reused when
the entire causal trajectory agrees exactly. Only train/validation records are
accepted by the runtime. Public and internal-test evaluation are excluded.
