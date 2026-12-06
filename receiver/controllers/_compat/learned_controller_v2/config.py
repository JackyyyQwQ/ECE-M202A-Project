import json
import time
from . import ROOT
from learned_controller_v1.data import sha, write_json

OUT = ROOT / 'output/controller_v2'
V1 = ROOT / 'output/controller_v1'
SWEEP = ROOT / 'output/controller_deadline_sweep'
CHECKPOINT = SWEEP / '2000/training/best.pt'
DEADLINE = 2000
RHO = json.loads((SWEEP / '2000/rho.json').read_text())['rho']
CONFIG = {
    'version': 'v2.0', 'deadline_ms': DEADLINE, 'budget': 9000, 'rho': RHO,
    'inputs': 61, 'hidden': [128, 128], 'outputs': {'A': 1, 'B': 2},
    'loss': 'MSE, equal weight per legal candidate and per output; no resampling',
    'optimizer': 'Adam', 'lr': 1e-4, 'batch_size': 256, 'max_epochs': 30, 'patience': 5,
    'thresholds': [0., .02, .05, .10, .20, .40, None],
    'selection': 'validation pooled timely F1, lower mean frame delay, fewer bytes, higher threshold; never is most conservative',
    'primary_seed': 2026, 'repeat_seeds': [2027, 2028],
    'promising_repeat_rule': 'primary-seed validation timely F1 exceeds backbone by >=0.001 and selects at least one request',
    'B_continuation': 'selected A seed 2026, frozen for all B seeds; strictly later causal decisions',
    'final_seed_policy': 'seed 2026 primary; repeated seeds measure dispersion, not replacement selection',
    'early_stopping': 'five epochs without improvement in primary validation timely F1',
    'smoke': {'train': 12, 'validation': 4, 'epochs': 2},
    'matched_heuristic': 'REFINE if legal and min(abs(signed hysteresis margin)) <0.15; otherwise backbone',
    'generation': 'all eligible frames of no-refine backbone; complete unchanged V1 reward-enabled rollouts',
    'bootstrap': {'samples': 2000, 'seed': 2026, 'unit': 'source group'},
    'test_policy': 'no internal-test audio, branch generation, rollout or metric access',
    'overhead': 'measure observation + action selection; replay fixed validation p95 per frame separately',
}


def read(path):
    return json.loads(path.read_text())


def log(message):
    print(time.strftime('%H:%M:%S'), message, flush=True)


def partitions():
    saved = read(V1 / 'splits.json')['partitions']
    return {k: saved[k] for k in ('train', 'validation')}


def setup():
    OUT.mkdir(parents=True, exist_ok=True)
    expected = read(SWEEP / 'pre_test_freeze.json')['deadlines']['2000']['checkpoint_sha256']
    assert sha(CHECKPOINT) == expected
    for name, digest in read(V1 / 'implementation_hashes.json').items():
        assert sha(ROOT / name) == digest
    for name, digest in read(V1 / 'provenance.json')['frozen_files'].items():
        assert sha(ROOT / name) == digest
    protocol = {**CONFIG, 'backbone_sha256': expected, 'split_sha256': sha(V1 / 'splits.json'),
                'audio_provenance_sha256': sha(V1 / 'provenance.json'),
                'design_sha256': sha(ROOT.parent / 'Controller_V2_Design.md')}
    path = OUT / 'protocol.json'
    if path.exists():
        assert read(path) == protocol
    else:
        write_json(path, protocol)
    manifest = OUT / 'previous_artifacts_before.json'
    if not manifest.exists():
        files = [p for folder in (V1, SWEEP) for p in folder.rglob('*') if p.is_file()]
        files += [ROOT.parent / 'Controller_V1_Results.md', ROOT.parent / 'Controller_Deadline_Sweep.md']
        files += [p for p in (ROOT / 'learned_controller_v1').glob('*.py')]
        write_json(manifest, {str(p.relative_to(ROOT.parent)): sha(p) for p in files})
    return protocol


def preservation_audit():
    old = read(OUT / 'previous_artifacts_before.json')
    for path, digest in old.items():
        assert sha(ROOT.parent / path) == digest, path
    setup()
    write_json(OUT / 'preservation_audit.json', {'status': 'pass', 'previous_files_verified': len(old)})
