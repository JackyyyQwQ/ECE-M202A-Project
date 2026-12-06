"""Check the portable deployment closure, historical seals and optional model loads.

No recording, annotation, ground-truth or training experience is loaded. This does
not claim that all artifacts in the much larger historical research archive exist.
"""
import argparse
import json
from pathlib import Path
import sys

from restore import ROOT, HERE, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', action='store_true')
    args = parser.parse_args()
    checked = 0
    for name, entry in json.loads((HERE / 'reports_manifest.json').read_text()).items():
        assert sha(HERE / 'reports' / name) == entry['sha256'], name
        assert sha(ROOT.parent / name) == entry['sha256'], 'Run python handoff/restore.py'
        checked += 2
    for rel, entry in json.loads((HERE / 'deployment_manifest.json').read_text())['files'].items():
        assert sha(ROOT / rel) == entry['sha256'], rel
        checked += 1
    for rel in ('output/final_evaluation/protocol.json', 'output/final_frozen_v13_evaluation/protocol.json'):
        path = ROOT / rel
        assert sha(path) == path.with_suffix('.sha256').read_text().strip(), rel
        for filename, digest in json.loads(path.read_text())['frozen_inputs'].items():
            assert sha(ROOT / filename) == digest, filename
            checked += 1
    print(f'PASS: {checked} file/seal checks; original manifests unchanged')
    if args.models:
        sys.path.insert(0, str(ROOT))
        import numpy as np
        import torch
        from streaming_integration.policies import FrozenNetwork
        from frozen_v13_evaluation.protocol import frozen
        from final_evaluation.core import make_policy
        torch.set_num_threads(1)
        for name in ('V1-2000', 'V1.3'):
            for seed in ((2026,) if name == 'V1-2000' else (2026, 2027, 2028)):
                policy = FrozenNetwork(name, seed)
                x = np.zeros(61, np.float32); mask = np.ones(3, bool)
                action = policy.select(x, mask); scores = policy.last_scores.copy()
                assert policy.select(x, mask) == action
                np.testing.assert_array_equal(scores, policy.last_scores)
                print('Loaded deterministically:', name, seed, policy.spec['checkpoint_sha256'])
        for spec in frozen()['policies']:
            if spec['kind'] != 'v13':
                make_policy(spec)
        print('PASS: all frozen comparator controllers loaded; no evaluation audio accessed')


if __name__ == '__main__':
    main()
