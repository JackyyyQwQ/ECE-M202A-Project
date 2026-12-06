"""Read-only audit of saved sweep transitions, partitions, and selected checkpoints."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from learned_controller_v1.data import CONFIG, sha, write_json

OUT = ROOT / 'output/controller_deadline_sweep'
V1 = ROOT / 'output/controller_v1'


def read(path):
    return json.loads(path.read_text())


def main():
    parts = read(V1 / 'splits.json')['partitions']
    names = {p: [r['filename'] for r in rows] for p, rows in parts.items()}
    groups = {p: {r['source_id'] for r in rows} for p, rows in parts.items()}
    for p in groups:
        for q in groups:
            if p != q:
                assert groups[p].isdisjoint(groups[q])
    freeze = read(OUT / 'pre_test_freeze.json')
    audit = {'status': 'pass', 'source_groups_disjoint': True, 'deadlines': {}}
    for d in (1500, 2000):
        folder = OUT / str(d)
        settings = freeze['deadlines'][str(d)]
        if not settings['trained']:
            continue
        metadata = read(folder / 'experiences/metadata.json')
        assert metadata['recordings'] == parts['train']
        assert metadata['split_sha256'] == sha(V1 / 'splits.json')
        rho = read(folder / 'rho.json')['rho']
        assert metadata['rho'] == rho
        assert metadata['config'] == CONFIG
        counts = Counter()
        nrows = 0
        max_reward_error = 0.
        for filename in names['train']:
            with np.load(folder / 'experiences' / (filename + '.npz')) as z:
                n = len(z['action'])
                nrows += n
                assert z['state'].shape == (n, 61)
                assert z['next_state'].shape == (n, 61)
                assert np.isfinite(z['state']).all() and np.isfinite(z['next_state']).all()
                assert z['mask'][np.arange(n), z['action']].all()
                assert np.array_equal(z['action'], z['actual_action'])
                terminal = z['done']
                assert not z['next_mask'][terminal].any()
                assert not z['next_state'][terminal].any()
                assert z['next_mask'][~terminal, 0].all()
                assert (z['budget_before'] <= 9000).all()
                assert (z['budget_after'] >= 0).all()
                assert np.array_equal(z['budget_before'] - z['budget_after'], z['pcm_charge'])
                assert (z['pcm_charge'][z['action'] != 2] == 0).all()
                assert (z['finalization_ms'] >= z['before_ms']).all()
                delta = z['counts_after'].astype(float) - z['counts_before']
                boundary = 2 * delta[:, 0] - rho * (2 * delta[:, 0] + delta[:, 1] + delta[:, 2])
                reward = boundary - .02 * z['extra_delay_ms'] / 320 - .05 * z['pcm_charge'] / 9000
                error = float(np.max(np.abs(reward - z['reward'])))
                max_reward_error = max(max_reward_error, error)
                assert error < 1e-6
                assert np.max(np.abs(boundary - z['boundary_reward'])) < 1e-6
                counts.update({str(a): int((z['action'] == a).sum()) for a in range(3)})
        summary = read(folder / 'experiences/summary.json')
        assert nrows == summary['transitions'] and dict(counts) == summary['actions']
        assert len(list((folder / 'experiences').glob('*.npz'))) == len(names['train'])
        assert sha(folder / 'training/best.pt') == settings['checkpoint_sha256']
        config = read(folder / 'training/config.json')
        assert all(config[k] == v for k, v in CONFIG.items())
        assert config['deadline'] == d and config['rho'] == rho
        rollouts = [
            ('validation', read(folder / 'training/best_validation.json')),
            ('test', read(folder / 'test_learned.json')),
            ('test', read(folder / 'test_learned_overhead.json')),
        ]
        rollouts += [('test', v) for v in read(folder / 'test_baselines.json').values()]
        rollouts += [('validation', v) for v in read(folder / 'validation_baselines.json').values()]
        for partition, result in rollouts:
            assert [r['filename'] for r in result['clips']] == names[partition]
            for clip in result['clips']:
                assert clip['invalid_requests'] == 0
                assert 0 <= clip['pcm_bytes'] <= 9000
                times = np.asarray(clip['delays_ms']) + 64 * np.arange(len(clip['delays_ms']))
                assert (np.diff(times) >= -1e-6).all()
        audit['deadlines'][d] = {'recordings': len(names['train']), 'transitions': nrows,
            'actions': dict(counts), 'max_serialized_reward_error': max_reward_error,
            'partition_order_and_rollouts_checked': len(rollouts), 'checkpoint_matches_freeze': True}
        print(d, audit['deadlines'][d], flush=True)
    old = read(OUT / 'previous_artifacts_before.json')
    assert all(sha(ROOT.parent / p) == digest for p, digest in old.items())
    for p, digest in read(V1 / 'implementation_hashes.json').items():
        assert sha(ROOT / p) == digest
    for p, digest in read(V1 / 'provenance.json')['frozen_files'].items():
        assert sha(ROOT / p) == digest
    audit['previous_files_verified'] = len(old)
    audit['frozen_models_and_v1_source_unchanged'] = True
    write_json(OUT / 'final_artifact_audit.json', audit)
    print('Saved', OUT / 'final_artifact_audit.json')


if __name__ == '__main__':
    main()
