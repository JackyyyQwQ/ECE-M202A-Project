"""Inference-only bindings to the original, sealed controller artifacts.

This module never reads recordings, labels, rollout targets or training buffers.
The original freeze is an input; integration changes have a separate manifest.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import ROOT
from learned_controller_v1.train import load_policy, masked_argmax

FREEZE_SHA256 = '739b53376cbeea9b911a223608511e4f36eb6aa4c6737c28784feec4c602a2a6'
POLICIES = ['REPORT', 'Fixed-WAIT', 'Guarded-no-PCM', 'Uncertainty-REFINE',
            'V1-2000', 'V1.3', 'V6-3', 'forced-REFINE']


def frozen_manifest():
    path = ROOT.parent / 'FINAL_DESIGN_FREEZE.json'
    if hashlib.sha256(path.read_bytes()).hexdigest() != FREEZE_SHA256:
        raise ValueError('Original design freeze identity mismatch')
    if path.with_suffix('.sha256').read_text().split()[0] != FREEZE_SHA256:
        raise ValueError('Original design freeze sidecar mismatch')
    return json.loads(path.read_text())


def verify_artifact(relative, path=None):
    manifest = frozen_manifest()
    entry = next(a for a in manifest['artifacts'] if a['path'] == relative)
    path = Path(path) if path is not None else ROOT / relative
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
        raise ValueError(f'Frozen artifact hash mismatch: {relative}')
    return entry['sha256']


class FrozenNetwork:
    """One CPU float32 network, original masked argmax and REPORT-first ties."""
    def __init__(self, name, seed=2026):
        if seed not in (2026, 2027, 2028):
            raise ValueError('Unknown frozen seed')
        if name == 'V1.3':
            path = f'output/controller_v1_3/round1/full/{seed}/best_constrained.pt'
        elif name == 'V1-2000':
            path = 'output/controller_deadline_sweep/2000/training/best.pt'
        else:
            raise ValueError(name)
        digest = verify_artifact(path)
        original, saved = load_policy(ROOT / path)
        if name == 'V1.3' and (saved['seed'] != seed or saved['epoch'] != 1 or
                              saved['config']['network'] != [61, 128, 128, 3]):
            raise ValueError('Unexpected V1.3 checkpoint metadata')
        self.model = original.model.requires_grad_(False).eval()
        self.spec = {'id': name, 'checkpoint': path, 'checkpoint_sha256': digest,
                     'epoch': saved['epoch'], 'seed': seed if name == 'V1.3' else 2026,
                     'original_freeze_sha256': FREEZE_SHA256,
                     'selection': 'frozen masked argmax; tie order REPORT, WAIT, REFINE'}
        self.last_scores = None

    @torch.inference_mode()
    def select(self, observation, mask):
        if observation.shape != (61,) or observation.dtype != np.float32:
            raise ValueError('Expected exact float32 61D observation')
        if mask.shape != (3,) or not mask.any() or not np.isfinite(observation).all():
            raise ValueError('Invalid observation or action mask')
        q = self.model(torch.from_numpy(observation))
        if not torch.isfinite(q).all():
            raise FloatingPointError('Nonfinite controller scores')
        self.last_scores = q.numpy().copy()
        return int(masked_argmax(q, torch.from_numpy(mask)))

    def __call__(self, env):
        return self.select(env.observation(), env.mask())
