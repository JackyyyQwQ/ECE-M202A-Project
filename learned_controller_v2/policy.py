import numpy as np
import torch
from torch import nn
from learned_controller_v1.train import load_policy, masked_argmax
from .config import CHECKPOINT


class Backbone:
    def __init__(self):
        original, self.saved = load_policy(CHECKPOINT)
        self.model = original.model.requires_grad_(False)

    @torch.inference_mode()
    def __call__(self, state, mask):
        legal = mask.copy()
        legal[2] = False
        q = self.model(torch.from_numpy(state))
        assert torch.isfinite(q).all()
        return int(masked_argmax(q, torch.from_numpy(legal)))


def network(kind):
    return nn.Sequential(nn.Linear(61, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                         nn.Linear(128, 1 if kind == 'A' else 2))


@torch.inference_mode()
def predictions(model, states, kind):
    y = model(torch.from_numpy(np.asarray(states, dtype=np.float32))).numpy()
    assert np.isfinite(y).all()
    return y, y[:, 0] if kind == 'A' else y[:, 0] - y[:, 1]


class Gate:
    def __init__(self, backbone, model=None, kind='A', threshold=None):
        self.backbone, self.model, self.kind, self.threshold = backbone, model, kind, threshold
        if model is not None:
            self.model.eval()

    def select_refine(self, state, mask):
        if not mask[2] or self.threshold is None:
            return False
        _, benefit = predictions(self.model, state[None], self.kind)
        return bool(benefit[0] > self.threshold)

    def __call__(self, state, mask):
        return 2 if self.select_refine(state, mask) else self.backbone(state, mask)


class UncertaintyGate:
    def __init__(self, backbone):
        self.backbone = backbone

    def __call__(self, state, mask):
        if mask[2] and np.abs(state[20:30]).min() < .15:
            return 2
        return self.backbone(state, mask)


def load_gate(folder, backbone):
    saved = torch.load(folder / 'best.pt', map_location='cpu', weights_only=False)
    model = network(saved['kind'])
    model.load_state_dict(saved['model'])
    return Gate(backbone, model, saved['kind'], saved['threshold']), saved
