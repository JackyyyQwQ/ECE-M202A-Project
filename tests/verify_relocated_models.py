"""Pure loading/inference parity; no recording or evaluation population is opened."""
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import numpy as np
import torch
from streaming_integration.policies import FrozenNetwork
from frozen_v13_evaluation.protocol import frozen
from final_evaluation.core import make_policy
from learned_controller_v1.train import masked_argmax


def main():
    torch.set_num_threads(1)
    protocol = frozen()  # Original byte-identical seal and all 90 input identities.
    rng = np.random.default_rng(2026); count = 0
    for name in ('V1-2000', 'V1.3'):
        for seed in ((2026,) if name == 'V1-2000' else (2026, 2027, 2028)):
            policy = FrozenNetwork(name, seed)
            for _ in range(10):
                x = rng.normal(size=61).astype(np.float32)
                for value in range(1, 8):
                    mask = np.array([bool(value & (1 << j)) for j in range(3)])
                    action = policy.select(x, mask); scores = policy.last_scores.copy()
                    assert policy.select(x, mask) == action
                    np.testing.assert_array_equal(scores, policy.last_scores)
                    with torch.inference_mode():
                        q = policy.model(torch.from_numpy(x))
                    assert action == int(masked_argmax(q, torch.from_numpy(mask)))
                    count += 1
            print('Frozen identity and deterministic inference:', name, seed, policy.spec['checkpoint_sha256'])
    for spec in protocol['policies']:
        if spec['kind'] != 'v13': make_policy(spec)
    from usb_detect import MODEL, CHECKPOINT, load_detector
    import tensorflow as tf
    interpreter = tf.lite.Interpreter(model_path=str(MODEL), experimental_preserve_all_tensors=True)
    interpreter.allocate_tensors()
    model, _, _ = load_detector(root / 'cache/DESED_task', CHECKPOINT)
    model.requires_grad_(False)
    print(f'PASS: original sealed inputs; all comparator loaders; compact TFLite, large CNN/BiGRU; {count} action/score checks')


if __name__ == '__main__': main()
