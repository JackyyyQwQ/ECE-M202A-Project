"""Small adapter checks without evaluation-population access."""
import unittest
import numpy as np
import torch

from .core import V13Policy, SEEDS
from .protocol import specs_and_plan
from learned_controller_v1.train import masked_argmax
from streaming_integration.policies import FrozenNetwork


class AdapterTests(unittest.TestCase):
    def test_unchanged_tie_order_all_masks(self):
        masks=torch.tensor([[bool(i & (1<<j)) for j in range(3)] for i in range(1,8)])
        actual=masked_argmax(torch.zeros(7,3),masks).numpy()
        np.testing.assert_array_equal(actual,masks.numpy().argmax(1))

    def test_all_frozen_seeds_and_refine_mask(self):
        specs,_,_=specs_and_plan()
        rng=np.random.default_rng(2026)
        for spec in [x for x in specs if x['kind']=='v13']:
            expected=FrozenNetwork('V1.3',spec['seed'])
            for allow in [True,False]:
                policy=V13Policy(spec,allow)
                for _ in range(10):
                    x=rng.normal(size=61).astype(np.float32)
                    mask=np.array([True,True,True]);effective=mask.copy();effective[2]=allow
                    class View:
                        def observation(self):return x.copy()
                        def mask(self):return mask.copy()
                        def __getattr__(self,name):raise AssertionError('Forbidden input '+name)
                    a=policy(View())
                    self.assertEqual(a,expected.select(x,effective))
                    if not allow:self.assertNotEqual(a,2)


if __name__=='__main__':unittest.main(verbosity=2)
