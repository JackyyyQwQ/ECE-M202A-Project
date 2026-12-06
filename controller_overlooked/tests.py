"""Focused selection-order and causal-snapshot tests, without evaluation audio."""
import unittest
from types import SimpleNamespace
import numpy as np
from .core import BatchGate,candidate_scores
from .common import OUT,write_json


class FakeEnv:
    def __init__(self):
        self.frame=0;self.arrived=1;self.now=1160.;self.bytes=0;self.budget=9000
        self.reporter=SimpleNamespace(active=np.zeros(10,bool))
        self.scores=np.full((5,10),.1);self.scores[3,0]=.49
        self.clip=SimpleNamespace(pcm=np.zeros(160000),predictions={(1,-1):self.scores})
        self.legal=True
    def mask(self):return np.array([True,True,self.legal])
    def observation(self):return np.zeros(61,np.float32)
    def history_id(self):return self.frame


class Tests(unittest.TestCase):
    def test_scores_use_one_committed_threshold_state(self):
        env=FakeEnv();row=candidate_scores(env)
        self.assertEqual(max(row['candidates'],key=lambda x:x['distance'])['frame'],3)
        self.assertEqual([x['frame'] for x in row['candidates']],list(range(5)))
        self.assertTrue(all(not x['revision_available'] for x in row['candidates']))
    def test_future_unreceived_predictions_do_not_change_scores(self):
        env=FakeEnv();before=candidate_scores(env)
        env.clip.predictions[(2,-1)]=np.full((10,10),999)
        env.labels=[('Dog',0.,100.)]
        self.assertEqual(before,candidate_scores(env))
    def test_defer_keeps_reporting_order_and_rechecks_legality(self):
        env=FakeEnv();calls=[]
        def trigger(e):calls.append(e.frame);return 2
        gate=BatchGate(trigger,lambda s,m:1,'distance')
        self.assertEqual(gate(env),1);self.assertEqual(gate.plan['selected_frame'],3)
        env.frame=1;self.assertEqual(gate(env),1)
        env.frame=2;self.assertEqual(gate(env),1)
        env.frame=3;env.legal=False;self.assertEqual(gate(env),1)
        env.frame=4;env.legal=True;self.assertEqual(gate(env),1)
        self.assertEqual(calls,[0]);self.assertFalse(gate.plan['legal_at_execution'])
    def test_earliest_tie_and_unreported_candidate_bound(self):
        env=FakeEnv();env.frame=2;env.scores[:]=.1
        gate=BatchGate(lambda e:2,lambda s,m:0,'distance')
        self.assertEqual(gate(env),2);self.assertEqual(gate.plan['selected_frame'],2)
        self.assertEqual([r['frame'] for r in gate.plan['candidates']],[2,3,4])
    def test_same_frame_revision_only_from_received_prefix(self):
        env=FakeEnv();env.arrived=2;env.scores=np.full((10,10),.1)
        env.scores[3,0]=.9;env.clip.predictions[(1,-1)]=np.full((5,10),.1)
        row=candidate_scores(env)
        self.assertTrue(row['candidates'][3]['revision_available'])
        self.assertAlmostEqual(row['candidates'][3]['same_frame_revision'],.8)


if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    write_json(OUT/'unit_tests.json',{'status':'pass' if result.wasSuccessful() else 'fail','tests':result.testsRun})
    if not result.wasSuccessful():raise SystemExit(1)
