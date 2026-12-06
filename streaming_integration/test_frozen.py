"""Frozen-controller integration checks; synthetic states/packets, no corpus IO."""
import copy
import io
import socket
import tempfile
import threading
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from . import ROOT
from .engine import Engine
from .policies import FrozenNetwork, verify_artifact
from . import tests as fixtures
from .tests import FakeModels
from .transport import SerialTransport, VirtualClock
from learned_controller_v1.core import Environment
from learned_controller_v1.train import Policy as OriginalPolicy
from learned_controller_v1_3.common import Policy as RolloutPolicy


class FrozenIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def case(self, *args, **kwargs):
        return fixtures.IntegrationTests().setup_case(*args, **kwargs)

    def test_all_seeds_scores_actions_determinism_and_original_parity(self):
        rng=np.random.default_rng(901)
        for name,seed in [('V1-2000',2026)]+[('V1.3',s) for s in (2026,2027,2028)]:
            policy=FrozenNetwork(name,seed)
            original=OriginalPolicy(policy.model);rollout=RolloutPolicy(policy.model)
            self.assertEqual(sum(p.numel() for p in policy.model.parameters()),24835)
            for _ in range(25):
                x=rng.normal(size=61).astype(np.float32)
                for mask in (np.array([1,0,0],bool),np.array([1,1,0],bool),np.array([1,0,1],bool),np.ones(3,bool)):
                    a=policy.select(x,mask);q=policy.last_scores.copy()
                    self.assertEqual(a,original(x,mask))
                    env=SimpleNamespace(observation=lambda:x,mask=lambda:mask.copy())
                    self.assertEqual(a,rollout(env))
                    self.assertEqual(a,policy.select(x,mask))
                    np.testing.assert_array_equal(q,policy.last_scores)
                    with torch.inference_mode():expected=policy.model(torch.from_numpy(x)).numpy()
                    np.testing.assert_array_equal(q,expected)

    def test_frozen_hash_rejects_changed_checkpoint(self):
        p=FrozenNetwork('V1.3').spec['checkpoint']
        with tempfile.TemporaryDirectory() as folder:
            altered=Path(folder)/'changed.pt';altered.write_bytes((ROOT/p).read_bytes()+b'changed')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):verify_artifact(p,altered)

    def test_argmax_tie_order_without_touching_saved_weights(self):
        policy=FrozenNetwork('V1.3')
        policy.model=torch.nn.Linear(61,3)
        with torch.no_grad():policy.model.weight.zero_();policy.model.bias.zero_()
        x=np.zeros(61,np.float32)
        self.assertEqual(policy.select(x,np.ones(3,bool)),0)
        self.assertEqual(policy.select(x,np.array([0,1,1],bool)),1)

    def test_exact_61_vector_and_equivalent_resource_mask(self):
        e,t=self.case(batches=4)
        t.clock.advance(1466);e.drain();e._decision_now=1500.
        e.scores=np.arange(100,dtype=np.float32).reshape(10,10)/100
        e.reporter.active=np.array([1,0]*5,bool)
        for i in (0,2,4,5,9):
            e.frame=i
            x=e.observation();p=e.scores[i];active=e.reporter.active
            first=4096+i*1024-2048;elapsed=1500-e.latest['ready_ms']
            life=(first+32000-e.latest['captured'])/16-elapsed-100
            available=first>=e.latest['captured']+int(np.ceil((elapsed+100)*16))-32000 and first+4096<=e.latest['captured']
            end=(4096+(i+1)*1024)/16
            expected=np.concatenate([p,active,p-np.where(active,.3,.5),
                p-e.scores[i-1] if i else np.zeros(10),
                e.scores[i+1]-p if i<9 else np.zeros(10),
                [(1500-end)/1000,(end+2000-1500)/1000,(1786-1500)/1000,
                 .105421,(i%5)/4,(10-i)/5,1.,life/1000,available,i>0,i<9]]).astype(np.float32)
            np.testing.assert_array_equal(x,expected)
            np.testing.assert_array_equal(e.mask(),Environment.mask(e))
            # Actual Environment methods, with exactly matching causal resources.
            equivalent=object.__new__(Environment)
            equivalent.__dict__.update(frame=i,total=20,arrived=2,bytes=0,budget=9000,
                now=1500.,deadline=2000,timing=e.timing,eof=False,scores=e.scores,reporter=e.reporter)
            equivalent.interval=lambda:e.interval()
            equivalent.arrival=lambda batch:e.arrival(batch)
            np.testing.assert_array_equal(equivalent.observation(),x)
            np.testing.assert_array_equal(equivalent.mask(),e.mask())
        e.eof=True;self.assertEqual(e.observation()[52],0);self.assertFalse(e.mask()[1])
        e.bytes=8536;e.attempted=True;self.assertFalse(e.mask()[2])
        self.assertAlmostEqual(e.observation()[56],464/9000,places=7)

    def test_no_ground_truth_or_transport_future_inputs(self):
        e,t=self.case('V1.3');t.clock.advance(1146);e.drain();e._decision_now=e.now
        before=e.observation().copy();a=e.policy.select(before,e.mask())
        self.assertFalse(hasattr(e,'labels'));self.assertFalse(hasattr(e.clip,'pcm'))
        self.assertFalse(hasattr(e,'total'))
        for packet in t.events:
            if packet['kind']=='feature':packet['payload']=bytes([119])*640
        t.pcm[:]=12345
        np.testing.assert_array_equal(before,e.observation())
        self.assertEqual(a,e.policy.select(e.observation(),e.mask()))

    def test_refine_off_masks_original_and_v13_all_seeds(self):
        for name,seed in [('V1-2000',2026)]+[('V1.3',s) for s in (2026,2027,2028)]:
            e,t=self.case()
            e=Engine(t,FakeModels(),e.config,name,seed,allow_refine=False)
            r=e.run();self.assertEqual(r['pcm_wire_bytes'],0)
            self.assertTrue(all(not d['mask'][2] and not d['execution_mask'][2] for d in r['decisions']))
            self.assertTrue(all(d['controller_scores'] is not None for d in r['decisions']))

    def test_exposed_comparators_execute(self):
        for name in ('Guarded-no-PCM','Uncertainty-REFINE'):
            e,_=self.case(name);r=e.run();self.assertEqual(r['status'],'pass')
            if name=='Guarded-no-PCM':self.assertEqual(r['pcm_wire_bytes'],0)

    def test_refine_legality_rechecked_after_controller_time(self):
        def hook(e,x,m,a):
            if e.frame==0:
                self.assertEqual(a,2);e.clock.advance(2400)
        e,_=self.case('forced-REFINE',hook=hook);r=e.run()
        d=r['decisions'][0]
        self.assertEqual(d['selected_action'],2);self.assertEqual(d['action'],0)
        self.assertIn('safety_fallback',d);self.assertFalse(d['execution_mask'][2])

    def test_arrival_during_pcm_and_immutable_reports(self):
        saved=[]
        def hook(e,x,m,a):
            if e.frame==4:saved.append(copy.deepcopy((e.frames,e.events)))
        e,t=self.case('forced-REFINE',force_frame=4,hook=hook)
        # Different successive prefixes change probabilities, including old frames.
        def probabilities(batches,refined,replacement):
            p=np.full((len(batches)*5,10),.1,np.float32)
            p[:,0]=.9 if len(batches)==1 else .1
            return p
        e.models.probabilities=probabilities
        send=t.send_read
        def interleave(*args):
            charge=send(*args)
            next(p for p in t.events if p['kind']=='feature')['received_ms']=t.clock.now()+20
            t.events.sort(key=lambda p:p['received_ms']);return charge
        t.send_read=interleave;r=e.run()
        self.assertEqual(r['frames'][4]['received_batches'],2)
        self.assertEqual(r['frames'][:4],saved[0][0]);self.assertEqual(r['events'][:len(saved[0][1])],saved[0][1])
        self.assertEqual([x['frame'] for x in r['frames']],list(range(20)))

    def test_incomplete_success_aborts_and_preserves_charge(self):
        e,t=self.case('forced-REFINE');send=t.send_read
        def incomplete(*args):
            charge=send(*args)
            t.events=[p for p in t.events if not(p['kind']=='pcm_data' and p['offset']==3840)]
            return charge
        t.send_read=incomplete
        with self.assertRaisesRegex(ValueError,'Incomplete successful'):e.run()
        r=e.trace();self.assertEqual(r['status'],'failed');self.assertGreater(r['pcm_wire_bytes'],8000)
        self.assertEqual(e.models.replacements,0);self.assertTrue(e.attempted)
        self.assertEqual(r['decisions'][0]['action'],2)

    def test_failed_partial_read_command_is_counted(self):
        t=object.__new__(SerialTransport);t.reader=SimpleNamespace(fd=123)
        t.counters=Counter();t.clock=VirtualClock();t.wire_log=io.StringIO();t.lock=threading.Lock()
        with patch('streaming_integration.transport.os.write',side_effect=[7,OSError('unplugged')]):
            with self.assertRaisesRegex(OSError,'unplugged'):t.send_read(1,2048,4096)
        self.assertEqual(t.counters['tx_pcm_bytes'],7)
        self.assertIn('partial_read_command',t.wire_log.getvalue())
        e,p=self.case('forced-REFINE')
        def failed_send(*args):p.counters['tx_pcm_bytes']+=7;raise OSError('unplugged')
        p.send_read=failed_send
        with self.assertRaises(OSError):e.run()
        self.assertEqual(e.trace()['pcm_wire_bytes'],7);self.assertTrue(e.attempted)

    def test_truncated_serial_pcm_counts_actual_received_bytes(self):
        from pcm_usb_probe import UsbReader
        left,right=socket.socketpair()
        try:
            packet=b'PCM DATA 1 0 256\n'+bytes(17)
            right.sendall(packet);right.shutdown(socket.SHUT_WR)
            t=SerialTransport(UsbReader(left.fileno()),timeout=.2)
            t.thread.join(1)
            self.assertTrue(hasattr(t,'error'))
            self.assertEqual(t.wire_counts()['rx_bytes'],len(packet))
            self.assertEqual(t.wire_counts()['pcm_incomplete_bytes'],len(packet))
            t.close()
        finally:left.close();right.close()

    def test_clean_shutdown_joins_idle_reader_before_next_session(self):
        from pcm_usb_probe import UsbReader
        left,right=socket.socketpair()
        try:
            t=SerialTransport(UsbReader(left.fileno()),timeout=10)
            t.close()
            self.assertFalse(t.thread.is_alive())
            self.assertFalse(hasattr(t,'error'))
            self.assertEqual(t.wire_counts()['rx_bytes'],0)
        finally:left.close();right.close()

    def test_missing_eof_and_failed_end_fail_visibly(self):
        e,t=self.case();t.events=[p for p in t.events if p['kind']!='end']
        with self.assertRaises(TimeoutError):e.run()
        self.assertEqual(e.status,'failed')
        e,t=self.case();t.events[-1]['status']='FAIL'
        with self.assertRaisesRegex(ValueError,'reported failure'):e.run()

    def test_one_attempt_after_partial_failed_retrieval(self):
        e,t=self.case('forced-REFINE');send=t.send_read
        def fail_after_chunk(*args):
            charge=send(*args)
            t.events=[p for p in t.events if p['kind']!='pcm_data' or p['offset']==0]
            p=next(p for p in t.events if p['kind']=='pcm_end');p['status']='OVERWRITTEN'
            p['wire_bytes']=len(f'PCM END {p["request_id"]} OVERWRITTEN\n')
            return charge
        t.send_read=fail_after_chunk;r=e.run()
        self.assertEqual(len(r['refinements']),1);self.assertEqual(e.models.replacements,0)
        self.assertGreater(r['pcm_wire_bytes'],512);self.assertLess(r['pcm_wire_bytes'],9000)
        self.assertTrue(all(not d['mask'][2] for d in r['decisions'][1:]))


if __name__=='__main__':unittest.main()
