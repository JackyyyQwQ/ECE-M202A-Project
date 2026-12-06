"""Transport/scheduler fault tests without a Nano or public evaluation data."""
import io
import json
import unittest
import socket
import threading

import numpy as np
import torch

from . import ROOT,OUT
from .engine import Engine
from .transport import PacketParser,PrerecordedTransport,VirtualClock,SerialTransport
from final_evaluation.core import read,write
from learned_controller_v6.features import RichFeatures


class FakeModels:
    def __init__(self):self.replacements=0
    def probabilities(self,batches,refined,replacement):
        n=len(batches)*5
        values=np.full((n,10),.1,np.float32);values[:,0]=.4+len(batches)*.01
        if refined>=0:values[refined,0]=.9
        return values
    def replacement(self,payload,frame,first):
        assert len(payload)==8192;self.replacements+=1
        return torch.zeros(128)


class MemoryReader:
    def __init__(self,data):self.data=bytearray(data)
    def take(self,n,deadline):
        if len(self.data)<n:raise EOFError('Truncated binary payload')
        v=bytes(self.data[:n]);del self.data[:n];return v
    def line(self,deadline):
        if b'\n' not in self.data:raise EOFError('Truncated header')
        return self.take(self.data.index(b'\n')+1,deadline)


class IntegrationTests(unittest.TestCase):
    def setup_case(self,policy='REPORT',batches=4,force_frame=0,hook=None):
        config=read(ROOT/'models/distill/ds_w0125_window2/student_int8_block5.json')
        timing=read(ROOT/'output/final_evaluation/protocol.json')['timing']
        features=[torch.zeros(5,128) for _ in range(batches)]
        pcm=np.arange(max(160000,batches*5120+20000),dtype=np.int16)
        transport=PrerecordedTransport(pcm,features,config,timing)
        engine=Engine(transport,FakeModels(),config,policy,force_frame=force_frame,decision_hook=hook)
        return engine,transport

    def test_binary_payload_and_pcm_interleaving(self):
        payload=(b'\nFEAT PCM END\xff'*50)[:640].ljust(640,b'\n')
        wire=b'FEAT 4096 18176 1140 640\n'+payload+b'PCM DATA 1 0 2\n'+b'\n\xff\x00\x03'+b'PCM END 1 OK\n'
        parser=PacketParser(MemoryReader(wire),VirtualClock())
        self.assertEqual(parser.read()['payload'],payload)
        self.assertEqual(parser.read()['payload'],b'\n\xff\x00\x03')
        self.assertEqual(parser.read()['status'],'OK')

    def test_malformed_feature_rejected(self):
        parser=PacketParser(MemoryReader(b'FEAT 4096 18176 1140 639\n'),VirtualClock())
        with self.assertRaises(ValueError):parser.read()

    def test_report_and_fixed_wait(self):
        a,_=self.setup_case();b,_=self.setup_case('Fixed-WAIT')
        ra,rb=a.run(),b.run()
        self.assertEqual(len(ra['frames']),20);self.assertEqual(len(rb['frames']),20)
        self.assertGreater(rb['summary']['mean_frame_delay_ms'],ra['summary']['mean_frame_delay_ms']+100)
        self.assertEqual(rb['frames'][-1]['received_batches'],4)

    def test_actual_arrival_latency(self):
        a,ta=self.setup_case();b,tb=self.setup_case()
        for p in tb.events:
            if p['kind']=='feature':p['received_ms']+=80
            if p['kind']=='end':p['received_ms']+=80
        ra,rb=a.run(),b.run()
        self.assertGreater(rb['summary']['mean_frame_delay_ms']-ra['summary']['mean_frame_delay_ms'],70)

    def test_wait_satisfied_by_arrival_during_decision(self):
        def hook(e,s,m,a):
            if e.frame==0:e.clock.advance(1466.)
        e,_=self.setup_case('Fixed-WAIT',batches=3,hook=hook)
        result=e.run()
        self.assertEqual(result['frames'][0]['received_batches'],2)

    def test_transport_failure_is_not_hidden_by_queued_eof(self):
        import queue
        t=object.__new__(SerialTransport);t.queue=queue.Queue()
        t.queue.put({'kind':'end','status':'PASS'});t.error=OSError('receive queue overflow')
        with self.assertRaisesRegex(OSError,'overflow'):t.available()

    def test_causal_prefix_and_future_perturbation(self):
        checked=[]
        def hook(env,state,mask,action):
            self.assertEqual(len(env.clip.batches),env.arrived)
            if env.frame==1:
                feature=RichFeatures('V6-3');before=feature(env).copy()
                for p in env.transport.events:
                    if p['kind']=='feature':p['payload']=bytes([119])*640
                env.transport.pcm[:]=123
                np.testing.assert_array_equal(before,feature(env));checked.append(True)
                self.assertEqual(before.shape,(341,))
        e,_=self.setup_case('Fixed-WAIT',hook=hook);e.run();self.assertTrue(checked)

    def test_one_refine_and_exact_wire_budget(self):
        e,_=self.setup_case('forced-REFINE');r=e.run()
        self.assertEqual(len(r['refinements']),1);self.assertEqual(e.models.replacements,1)
        self.assertLessEqual(r['pcm_wire_bytes'],9000)
        request=r['refinements'][0]
        from replay_controller_eval import usb_bytes
        self.assertEqual(request['wire_bytes'],usb_bytes(request['frame'],request['first']))
        self.assertEqual(r['summary']['compact_payload_bytes'],4*640)
        self.assertTrue(all(not d['mask'][2] for d in r['decisions'][1:]))

    def test_eof_during_pcm(self):
        e,_=self.setup_case('forced-REFINE',batches=2,force_frame=5);r=e.run()
        self.assertEqual(len(r['frames']),10);self.assertEqual(r['refinements'][0]['status'],'OK')

    def test_failed_pcm_is_charged_without_replacement(self):
        e,t=self.setup_case('forced-REFINE')
        send=t.send_read
        def fail(*args):
            charge=send(*args);t.events=[p for p in t.events if p['kind']!='pcm_data']
            for p in t.events:
                if p['kind']=='pcm_end':
                    p['status']='OVERWRITTEN';p['wire_bytes']=len(f'PCM END {p["request_id"]} OVERWRITTEN\n')
            return charge
        t.send_read=fail;r=e.run()
        self.assertEqual(e.models.replacements,0);self.assertGreater(r['pcm_wire_bytes'],0)
        self.assertEqual(len(r['refinements']),1)

    def test_chunk_gap_rejected(self):
        e,t=self.setup_case('forced-REFINE');send=t.send_read
        def bad(*args):
            charge=send(*args)
            next(p for p in t.events if p['kind']=='pcm_data')['offset']=256
            return charge
        t.send_read=bad
        with self.assertRaisesRegex(ValueError,'chunk gap'):e.run()

    def test_dropped_batch_fails_closed(self):
        e,t=self.setup_case();t.events=[p for p in t.events if not(p['kind']=='feature' and p['first']==9216)]
        with self.assertRaisesRegex(ValueError,'Dropped/out-of-order'):e.run()
        self.assertEqual(e.dropped_batches,1);self.assertEqual(e.status,'failed')

    def test_deadline_stops_wait_on_stall(self):
        e,t=self.setup_case('Fixed-WAIT',batches=2)
        for p in t.events:
            if p['kind']=='feature' and p['first']==9216:p['received_ms']+=3000
            if p['kind']=='end':p['received_ms']+=3000
        r=e.run();self.assertGreater(r['summary']['wait_timeouts'],0)
        self.assertGreater(r['summary']['late_frames'],0)

    def test_expired_pcm_mask(self):
        masks=[]
        def hook(e,s,m,a):
            if e.frame==0:masks.append(m[2])
        e,t=self.setup_case(hook=hook)
        for p in t.events:
            if p['kind'] in ('feature','end'):p['received_ms']+=2500
        e.run();self.assertEqual(masks,[False])

    def test_all_frozen_learned_policies_execute(self):
        for policy in ['V1-2000','V6-3']:
            seeds=[2026] if policy=='V1-2000' else [2026,2027,2028]
            for seed in seeds:
                e,t=self.setup_case(policy)
                if policy=='V6-3':e=Engine(t,FakeModels(),e.config,policy,seed)
                r=e.run();self.assertEqual(r['status'],'pass');self.assertEqual(len(r['frames']),20)

    def test_sustained_protocol(self):
        e,_=self.setup_case(batches=200);r=e.run()
        self.assertEqual(len(r['frames']),1000);self.assertEqual(e.dropped_batches,0)
        self.assertLessEqual(len(e.clip.predictions),4)

    def test_threaded_full_duplex_transport(self):
        from pcm_usb_probe import UsbReader
        left,right=socket.socketpair();finished=threading.Event();errors=[]
        config=read(ROOT/'models/distill/ds_w0125_window2/student_int8_block5.json')
        def board():
            try:
                right.sendall(b'P13 TFLM model=ds_w0125_window2_block5\nPCM STREAM\n')
                raw=b'FEAT 4096 18176 1140 640\n'+bytes([9])*640
                for i in range(0,len(raw),17):right.sendall(raw[i:i+17])
                command=b''
                while not command.endswith(b'\n'):command+=right.recv(128)
                self.assertEqual(command,b'READ 1 2048 4096\n')
                for offset in range(0,4096,256):
                    right.sendall(f'PCM DATA 1 {offset} 256\n'.encode()+bytes(512))
                    if offset==1024:
                        right.sendall(b'FEAT 9216 23296 1460 640\n'+bytes([9])*640+b'PCM STREAM_END PASS\n')
                right.sendall(b'PCM END 1 OK\n');finished.wait(5)
            except Exception as exc:errors.append(repr(exc))
        thread=threading.Thread(target=board,daemon=True);thread.start()
        try:
            wire=io.StringIO()
            transport=SerialTransport(UsbReader(left.fileno()),timeout=2,wire_log=wire)
            engine=Engine(transport,FakeModels(),config,'forced-REFINE');result=engine.run()
            self.assertEqual(result['status'],'pass');self.assertEqual(len(result['frames']),10)
            self.assertEqual(len(result['refinements']),1);self.assertEqual(result['summary']['compact_payload_bytes'],1280)
            self.assertGreater(result['feature_packets'][0]['received_ms'],0)
            from .verify_wire import verify
            checked=verify([json.loads(line) for line in wire.getvalue().splitlines()],np.full(1280,9),np.zeros(32000))
            self.assertEqual(checked['requests'],1);self.assertEqual(checked['pcm_protocol_bytes'],8536)
        finally:
            finished.set();thread.join(2);left.close();right.close()
        self.assertEqual(errors,[])


def main():
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(IntegrationTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    write(OUT/'software_tests.json',{'status':'pass' if result.wasSuccessful() else 'fail','tests':result.testsRun,
          'failures':[(str(t),msg) for t,msg in result.failures], 'errors':[(str(t),msg) for t,msg in result.errors],
          'hardware_used':False,'sustained_test':'200 synthetic packets / 1000 frames; fake audio model, not throughput evidence'})
    if not result.wasSuccessful():raise SystemExit(1)


if __name__=='__main__':main()
