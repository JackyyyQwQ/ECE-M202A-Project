"""Streaming scheduling adapter, with unchanged frozen models and observations."""
import time
from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch

from . import ROOT
from .policies import FrozenNetwork
from final_evaluation.core import make_policy, read, sha
from learned_controller_v1.core import Environment
from replay_controller_eval import usb_bytes
from usb_detect import EventReporter, CLASSES, predict, encode_pcm_features


class AudioModels:
    def __init__(self,model,mel):self.model=model;self.mel=mel
    @torch.inference_mode()
    def probabilities(self,batches,refined,replacement):
        data=list(batches)
        if refined>=0:
            block,index=divmod(refined,5);data[block]=data[block].clone();data[block][index]=replacement
        return predict(self.model,data)
    @torch.inference_mode()
    def replacement(self,payload,frame,first):
        return encode_pcm_features(self.model,self.mel,payload)[(4096+frame*1024-first)//1024]


class Engine:
    def __init__(self,transport,models,config,policy='REPORT',seed=2026,force_frame=0,decision_hook=None,allow_refine=True):
        self.transport=transport;self.clock=transport.clock;self.models=models;self.config=config
        protocol_path=ROOT/'output/final_evaluation/protocol.json'
        self.protocol=read(protocol_path)
        assert sha(protocol_path)==(protocol_path.parent/'protocol.sha256').read_text().strip()
        for p,h in self.protocol['frozen_inputs'].items():assert sha(ROOT/p)==h,p
        self.policy_name=policy;self.seed=seed;self.force_frame=force_frame;self.decision_hook=decision_hook
        self.spec=next((s for s in self.protocol['policies'] if s['id']==(f'V6-3-{seed}' if policy=='V6-3' else policy)),None)
        self.allow_refine=allow_refine
        if policy in ('V1.3','V1-2000'):
            self.policy=FrozenNetwork(policy,seed);self.spec=self.policy.spec
        else:
            if policy!='forced-REFINE' and self.spec is None:raise ValueError(policy)
            self.policy=make_policy(self.spec,allow_refine=allow_refine) if self.spec else None
        self.timing=self.protocol['timing'];self.deadline=2000;self.budget=9000
        self.frame=0;self.arrived=0;self.bytes=0;self.refined=-1;self.eof=False;self.attempted=False
        self.clip=SimpleNamespace(batches=[],predictions={})
        self.reporter=EventReporter(CLASSES);self.scores=None;self.replacement=None
        self.origin=None;self.latest=None;self.events=[];self.frames=[];self.decisions=[];self.requests=[];self.packets=[]
        self.actions=Counter();self.model_ms=[];self.controller_ms=[];self.dropped_batches=0;self.wait_timeouts=0;self._decision_now=None
        self.active_request=None;self.pcm=bytearray();self.request_status=None;self.status='running'

    @property
    def host_ms(self):return self.clock.now()-self.origin if self.origin is not None else 0.
    @property
    def now(self):
        if self._decision_now is not None:return self._decision_now
        board=0 if self.latest is None else self.latest['ready_ms']+self.clock.now()-self.latest['received_ms']
        return max(self.host_ms,board)
    @property
    def done(self):return self.eof and self.frame>=self.arrived*5
    def arrival(self,batch):
        if self.latest is None:return self.timing['first_arrival_ms']
        return max(self.latest['received_ms']-self.origin,self.latest['ready_ms'])+self.timing['batch_interval_ms']
    def slack(self):return (4096+(self.frame+1)*1024)/16+self.deadline-self.now
    def interval(self):
        first=max(0,4096+self.frame*1024-2048)
        if self.latest is None:return first,False,-float('inf')
        elapsed=max(0.,self.now-self.latest['ready_ms'])
        oldest=self.latest['captured']+int(np.ceil((elapsed+100)*16))-32000
        available=first>=oldest and first+4096<=self.latest['captured']
        lifetime=(first+32000-self.latest['captured'])/16-elapsed-100
        return first,bool(available),lifetime
    def mask(self):
        if self.done:return np.zeros(3,dtype=bool)
        first,available,_=self.interval();remaining=self.budget-self.bytes
        return np.array([True,self.slack()>=335 and not self.eof,
             self.allow_refine and self.slack()>=125 and available and not self.attempted and self.frame+1<=65535
             and remaining>=9000 and remaining>=usb_bytes(self.frame,first)],dtype=bool)
    def observation(self):return Environment.observation(self)

    def compute_head(self):
        tick=time.perf_counter_ns()
        self.scores=self.models.probabilities(self.clip.batches,self.refined,self.replacement)
        elapsed=(time.perf_counter_ns()-tick)/1e6;self.clock.compute(elapsed)
        self.model_ms.append({'kind':'BiGRU','prefix':self.arrived,'duration_ms':elapsed})
        if self.scores.shape!=(self.arrived*5,10) or not np.isfinite(self.scores).all():raise ValueError('Invalid Model 2 output')
        self.clip.predictions[(self.arrived,self.refined)]=self.scores
        # Only four prefix outputs can be consumed by V6-3. Raw compact prefix
        # stays intact for the unchanged bidirectional recurrent model.
        for key in list(self.clip.predictions):
            if key[0]<self.arrived-3:del self.clip.predictions[key]

    def accept(self,p):
        kind=p['kind']
        if kind=='error':raise OSError(p['error'])
        if kind=='model':
            if p['model']!=self.config['firmware_model']:raise ValueError('Wrong firmware model')
            self.model_verified=True;return
        if kind=='start':
            if self.origin is not None or not getattr(self,'model_verified',False):raise ValueError('Missing/wrong model banner or duplicate stream')
            self.origin=p['received_ms'];return
        if kind=='preamble':
            if self.origin is not None:raise ValueError('Unexpected text inside stream')
            return
        if self.origin is None:raise ValueError('Packet before verified stream header')
        if kind=='feature':
            if self.eof:raise ValueError('Feature after stream end')
            expected=4096+self.arrived*5120
            if p['first']!=expected:
                self.dropped_batches+=max(1,abs(p['first']-expected)//5120)
                raise ValueError(f'Dropped/out-of-order batch: expected sample {expected}, got {p["first"]}')
            if self.latest and (p['ready_ms']<self.latest['ready_ms'] or p['captured']<self.latest['captured']):
                raise ValueError('Board clock/capture regressed')
            if len(p['payload'])!=640:raise ValueError('Wrong compact payload size')
            vector=np.frombuffer(p['payload'],dtype=np.int8).reshape(5,128)
            decoded=(vector.astype(np.float32)-self.config['output_zero_point'])*self.config['output_scale']
            self.clip.batches.append(torch.from_numpy(decoded));self.arrived+=1;self.latest=p
            self.packets.append({**{k:v for k,v in p.items() if k!='payload'},
                'host_received_ms':p['received_ms']-self.origin,
                'arrival_minus_board_ready_ms':p['received_ms']-self.origin-p['ready_ms'],
                'host_queue_delay_ms':max(0.,self.clock.now()-p['received_ms'])})
            self.compute_head();return
        if kind=='end':
            if p['status']!='PASS':raise ValueError('Nano stream reported failure')
            self.eof=True;return
        if kind in ('pcm_data','pcm_end'):
            if self.active_request is None or p['request_id']!=self.active_request['id']:raise ValueError('Unexpected PCM request ID')
            self.bytes+=p['wire_bytes']
            if self.bytes>self.budget:raise ValueError('PCM budget exceeded by wire response')
            if kind=='pcm_data':
                if p['offset']*2!=len(self.pcm) or len(p['payload'])!=2*p['count']:raise ValueError('PCM chunk gap/duplicate')
                self.pcm.extend(p['payload'])
            else:
                if p['status'] not in ('OK','OVERWRITTEN','FUTURE','INVALID'):raise ValueError('Unknown PCM status')
                if p['status']=='OK' and len(self.pcm)!=8192:raise ValueError('Incomplete successful PCM response')
                self.request_status=p['status']
            return
        raise ValueError(f'Unknown packet {kind}')

    def pump(self,deadline):
        packet=self.transport.get(deadline)
        if packet is None:return False
        self.accept(packet);return True
    def drain(self):
        while self.transport.available():self.pump(self.clock.now())

    def refine(self):
        first,_,_=self.interval();rid=self.frame+1
        self.attempted=True;self.active_request={'id':rid,'frame':self.frame,'first':first,'start_host_ms':self.host_ms}
        self.pcm=bytearray();self.request_status=None
        before=self.bytes
        tx_before=self.transport.counters.get('tx_pcm_bytes',0)
        try:self.transport.send_read(rid,first,4096)
        finally:
            # Includes a partially transmitted command when the write fails.
            self.bytes+=self.transport.counters.get('tx_pcm_bytes',0)-tx_before
        # The request must finish before the frame deadline; a late/incomplete
        # reply aborts the session rather than hiding bytes or retrying off-budget.
        deadline=self.clock.now()+max(0.,self.slack())
        while self.request_status is None:
            if not self.pump(deadline):raise TimeoutError('PCM response exceeded reporting deadline')
        request={**self.active_request,'status':self.request_status,'wire_bytes':self.bytes-before,
                 'rtt_ms':self.host_ms-self.active_request['start_host_ms']}
        recompute_start=self.clock.now()
        if self.request_status=='OK':
            tick=time.perf_counter_ns();replacement=self.models.replacement(bytes(self.pcm),self.frame,first)
            elapsed=(time.perf_counter_ns()-tick)/1e6;self.clock.compute(elapsed)
            self.model_ms.append({'kind':'large CNN','duration_ms':elapsed})
            self.refined=self.frame;self.replacement=replacement;self.compute_head()
        request['host_recompute_ms']=self.clock.now()-recompute_start
        self.requests.append(request);self.active_request=None;self.drain()

    def report_frame(self,action):
        host=self.host_ms;aligned=self.now;sample=4096+self.frame*1024;end_ms=(sample+1024)/16
        row={'frame':self.frame,'audio_sample':sample,'host_report_ms':host,'board_aligned_report_ms':aligned,
             'nominal_frame_delay_ms':host-end_ms,'conservative_frame_delay_ms':aligned-end_ms,
             'received_batches':self.arrived,'action':action,'scores':self.scores[self.frame].tolist()}
        self.frames.append(row)
        for event in self.reporter.accept(self.scores[self.frame],sample):
            event['host_report_ms']=host;event['board_aligned_report_ms']=aligned;self.events.append(event)
        self.actions[['REPORT','LOOKAHEAD','REFINE'][action]]+=1;self.frame+=1

    def run(self):
        try:
            while not self.done:
                self.drain()
                if self.done:break
                if self.frame>=self.arrived*5:
                    if not self.pump(self.clock.now()+10000):raise TimeoutError('No next feature/EOF within 10 seconds')
                    continue
                self._decision_now=self.now
                selected_arrived=self.arrived
                selected_time=self._decision_now;selected_host=self.host_ms
                tick=time.perf_counter_ns()
                observation=self.observation();mask=self.mask()
                if self.policy is None:action=2 if self.frame>=self.force_frame and mask[2] else 0
                elif isinstance(self.policy,FrozenNetwork):action=self.policy.select(observation,mask)
                else:action=self.policy(self)
                elapsed=(time.perf_counter_ns()-tick)/1e6;self.clock.compute(elapsed);self.controller_ms.append(elapsed)
                if self.decision_hook:self.decision_hook(self,observation,mask,action)
                self._decision_now=None
                self.drain()
                decision={'frame':self.frame,'host_ms':self.host_ms,'aligned_ms':self.now,'selected_action':int(action),
                          'observation_host_ms':selected_host,'observation_aligned_ms':selected_time,
                          'received_batches_at_selection':selected_arrived,
                          'controller_scores':self.policy.last_scores.tolist() if isinstance(self.policy,FrozenNetwork) else None,
                          'mask':mask.tolist(),'observation61':observation.tolist(),'pcm_bytes_before':self.bytes}
                # Physical processing can consume slack after selection.
                rechecked=self.mask();decision['execution_mask']=rechecked.tolist()
                if not rechecked[action]:
                    decision['safety_fallback']='selected action expired during computation';action=0
                decision['action']=int(action)
                self.decisions.append(decision)
                if action==1:
                    deadline=self.clock.now()+max(0.,self.slack())
                    while self.arrived==selected_arrived and not self.eof:
                        if not self.pump(deadline):self.wait_timeouts+=1;decision['wait_timeout']=True;break
                    self.drain()
                elif action==2:self.refine()
                self.report_frame(action)
            if not self.frames:raise ValueError('Empty stream')
            self.status='pass'
        except Exception as exc:
            self.status='failed';self.error=repr(exc);raise
        finally:self.transport.close()
        return self.trace()

    def trace(self):
        delay=[r['nominal_frame_delay_ms'] for r in self.frames]
        conservative=[r['conservative_frame_delay_ms'] for r in self.frames]
        counters=self.transport.wire_counts() if hasattr(self.transport,'wire_counts') else dict(self.transport.counters)
        # Reader counters include received packets not consumed after an error.
        actual_pcm=max(self.bytes,sum(counters.get(k,0) for k in
                       ('tx_pcm_bytes','pcm_data_bytes','pcm_end_bytes','pcm_incomplete_bytes')))
        return {'status':self.status,'error':getattr(self,'error',None),'policy':self.policy_name,'seed':self.seed,
                'refine_enabled':self.allow_refine,
                'frozen_spec':self.spec,'deadline_ms':self.deadline,'pcm_budget_bytes':self.budget,
                'model':self.config['firmware_model'],'sample_rate_hz':16000,
                'coverage_samples':[4096,4096+self.frame*1024],'frames':self.frames,'events':self.events,
                'decisions':self.decisions,'refinements':self.requests,'pcm_wire_bytes':actual_pcm,
                'unfinished_request':self.active_request,
                'feature_packets':self.packets,'actions':dict(self.actions),'model_compute_ms':self.model_ms,
                'controller_ms':self.controller_ms,'wire_counters':counters,
                'transport_kind':type(self.transport).__name__,
                'stream_origin_monotonic_ms':self.origin,
                'clock_kind':type(self.clock).__name__,
                'device_telemetry':{'producer_missed_ticks_numeric':None,'feature_queue_high_water':None,
                    'note':'Frozen stream exposes PASS/FAIL only. Verified firmware PASS implies zero missed ticks; failure counts and MCU queue depth are not transmitted.'},
                'time_origin':'receipt of PCM STREAM; one-way start/clock uncertainty remains; board-aligned conservative clock also reported',
                'summary':{'frames':len(self.frames),'batches':self.arrived,'dropped_batches':self.dropped_batches,
                           'queue_high_water':self.transport.high_water,'wait_timeouts':self.wait_timeouts,
                           'mean_frame_delay_ms':float(np.mean(delay)) if delay else None,
                           'p95_frame_delay_ms':float(np.quantile(delay,.95)) if delay else None,
                           'late_frames':sum(d>2000 for d in delay),'conservative_late_frames':sum(d>2000 for d in conservative),
                           'compact_payload_bytes':640*self.arrived,'feature_wire_bytes':counters.get('feature_bytes',0),
                           'pcm_wire_bytes':actual_pcm,
                           'unclassified_received_bytes':counters.get('rx_unparsed_bytes',0),
                           'received_application_bytes':counters.get('rx_bytes'),
                           'stream_protocol_bytes':actual_pcm+sum(counters.get(k,0) for k in ['feature_bytes','start_bytes','end_bytes']),
                           'total_application_bytes':counters.get('rx_bytes',sum(counters.get(k+'_bytes',0) for k in
                               ('feature','start','end','model','preamble','pcm_data','pcm_end')))+counters.get('tx_pcm_bytes',0)}}
