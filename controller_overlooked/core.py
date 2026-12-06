"""New selection/blending adapters around unchanged frozen replay and backbone."""
import copy
import pickle
import time
from pathlib import Path
import numpy as np
import torch

from .common import *
from learned_controller_v1 import data as original
from learned_controller_v1.core import Environment,utility
from learned_controller_v1.evaluate import clip_result,aggregate
from learned_controller_v2.policy import Backbone
from learned_controller_v2.tables import load_table
from final_evaluation.core import make_policy,f1
from replay_controller_eval import usb_bytes
from usb_detect import predict


class Runtime(original.FrozenRuntime):
    def clip(self,record):
        allowed={r['filename']:r for p in ('train','validation') for r in records(p)}
        assert allowed.get(record['filename'])==record
        assert (original.CACHE/(record['filename']+'.pkl')).exists(),'Required prepared inference cache missing'
        clip=original.Clip(self,record)
        # Any newly needed inference is written only to the isolated experiment.
        clip.path=OUT/'cache_extensions'/(record['filename']+'.pkl')
        clip.path.parent.mkdir(parents=True,exist_ok=True)
        return clip


class BlendClip:
    def __init__(self,base,alpha,part):
        self.base=base;self.alpha=float(alpha);self.part=part
        self.pcm,self.batches,self.record=base.pcm,base.batches,base.record
        self.predictions=base.predictions
        self.path=OUT/'blend_inference'/part/f'{self.record["filename"]}.a{alpha:g}.pkl'
        self.saved={};self.dirty=False
        if self.path.exists():
            with self.path.open('rb') as f:data=pickle.load(f)
            assert data['protocol_sha256']==sha(OUT/'protocol.json') and data['audio_sha256']==self.record['sha256']
            self.saved=data['predictions']
    def predict(self,arrived,refined):
        if refined<0 or self.alpha==1:return self.base.predict(arrived,refined)
        if self.alpha==0:return self.base.predict(arrived,-1)
        key=(arrived,refined)
        if key not in self.saved:
            batches=list(self.batches[:arrived]);block,index=divmod(refined,5)
            batches[block]=batches[block].clone()
            small=batches[block][index];large=torch.from_numpy(self.base.teacher(refined))
            batches[block][index]=(1-self.alpha)*small+self.alpha*large
            with torch.inference_mode():self.saved[key]=predict(self.base.runtime.model,batches)
            self.dirty=True
        return self.saved[key]
    def flush(self):
        if self.dirty:
            self.path.parent.mkdir(parents=True,exist_ok=True);temp=self.path.with_suffix('.tmp')
            with temp.open('wb') as f:pickle.dump({'protocol_sha256':sha(OUT/'protocol.json'),'audio_sha256':self.record['sha256'],
                                                'predictions':self.saved},f,protocol=5)
            temp.replace(self.path);self.dirty=False


def candidate_scores(env):
    """One selection instant, one committed active state, received prefixes only."""
    frame,arrived=env.frame,env.arrived
    thresholds=np.where(env.reporter.active,.3,.5)
    output=[]
    for j in range(frame,min(frame+5,arrived*5)):
        first=max(0,4096+j*1024-2048)
        captured=min(len(env.clip.pcm),int(env.now*16))
        oldest=min(len(env.clip.pcm),int((env.now+100)*16))-32000
        legal=(first>=oldest and first+4096<=captured and (4096+(j+1)*1024)/16+2000-env.now>=125
               and env.budget-env.bytes>=9000 and env.budget-env.bytes>=usb_bytes(j,first))
        if not legal:continue
        current=env.scores[j];margin=float(np.abs(current-thresholds).min())
        distance=max(0.,1-margin/.15)
        adjacent=float(np.abs(current-env.scores[j-1]).max()) if j else 0.
        observed=arrived>1 and j<(arrived-1)*5
        revision=float(np.abs(current-env.clip.predictions[(arrived-1,-1)][j]).max()) if observed else 0.
        temporal=max(adjacent,revision)
        output.append({'frame':j,'distance':distance,'temporal':temporal,'combined':.5*(distance+temporal),
                       'margin':margin,'adjacent_change':adjacent,'same_frame_revision':revision,
                       'revision_available':observed,'probabilities':current.tolist()})
    return {'trigger_frame':frame,'received_prefix':arrived,'selection_ms':env.now,
            'committed_active':env.reporter.active.tolist(),'candidates':output}


class BatchGate:
    def __init__(self,trigger,backbone,rule):
        self.trigger,self.backbone,self.rule=trigger,backbone,rule
        self.plan=None;self.consumed=False
    def __call__(self,env):
        if not self.consumed and self.plan is None and self.trigger(env)==2:
            self.plan=candidate_scores(env)
            options=self.plan['candidates'];assert options and options[0]['frame']==env.frame
            selected=options[0] if self.rule=='first' else max(options,key=lambda r:(r[self.rule],-r['frame']))
            self.plan['selected_frame']=selected['frame']
        if not self.consumed and self.plan is not None and env.frame==self.plan['selected_frame']:
            self.consumed=True;self.plan['actual_decision_ms']=env.now
            self.plan['legal_at_execution']=bool(env.mask()[2])
            self.plan['execution_history']=env.history_id()
            if env.mask()[2]:return 2
        return self.backbone(env.observation(),env.mask())


def finish(env,record,actions,baseline):
    row=clip_result(record,env.trace(),env.delays,env.actions,env.bytes,env.labels,2000,invalid=env.invalid_requests)
    extra=sum(max(0.,t-env.report_time(i)) for i,t in enumerate(env.times))
    boundary=utility(row['metrics']['timely_boundary'],RHO)-baseline['initial_utility']
    row.update(finalization_ms=list(env.times),action_sequence=list(actions),initial_utility=baseline['initial_utility'],
               boundary_return=boundary,extra_delay_sum_ms=extra,delay_cost=.02*extra/320,byte_cost=.05*env.bytes/9000,
               return_value=boundary-.02*extra/320-.05*env.bytes/9000)
    row['reward']=row['return_value']
    assert env.bytes<=9000 and len(env.requests)<=1 and env.invalid_requests==0
    assert np.all(np.diff(env.times)>=0)
    return row


def equivalent(a,b):
    for key in ('events','requests','action_sequence','actions','pcm_bytes','coverage_samples'):
        assert json.dumps(a[key])==json.dumps(b[key]),key
    for metric in ('timely_boundary','boundary'):
        for k in ('tp','fp','fn','micro_f1'):assert a['metrics'][metric][k]==b['metrics'][metric][k],(metric,k)
    for key in ('delays_ms','finalization_ms','return_value','boundary_return','extra_delay_sum_ms'):
        assert np.allclose(a[key],b[key],rtol=0,atol=1e-8),key


def backbone_path(clip,record,runtime,backbone,arrays,table):
    env=Environment(clip,runtime.labels[record['filename']],runtime.timing,2000,RHO,rewards=False)
    snapshots=[];actions=[]
    while not env.done:
        i=env.frame
        assert env.history_id()==arrays['history'][i]
        assert np.array_equal(env.observation(),arrays['state'][i]) and np.array_equal(env.mask(),arrays['mask'][i])
        snapshots.append(env.snapshot())
        action=backbone(env.observation(),env.mask());assert action==arrays['base_action'][i]
        actions.append(action);env.step(action)
    equivalent(finish(env,record,actions,table['baseline']),table['baseline'])
    return env,snapshots,actions


def branch(env,snapshot,record,backbone,base_actions,baseline):
    env.restore(snapshot);frame=env.frame;assert env.mask()[2]
    actions=base_actions[:frame]+[2];env.step(2)
    while not env.done:
        action=backbone(env.observation(),env.mask());actions.append(action);env.step(action)
    row=finish(env,record,actions,baseline);row['candidate_frame']=frame
    assert row['finalization_ms'][:frame]==baseline['finalization_ms'][:frame]
    committed=[e for e in baseline['events'] if e['audio_sample']<4096+frame*1024]
    assert row['events'][:len(committed)]==committed
    return row


def train_reference_gain(row,base):
    counts=np.array(read(ROOT/'output/controller_v6/label_reference.json')['counts'])
    delta=np.array([row['metrics']['timely_boundary'][k]-base['metrics']['timely_boundary'][k] for k in ('tp','fp','fn')])
    return f1(counts+delta)-f1(counts)


def result(rows,bases):
    summary=aggregate(rows,2000);summary['requests']=sum(bool(r['requests']) for r in rows)
    summary['latency_feasible']=summary['mean_frame_delay_ms']<=850 and summary['p95_frame_delay_ms']<=1400
    total=np.array([summary['timely_boundary'][k] for k in ('tp','fp','fn')])
    selected=[]
    for row,base in zip(rows,bases):
        if not row['requests']:continue
        delta=np.array([row['metrics']['timely_boundary'][k]-base['metrics']['timely_boundary'][k] for k in ('tp','fp','fn')])
        selected.append({'filename':row['filename'],'request':row['requests'][0],
            'marginal_pooled_f1':f1(total)-f1(total-delta),'training_reference_f1_gain':train_reference_gain(row,base),
            'boundary_utility_gain':row['boundary_return']-base['boundary_return'],
            'net_return_gain':row['return_value']-base['return_value']})
    summary['useful_request_precision']=sum(r['marginal_pooled_f1']>1e-12 for r in selected)/len(selected) if selected else None
    summary['positive_training_reference_requests']=sum(r['training_reference_f1_gain']>1e-12 for r in selected)
    summary['boundary_utility_gain']=sum(r['boundary_return']-b['boundary_return'] for r,b in zip(rows,bases))
    summary['net_return_gain']=sum(r['return_value']-b['return_value'] for r,b in zip(rows,bases))
    return {'summary':summary,'clips':rows,'request_diagnostics':selected}


def oracle(options,bases):
    q=f1([sum(r['metrics']['timely_boundary'][k] for r in bases) for k in ('tp','fp','fn')]);iterations=[]
    for _ in range(100):
        chosen=[]
        for rows in options:
            values=[]
            for row in rows:
                c=row['metrics']['timely_boundary'];values.append(2*c['tp']-q*(2*c['tp']+c['fp']+c['fn']))
            top=max(values);ties=[i for i,v in enumerate(values) if v>=top-1e-12]
            j=min(ties,key=lambda i:(rows[i]['pcm_bytes'],np.mean(rows[i]['delays_ms']),rows[i].get('candidate_frame',-1)))
            chosen.append(rows[j])
        out=result(chosen,bases);new=out['summary']['timely_boundary']['micro_f1'];iterations.append(new)
        if abs(new-q)<1e-12:break
        q=new
    else:raise AssertionError('Pooled F1 oracle did not converge')
    out['iterations']=iterations
    return out
