import copy
import datetime
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from learned_controller_v1 import data
from learned_controller_v1.core import Environment,utility
from learned_controller_v1.train import network,load_policy
from learned_controller_v1.evaluate import clip_result
from learned_controller_v2.config import partitions,RHO,CHECKPOINT
from final_evaluation import core as final

ROOT=data.ROOT;OUT=ROOT/'output/controller_v1_3';SEEDS=[2026,2027,2028]
read=lambda p:json.loads(Path(p).read_text())
write=data.write_json;sha=data.sha
CONFIG={'network':[61,128,128,3],'rounds':2,'seeds':SEEDS,'deadline_ms':2000,'pcm_budget_bytes':9000,
 'delay_coefficient':.005,'communication_coefficient':.05,'rho':RHO,
 'loss':'mean over states of mean legal non-base actions SmoothL1(beta=0.1) of (Q_a-Q_base)-(G_a-G_base), plus 0.02*KL(anchor softmax || current softmax), temperature=0.05, legal actions only',
 'regularization_weight':.02,'temperature':.05,'huber_beta':.1,'optimizer':'Adam','lr':1e-5,
 'batch_size':256,'weight_decay':0.,'gradient_clip_norm':1.,'pilot_epochs':4,'full_epochs':12,'patience':4,
 'state_sampling':'current-policy path: every fifth frame, every policy WAIT or REFINE, first/last; branches: one forced WAIT at middle eligible frame and REFINE at 25th/75th eligible positions; branch states first/last and every tenth frame',
 'round2_retention':'every fourth Round-1 sampled history per recording; reconstruct exact original prefix, regenerate ALL legal complete outcomes under current Round-2 frozen continuation; 25% retained/75% fresh mini-batch sampling when both exist',
 'reuse':'Round 1 V3/V2-derived outcomes only after exact state/mask/prefix and complete original full-policy suffix action/time/event/count verification; no V1-continuation lookup in Round 2',
 'deployment':'one current network, original legal masked argmax, REPORT-WAIT-REFINE tie order; no margin, blend, gate or sampling',
 'selection':'all 137 validation recordings each epoch; feasible mean<=850,p95<=1400; maximize timely F1 then lower mean delay then fewer PCM bytes then earlier epoch; unconstrained in parallel; epoch0 fallback saved separately from best updated epoch',
 'pilot_expansion':'all three finite/legal; family mean validation F1 >= original minus 0.005; each seed >= original minus 0.01; each mean<=900,p95<=1450; each diagnostic-training F1 >= original minus 0.01; best updated feasible checkpoint if any else unconstrained',
 'round2_if_round1_not_expanded':'still run bounded 96-recording refresh using best updated pilots unless any seed loses >0.02 validation F1 or exceeds mean1000/p951600; Round2 full expansion requires the same screen',
 'convincing':'all three selected updated controllers meet 850/1400; seed-mean timely gain >=0.001; at least two seeds nonnegative vs original; paired source-group 95% lower bound >0; report traffic cost explicitly',
 'bootstrap':{'draws':2000,'seed':2026,'unit':'source-video group'},'held_out':'no internal-test/public audio, cache shards, outcomes or fitting'}


def diagnostic():
    records=read(ROOT/'output/controller_deadline_sweep/headroom_subset.json')['records']
    assert len(records)==96 and all(r in partitions()['train'] for r in records)
    return records


def setup():
    OUT.mkdir(parents=True,exist_ok=True)
    protocol={**CONFIG,'original_checkpoint':str(CHECKPOINT.relative_to(ROOT)),'original_sha256':sha(CHECKPOINT),
        'partitions':partitions(),'diagnostic':diagnostic(),'split_sha256':sha(data.OUT/'splits.json'),
        'frozen_audio_and_replay':read(data.OUT/'provenance.json')}
    path=OUT/'protocol.json'
    if path.exists():assert read(path)==protocol
    else:
        write(path,protocol);write(OUT/'started.json',{'UTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),'protocol_sha256':sha(path)})
    if not (OUT/'preserved_before.json').exists():
        metadata={}
        for root in (ROOT/'output',ROOT/'cache/controller_v1'):
            for p in root.rglob('*'):
                if p.is_file() and OUT not in p.parents:
                    s=p.stat();metadata[str(p.relative_to(ROOT))]=[s.st_size,s.st_mtime_ns]
        sources=[p for directory in ROOT.iterdir() if directory.is_dir() and (directory.name.startswith('learned_controller') or directory.name in ('receiver','refinement_verification','controller_overlooked','final_evaluation','streaming_integration')) and directory.name!='learned_controller_v1_3' for p in directory.glob('*.py')]
        sources+=list(ROOT.parent.glob('Controller_*.md'))
        sources += [ROOT/p for p in protocol['frozen_audio_and_replay']['frozen_files']]
        write(OUT/'preserved_before.json',{'metadata':metadata,'hashes':{str(p.relative_to(ROOT.parent)):sha(p) for p in set(sources)}})
    return protocol


class Runtime(data.FrozenRuntime):
    def __init__(self):
        self.allowed={r['filename']:r for v in partitions().values() for r in v}
        super().__init__();self.labels={k:v for k,v in self.labels.items() if k in self.allowed}
    def clip(self,record):
        assert self.allowed[record['filename']]==record,'Nondevelopment record'
        path=OUT/'cache'/(record['filename']+'.pkl');path.parent.mkdir(parents=True,exist_ok=True)
        old=data.CACHE
        try:
            if path.exists():data.CACHE=path.parent
            c=data.Clip(self,record);c.path=path;return c
        finally:data.CACHE=old


class Policy:
    def __init__(self,model,allow_refine=True,cache=False):
        self.model=model.eval();self.allow_refine=allow_refine;self.cache={} if cache else None
    @torch.inference_mode()
    def __call__(self,env):
        x=env.observation();m=env.mask()
        if not self.allow_refine:m[2]=False
        key=x.tobytes()+m.tobytes()
        if self.cache is not None and key in self.cache:return self.cache[key]
        q=self.model(torch.from_numpy(x)).numpy();assert np.isfinite(q).all()
        a=int(np.where(m,q,-np.inf).argmax())
        if self.cache is not None:self.cache[key]=a
        return a


def model_at(path):
    policy,_=load_policy(path);return policy.model


def feasible(s):return s['mean_frame_delay_ms']<=850 and s['p95_frame_delay_ms']<=1400
def selection_key(s):return (s['timely_boundary']['micro_f1'],-s['mean_frame_delay_ms'],-s['pcm_bytes'])


def components(row,timing):
    counts=row['metrics']['timely_boundary'];tp,fp,fn=[counts[k] for k in ('tp','fp','fn')]
    delta=2*tp-RHO*(2*tp+fp+fn)+RHO*(tp+fn)
    i=np.arange(len(row['delays_ms']));t=(4096+(i+1)*1024)/16+np.array(row['delays_ms'])
    immediate=timing['first_arrival_ms']+(i//5)*timing['batch_interval_ms']+np.where(i//5==0,timing['head_first_ms'],timing['head_batch_ms'])
    delay=float(np.maximum(0,t-immediate).sum()/320);wire=row['pcm_bytes']
    return {'utility_change':float(delta),'delay_units':delay,'pcm_bytes':wire,
            'return':float(delta-.005*delay-.05*wire/9000)}


def fingerprint(env,actions):
    value=[env.frame,env.arrived,env.refined,env.now,env.bytes,env.eof,env.reporter.active.tolist(),
           env.events,env.requests,env.times,actions]
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def finish(env,record,actions):
    r=clip_result(record,env.trace(),env.delays,env.actions,env.bytes,env.labels,2000,invalid=env.invalid_requests)
    r.update(finalization_ms=list(env.times),action_sequence=list(actions),components=components(r,env.timing))
    assert env.invalid_requests==0 and len(env.requests)<=1 and env.bytes<=9000
    assert np.all(np.diff(env.times)>=0)
    return r


def same(a,b):
    for k in ('events','delays_ms','pcm_bytes','action_sequence','finalization_ms'):
        assert a[k]==b[k],k
    assert [list(x) for x in a['requests']]==[list(x) for x in b['requests']]
    for name in ('boundary','timely_boundary'):
        for k in ('tp','fp','fn'):assert a['metrics'][name][k]==b['metrics'][name][k]


def save_gzip(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(path,'wt') as f:json.dump(value,f,allow_nan=False)


def read_gzip(path):
    with gzip.open(path,'rt') as f:return json.load(f)
