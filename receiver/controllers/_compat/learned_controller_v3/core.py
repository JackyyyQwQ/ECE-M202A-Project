import json
import time
from contextlib import nullcontext
import numpy as np
import torch
from torch import nn
from . import ROOT
from learned_controller_v1.data import sha, write_json, FrozenRuntime
from learned_controller_v1.core import Environment, utility
from learned_controller_v1.evaluate import aggregate
from learned_controller_v2.config import RHO, DEADLINE, partitions, read, log
from learned_controller_v2.policy import Backbone
from learned_controller_v2.tables import finish_result

OUT=ROOT/'output/controller_v3'
V2=ROOT/'output/controller_v2'
SCALER=V2/'ablations/input190/scaler.npz'
CONFIG={'network':[190,128,128,3], 'activation':'ReLU', 'lr':1e-4,'batch_size':256,
 'max_epochs':30,'patience':5,'seeds':[2026,2027,2028], 'deadline':2000,'budget':9000,'rho':RHO,
 'margins':[0.,.05,.1,.2,.4,1.,None],
 'margin_rule':'subtract common margin from WAIT and REFINE scores, mask illegal, argmax REPORT then WAIT then REFINE on ties; None means REPORT-only',
 'loss':'sum(abs(Ga-Gb)*softplus(-sign(Ga-Gb)*(sa-sb)))/sum(abs(Ga-Gb)) over legal unequal pairs in batch',
 'equal_return_tolerance':1e-10,'generation':'all B-path states; two outcome-independent refinement histories at eligible-position quartiles .25 and .75; post-refinement states every tenth frame plus first and last',
 'selection':'full validation timely F1, then lower frame delay, fewer bytes, larger margin; primary seed 2026',
 'diagnostic_states':'every tenth visited validation frame with >=2 legal actions plus every selected REFINE; exact three-way rollouts with frozen selected V3 continuation',
 'iteration_consideration':'seed2026 validation gain >=0.005 vs V1, paired CI lower>0, and mean reward >= V1; then inspect three-seed robustness before deciding',
 'test_access':'no test/public audio, targets or evaluation'}

def setup():
 OUT.mkdir(parents=True,exist_ok=True)
 protocol={**CONFIG,'scaler_sha256':sha(SCALER),'split_sha256':sha(ROOT/'output/controller_v1/splits.json'),
   'backbone_sha256':sha(ROOT/'output/controller_deadline_sweep/2000/training/best.pt')}
 if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==protocol
 else:write_json(OUT/'protocol.json',protocol)
 manifest=OUT/'preserved_before.json'
 if not manifest.exists():
  files=[]
  for folder in ['output/controller_v1','output/controller_deadline_sweep','output/controller_v2']:
   files += [p for p in (ROOT/folder).rglob('*') if p.is_file()]
  for folder in ['learned_controller_v1','learned_controller_v2']:
   files += list((ROOT/folder).glob('*.py'))
  files += list((ROOT/'scripts').glob('*controller_v2*.py'))
  files += [ROOT.parent/n for n in ['Controller_V1_Results.md','Controller_Deadline_Sweep.md','Controller_V2_Results.md']]
  write_json(manifest,{str(p.relative_to(ROOT.parent)):sha(p) for p in files})

def audit_preservation():
 old=read(OUT/'preserved_before.json')
 for p,digest in old.items():assert sha(ROOT.parent/p)==digest,p
 for p,digest in read(ROOT/'output/controller_v1/provenance.json')['frozen_files'].items():assert sha(ROOT/p)==digest
 write_json(OUT/'preservation_audit.json',{'status':'pass','previous_files_verified':len(old)})

class Features:
 def __init__(self):
  with np.load(SCALER) as s:self.mean=s['mean'];self.std=s['std']
 def __call__(self,env):
  assert env.frame<env.arrived*5
  block,index=divmod(env.frame,5)
  compact=env.clip.batches[block][index].numpy()
  return np.concatenate((env.observation(),(compact-self.mean)/self.std,
   [np.float32((4096+env.frame*1024)/16000/10)])).astype(np.float32)

def network():return nn.Sequential(nn.Linear(190,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,3))

def choose(scores,mask,margin):
 if margin is None:return 0
 adjusted=np.asarray(scores).copy();adjusted[1:]-=margin;adjusted[~mask]=-np.inf
 return int(np.argmax(adjusted))

class Policy:
 def __init__(self,model,margin,allow_refine=True):self.model=model.eval();self.margin=margin;self.features=Features();self.allow_refine=allow_refine
 @torch.inference_mode()
 def __call__(self,env):
  q=self.model(torch.from_numpy(self.features(env))).numpy()
  assert np.isfinite(q).all()
  mask=env.mask()
  if not self.allow_refine:mask[2]=False
  return choose(q,mask,self.margin)

def continuation(backbone):return lambda env:backbone(env.observation(),env.mask())

def finish(env,record,actions):
 r=finish_result(env,record,actions)
 return r

def complete_branch(env,record,snapshot,action,follow):
 env.restore(snapshot);actions=list(snapshot['_sequence'])
 env.step(int(action));actions.append(int(action))
 while not env.done:
  a=follow(env);env.step(a);actions.append(a)
 return finish(env,record,actions)

def snapshot(env,actions):
 s=env.snapshot();s['_sequence']=list(actions);return s

def replay(runtime,records,policy,overhead=0.):
 clips=[]
 for record in records:
  with runtime.clip(record) as clip:
   env=Environment(clip,runtime.labels[record['filename']],runtime.timing,DEADLINE,RHO)
   actions=[];times=[]
   while not env.done:
    t=time.perf_counter_ns();a=policy(env);times.append((time.perf_counter_ns()-t)/1e6)
    env.step(a,overhead_ms=overhead);actions.append(a)
   clips.append(finish_result(env,record,actions,times))
 return {'summary':aggregate(clips,DEADLINE),'clips':clips,'charged_controller_ms':overhead}

class Pool:
 def __init__(self,runtime,records):
  self.labels=runtime.labels;self.timing=runtime.timing
  self.clips={r['filename']:runtime.clip(r) for r in records}
 def clip(self,record):return nullcontext(self.clips[record['filename']])
 def flush(self):
  for c in self.clips.values():c.flush()

def ranking_loss(scores,returns,masks):
 terms=[];weights=[]
 for a,b in [(0,1),(0,2),(1,2)]:
  delta=returns[:,a]-returns[:,b]
  keep=masks[:,a]&masks[:,b]&(delta.abs()>CONFIG['equal_return_tolerance'])
  w=delta[keep].abs()
  terms.append((w*nn.functional.softplus(-delta[keep].sign()*(scores[keep,a]-scores[keep,b]))).sum())
  weights.append(w.sum())
 denominator=sum(weights)
 return sum(terms)/denominator.clamp_min(1e-12)

def load_policy(folder):
 saved=torch.load(folder/'best.pt',map_location='cpu',weights_only=False)
 model=network();model.load_state_dict(saved['model'])
 return Policy(model,saved['margin']),saved
