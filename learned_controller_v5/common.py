from . import ROOT
import json,time,hashlib
import numpy as np
import torch
from torch import nn
from learned_controller_v2.config import partitions,read,log,RHO,DEADLINE,CHECKPOINT
from learned_controller_v1.data import sha,write_json,FrozenRuntime
from learned_controller_v3.core import Features,Pool,replay,SCALER
from learned_controller_v2.policy import Backbone
from learned_controller_v1.evaluate import aggregate,paired_bootstrap
from learned_controller_v4.common import references,feasible

OUT=ROOT/'output/controller_v5'
V2=ROOT/'output/controller_v2'
CONFIG={'network':[190,128,128,1],'hidden_activation':'ReLU','output_activation':'sigmoid',
 'variants':{'accuracy':0.,'communication':.005},'seeds':[2026,2027,2028],
 'objective':'negative ratio of expected pooled timely counts + lambda * expected total wire bytes/(9000*N)',
 'optimizer':'Adam','lr':.001,'max_epochs':200,'minimum_epochs':50,'validation_interval':5,'patience_checks':8,
 'complete_recording_chunk':64,'gradient':'exact full-training pooled gradient, two passes with one optimizer step per epoch',
 'gradient_clip_norm':1.,'initial_conditional_probability':.01,'final_weight_std':.001,
 'thresholds':[0.,.001,.0025,.005,.0075,.01,.015,.02,.03,.05,.075,.1,.2,.35,.5,.75,.9,.99,None],
 'selection':'maximize complete validation timely F1; ties lower mean delay, lower bytes, higher threshold, earlier epoch',
 'constrained_limits_ms':{'mean':850.,'p95':1400.},'deadline_ms':2000,'budget_bytes':9000,
 'diagnostic_delay_coefficient':.005,'diagnostic_communication_coefficients':[.05,.025,.01,0.],
 'diagnostic_rho':RHO,'random_seeds':[8101,8102,8103,8104,8105],
 'traffic_match':'choose comparator threshold by nearest total validation wire bytes only, no F1 criterion',
 'continuation':'same frozen V1 REPORT/WAIT before and after the sole request',
 'input_history_ablation':'not automatic; first assess unchanged 190-input experiment',
 'early_stop':'constrained validation timely F1, at validation intervals, after minimum epochs',
 'test_access':'train and validation only; do not read internal-test/public audio or metrics'}

def setup():
 OUT.mkdir(parents=True,exist_ok=True)
 p={**CONFIG,'backbone_sha256':sha(CHECKPOINT),'scaler_sha256':sha(SCALER),
  'split_sha256':sha(ROOT/'output/controller_v1/splits.json'),'v2_protocol_sha256':sha(V2/'protocol.json')}
 if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==p
 else:write_json(OUT/'protocol.json',p)
 if not (OUT/'preserved_before.json').exists():
  paths=[]
  for name in ['controller_v1','controller_deadline_sweep','controller_v2','controller_v3','controller_v4']:
   paths.extend(x for x in (ROOT/'output'/name).rglob('*') if x.is_file())
  for i in range(1,5):paths.extend((ROOT/f'learned_controller_v{i}').glob('*.py'))
  paths.extend((ROOT/'scripts').glob('*controller_v[1234]*.py'))
  paths.extend(ROOT.parent/n for n in ['Controller_V1_Results.md','Controller_Deadline_Sweep.md','Controller_V2_Results.md','Controller_V3_Results.md','Controller_V4_Results.md'])
  write_json(OUT/'preserved_before.json',{str(x.relative_to(ROOT.parent)):sha(x) for x in paths})

def preserve():
 old=read(OUT/'preserved_before.json')
 for p,d in old.items():assert sha(ROOT.parent/p)==d,p
 for p,d in read(ROOT/'output/controller_v1/provenance.json')['frozen_files'].items():assert sha(ROOT/p)==d,p
 write_json(OUT/'preservation_audit.json',{'status':'pass','previous_files_verified':len(old)})

def f1(counts):
 t,p,n=np.asarray(counts,dtype=float);return 2*t/(2*t+p+n) if 2*t+p+n else 0.

class Model(nn.Module):
 def __init__(self):
  super().__init__();self.layers=nn.Sequential(nn.Linear(190,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,1))
  nn.init.normal_(self.layers[-1].weight,std=CONFIG['final_weight_std'])
  nn.init.constant_(self.layers[-1].bias,np.log(.01/.99))
 def logits(self,x):return self.layers(x).squeeze(-1)
 def forward(self,x):return torch.sigmoid(self.logits(x))

def selection_probabilities(logits,mask):
 """Columns: never, then each eligible position. Float64 log survival."""
 z=logits.double();log_no=torch.where(mask,nn.functional.logsigmoid(-z),0.)
 prefix=torch.cumsum(log_no,dim=1)-log_no
 first=torch.where(mask,torch.exp(prefix+nn.functional.logsigmoid(z)),0.)
 never=torch.exp(log_no.sum(1,keepdim=True))
 return torch.cat((never,first),dim=1)

def random_uniform(seed,filename,frame):
 digest=hashlib.sha256(f'{seed}:{filename}:{frame}'.encode()).digest()
 return (int.from_bytes(digest[:8],'big')+.5)/2**64

class Policy:
 def __init__(self,backbone,model=None,threshold=None,kind='model',seed=8101,allow_refine=True):
  self.backbone=backbone;self.model=model.eval() if model is not None else None
  self.threshold=threshold;self.features=Features();self.kind=kind;self.seed=seed;self.allow_refine=allow_refine
 @torch.inference_mode()
 def __call__(self,env):
  state=env.observation();mask=env.mask();take=False
  if self.allow_refine and mask[2] and self.threshold is not None:
   if self.kind=='model':take=float(self.model(torch.from_numpy(self.features(env))))>self.threshold
   elif self.kind=='uncertainty':take=float(np.abs(state[20:30]).min())<self.threshold
   elif self.kind=='random':take=random_uniform(self.seed,env.clip.record['filename'],env.frame)<self.threshold
   else:raise ValueError(self.kind)
  return 2 if take else self.backbone(state,mask)
