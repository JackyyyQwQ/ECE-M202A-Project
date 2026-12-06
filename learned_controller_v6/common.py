from . import ROOT
import json,time,pickle
import numpy as np
import torch
from torch import nn
from learned_controller_v5.common import (partitions,read,log,sha,write_json,FrozenRuntime,Features,Pool,replay,
 SCALER,CHECKPOINT,Backbone,aggregate,paired_bootstrap,feasible,DEADLINE,RHO,random_uniform)
from learned_controller_v5.data import load as load_outcomes,lookup,choices_for,useful
from learned_controller_v5.evaluate import verify as verify_replay,score_comparator,traffic_threshold
OUT=ROOT/'output/controller_v6'
V2=ROOT/'output/controller_v2'
V5=ROOT/'output/controller_v5'
CONFIG={'hidden':[128,128],'activation':'ReLU','output':'binary logit; sigmoid at inference',
 'seeds':[2026,2027,2028],'loss':'unweighted BCEWithLogits, each unique eligible training candidate once',
 'lr':1e-4,'batch_size':256,'max_epochs':30,'patience':5,'selection':'highest validation average precision (step PR-AUC), then lower BCE, earlier epoch',
 'rates':[.25,.5,.75,.9],'threshold_matching':'closest validation wire bytes to rate*N*training-median-request-bytes; no F1 criterion; midpoint recording-maximum score thresholds',
 'label':'positive exact marginal pooled timely F1 change after applying branch-minus-never counts to frozen training-only no-refinement totals',
 'deadline':2000,'budget':9000,'mean_limit_ms':850,'p95_limit_ms':1400,
 'normalization':'existing 190 inputs frozen; each added feature dimension fit on available training candidates only; missing normalized values zero; masks unchanged',
 'history_window_primary':5,'same_frame_prior_prefixes':3,'spatial_probability_offsets':[-1,-2,-3,-4,1,2,3,4],
 'history_extension_rule':'V6-1: AP improves in all three seeds, mean AP gain >=0.005, mean F1 improves at >=3/4 traffic levels and mean across rates improves >=0.002 vs V6-0',
 'combination_rule':'top two independent feature families by three-seed mean validation AP, tie mean F1 across traffic; choose history length by mean AP if the extension gate was passed',
 'proceed_rule':'AP improves in all three seeds with mean gain>=0.005; traffic-averaged F1 improves in all three seeds; mean gain>=0.002 and positive mean gain at >=3/4 traffic levels; all points meet 850/1400; versus V6-0',
 'random_seeds':[8101,8102,8103,8104,8105],
 'test_policy':'only fixed train/validation records; no internal-test or reserved public-evaluation recordings'}
INDEPENDENT={'V6-0':[],'V6-1':[('past',4)],'V6-2':[('next',4)],'V6-3':[('temporal',1)]}

def specs(variant):
 if variant in INDEPENDENT:return INDEPENDENT[variant]
 if variant=='V6-1-w3':return [('past',2)]
 if variant=='V6-1-w9':return [('past',8)]
 if variant=='V6-4':return [tuple(x) for x in read(OUT/'combination_decision.json')['specs']]
 raise ValueError(variant)

def dimension(variant):return 190+sum(n*129 if k in ('past','next') else 151 for k,n in specs(variant))

def network(dim):return nn.Sequential(nn.Linear(dim,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,1))

def setup():
 OUT.mkdir(parents=True,exist_ok=True)
 p={**CONFIG,'split_sha256':sha(ROOT/'output/controller_v1/splits.json'),'backbone_sha256':sha(CHECKPOINT),'base_scaler_sha256':sha(SCALER)}
 if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==p
 else:write_json(OUT/'protocol.json',p)
 if not (OUT/'preserved_before.json').exists():
  paths=[]
  for n in ['controller_v1','controller_deadline_sweep','controller_v2','controller_v3','controller_v4','controller_v5']:
   paths.extend(p for p in (ROOT/'output'/n).rglob('*') if p.is_file())
  for i in range(1,6):paths.extend((ROOT/f'learned_controller_v{i}').glob('*.py'))
  paths.extend((ROOT/'scripts').glob('*controller_v[12345]*.py'))
  paths.extend(ROOT.parent/f'Controller_V{i}_Results.md' for i in range(1,6));paths.append(ROOT.parent/'Controller_Deadline_Sweep.md')
  write_json(OUT/'preserved_before.json',{str(p.relative_to(ROOT.parent)):sha(p) for p in paths})

def preserve():
 old=read(OUT/'preserved_before.json')
 for p,h in old.items():assert sha(ROOT.parent/p)==h,p
 for p,h in read(ROOT/'output/controller_v1/provenance.json')['frozen_files'].items():assert sha(ROOT/p)==h,p
 write_json(OUT/'preservation_audit.json',{'status':'pass','previous_files_verified':len(old)})

def f1(v):
 t,p,n=np.asarray(v,dtype=float);return float(2*t/(2*t+p+n)) if 2*t+p+n else 0.
