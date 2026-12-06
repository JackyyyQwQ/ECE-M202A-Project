from . import ROOT
from learned_controller_v3.core import (CONFIG as V3_CONFIG, Features, Policy, Pool, network, ranking_loss,
 replay, RHO, DEADLINE, SCALER, FrozenRuntime, partitions, read, log, sha, write_json)
import numpy as np
import torch
import json,time

OUT=ROOT/'output/controller_v4'
V3=ROOT/'output/controller_v3'
V2=ROOT/'output/controller_v2'
COEFFICIENTS=[0.,.0025,.005,.02]
CONFIG={**V3_CONFIG,'delay_coefficients':COEFFICIENTS,'validation_mean_limit_ms':850.,
 'validation_p95_limit_ms':1400.,'byte_coefficient':.05,
 'selection':'constrained: timely F1 among mean<=850 and p95<=1400; unconstrained: timely F1; ties lower mean delay, fewer bytes, larger margin',
 'early_stopping':'5 epochs without constrained primary F1 improvement; unconstrained best is over this same observed training run',
 'training_source':'exact V3 states, legal masks and complete outcomes; frozen B continuation unchanged',
 'baseline_reward_scope':'report V3 headline rewards are validation, not training; analyze available train REPORT/V1 and all matched validation comparators separately',
 'coefficient_comparison':'three seeds per coefficient; coefficient ranking uses mean constrained validation F1 across fixed seeds, no best-seed substitution'}

def tag(c):return f'{c:g}'
def feasible(s):return s['mean_frame_delay_ms']<=850+1e-9 and s['p95_frame_delay_ms']<=1400+1e-9

def setup():
 OUT.mkdir(parents=True,exist_ok=True)
 protocol={**CONFIG,'scaler_sha256':sha(SCALER),'v3_protocol_sha256':sha(V3/'protocol.json'),
  'split_sha256':sha(ROOT/'output/controller_v1/splits.json')}
 if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==protocol
 else:write_json(OUT/'protocol.json',protocol)
 if not (OUT/'preserved_before.json').exists():
  paths=[]
  for name in ['controller_v1','controller_deadline_sweep','controller_v2','controller_v3']:
   paths.extend(p for p in (ROOT/'output'/name).rglob('*') if p.is_file())
  for name in ['learned_controller_v1','learned_controller_v2','learned_controller_v3']:
   paths.extend((ROOT/name).glob('*.py'))
  paths.extend((ROOT/'scripts').glob('*controller_v[123]*.py'))
  paths.extend(ROOT.parent/n for n in ['Controller_V1_Results.md','Controller_Deadline_Sweep.md','Controller_V2_Results.md','Controller_V3_Results.md'])
  write_json(OUT/'preserved_before.json',{str(p.relative_to(ROOT.parent)):sha(p) for p in paths})

def preserve():
 old=read(OUT/'preserved_before.json')
 for p,d in old.items():assert sha(ROOT.parent/p)==d,p
 for p,d in read(ROOT/'output/controller_v1/provenance.json')['frozen_files'].items():assert sha(ROOT/p)==d,p
 write_json(OUT/'preservation_audit.json',{'status':'pass','previous_files_verified':len(old)})

def rescore(result,c):
 # Existing replay is unchanged; its old reward remains explicitly retained.
 r={**result,'delay_coefficient':c}
 r['clips']=[{**x,'v4_return':x['return_value']+(.02-c)*x['extra_delay_sum_ms']/320} for x in result['clips']]
 r['summary']={**result['summary'],'mean_reward':float(np.mean([x['v4_return'] for x in r['clips']])),
  'mean_original_reward':float(np.mean([x['return_value'] for x in r['clips']])),
  'mean_delay_units':float(np.mean([x['extra_delay_sum_ms']/320 for x in r['clips']])),
  'latency_feasible':feasible(result['summary'])}
 return r

def references():
 result={'REPORT':read(V2/'validation_matched_report.json'),'V1':read(V2/'validation_original_v1.json'),
  'guarded':read(V2/'validation_matched_guarded-no-pcm.json')}
 for k in ['A','B']:
  result[f'V2-{k}-61']=read(V2/k/'2026/validation_direct.json')
  result[f'V2-{k}-190']=read(V2/'ablations/input190'/k/'2026/validation_direct.json')
 for seed in CONFIG['seeds']:result[f'V3-{seed}']=read(V3/str(seed)/'validation_final.json')
 return result
