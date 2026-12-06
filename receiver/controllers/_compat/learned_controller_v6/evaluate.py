from .common import *
from .data import load_features
from .metrics import score_model,match_threshold,gate_diagnostics
from .features import Gate
from .train import load_model
from learned_controller_v5.common import Policy as Comparator
from learned_controller_v5.evaluate import cached

def evaluate(variant,seed,pool):
 folder=OUT/variant/str(seed);dest=folder/'controller_results.json'
 if dest.exists():return read(dest)
 items,x,labels,gains=load_features('validation',variant);model,saved=load_model(folder)
 joined=np.concatenate(x);p=score_model(model,joined,exact=True);scores=np.split(p,np.cumsum([len(z) for z in x])[:-1])
 np.savez_compressed(folder/'validation_exact_scores.npz',score=p,offsets=np.cumsum([0]+[len(z) for z in x]))
 records=[d['record'] for d in items];backbone=Backbone();rows={}
 unit=read(OUT/'label_reference.json')['median_request_bytes'];base=lookup(items,[0]*len(items))
 for rate in CONFIG['rates']:
  target=rate*len(items)*unit;t,js=match_threshold(items,scores,target);expected=lookup(items,js)
  path=folder/f'validation_{rate:g}.json';policy=Gate(variant,model,t,backbone)
  actual=cached(path,lambda:replay(pool,records,policy));verify_replay(actual,expected,items)
  diag=gate_diagnostics(items,labels,scores,js,t);wire=actual['summary']['pcm_bytes'];comparisons={}
  # Match controls to this policy's actual achieved wire total, not an ideal count.
  for kind,random_seed in [('uncertainty',None)]+[('random',s) for s in CONFIG['random_seeds']]:
   comparator_scores=score_comparator(items,kind,random_seed);ct,cj=traffic_threshold(items,comparator_scores,wire)
   other_expected=lookup(items,cj);name=kind if random_seed is None else f'random-{random_seed}'
   # Shared cache avoids re-evaluating identical matched comparator policies.
   identity=sha_text(json.dumps([kind,random_seed,ct]));other_path=OUT/'comparators'/f'{identity}.json'
   other=cached(other_path,lambda kind=kind,rs=random_seed,ct=ct:replay(pool,records,Comparator(backbone,threshold=ct,kind=kind,seed=rs)))
   verify_replay(other,other_expected,items,full=False)
   comparisons[name]={'threshold':ct,'seed':random_seed,'summary':other['summary'],
    'realized_useful':useful(items,cj),'absolute_byte_mismatch':abs(other['summary']['pcm_bytes']-wire),
    'paired_v6_minus_comparator':paired_bootstrap(other,actual)}
  overhead=actual['summary']['controller_p95_ms']
  timed=cached(folder/f'overhead_{rate:g}.json',lambda:replay(pool,records,policy,overhead))
  rows[f'{rate:g}']={**actual['summary'],'target_request_fraction':rate,'target_wire_bytes':target,
   'threshold':t,'request_fraction':diag['requests']/len(items),'latency_feasible':feasible(actual['summary']),
   'diagnostics':diag,'paired_vs_backbone':paired_bootstrap(base,actual),'matched_comparators':comparisons,
   'overhead':timed['summary'],'charged_controller_ms':overhead,'lookup_equals_actual':True,'choices':js}
 write_json(dest,{'variant':variant,'seed':seed,'selected_epoch':saved['epoch'],'checkpoint_sha256':sha(folder/'best.pt'),
  'prediction':read(folder/'validation_prediction.json'),'traffic':rows})
 log(f'causal validation complete {variant}/{seed}');return read(dest)

def sha_text(value):
 import hashlib
 return hashlib.sha256(value.encode()).hexdigest()[:24]
