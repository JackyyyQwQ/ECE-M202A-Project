"""Matched-traffic frozen V2/V5 controls; no baseline weights or code changed."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from learned_controller_v6.common import *
from learned_controller_v6.metrics import match_threshold,gate_diagnostics
from learned_controller_v5.evaluate import cached
from learned_controller_v5.common import Model as V5Model,Policy as V5Policy,references
from learned_controller_v5.data import scores_for
from learned_controller_v6.data import load_features

class V2Score(nn.Module):
 def __init__(self,kind):
  super().__init__();self.kind=kind
  self.layers=nn.Sequential(nn.Linear(190,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,1 if kind=='A' else 2))
 def forward(self,x):
  y=self.layers(x);score=y[...,0] if self.kind=='A' else y[...,0]-y[...,1]
  return torch.sigmoid(score)

def main():
 path=OUT/'baseline_comparison.json'
 if path.exists():return
 items,_,labels,_=load_features('validation','V6-0');pool=Pool(FrozenRuntime(),[d['record'] for d in items]);backbone=Backbone();results={}
 unit=read(OUT/'label_reference.json')['median_request_bytes']
 for family in ['V2-A-190','V2-B-190','V5-accuracy','V5-communication']:
  for seed in CONFIG['seeds']:
   if family.startswith('V2'):
    kind=family.split('-')[1];source=V2/'ablations/input190'/kind/str(seed)/'best.pt'
    saved=torch.load(source,map_location='cpu',weights_only=False);model=V2Score(kind);model.layers.load_state_dict(saved['model'])
   else:
    variant=family.split('-')[1];source=V5/variant/str(seed)/'best_constrained.pt'
    saved=torch.load(source,map_location='cpu',weights_only=False);model=V5Model();model.load_state_dict(saved['model'])
   model.eval();scores=[]
   with torch.inference_mode():
    for d in items:scores.append(np.array([float(model(torch.from_numpy(row))) for row in d['state']]))
   rows={}
   for rate in CONFIG['rates']:
    target=rate*len(items)*unit;t,js=match_threshold(items,scores,target);expected=lookup(items,js)
    folder=OUT/'baselines'/family/str(seed);p=folder/f'{rate:g}.json'
    actual=cached(p,lambda:replay(pool,[d['record'] for d in items],V5Policy(backbone,model,t)))
    verify_replay(actual,expected,items)
    rows[f'{rate:g}']={**actual['summary'],'threshold_sigmoid_score':t,'target_wire_bytes':target,
     'diagnostics':gate_diagnostics(items,labels,scores,js,t),'lookup_equals_actual':True,'choices':js}
   results[f'{family}/{seed}']={'checkpoint':str(source.relative_to(ROOT)),'checkpoint_sha256':sha(source),'traffic':rows}
   log(f'matched frozen baseline {family}/{seed}')
 refs=references();fixed={k:v['summary'] for k,v in refs.items() if not k.startswith('V3')}
 for v in ['accuracy','communication']:
  for s in CONFIG['seeds']:fixed[f'V5-{v}-{s}']=read(V5/v/str(s)/'constrained_direct.json')['summary']
 oracle=read(V5/'communication_diagnostic.json')['partitions']['validation']['pooled_f1_oracle']
 write_json(path,{'matched':results,'fixed':fixed,'privileged_oracle':oracle,
  'oracle_definition':'unrestricted exact pooled F1 over saved single-refinement/never choices; diagnostic only, not matched-traffic deployable policy'})
 pool.flush();print('V6 baseline comparisons complete')

if __name__=='__main__':main()
