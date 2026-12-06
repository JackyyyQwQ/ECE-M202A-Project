"""Audit complete-return ranking targets and preservation without test evaluation."""
from pathlib import Path
import sys,gzip,json
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from learned_controller_v3.core import *

def main():
 summary={};parts=partitions()
 assert not (OUT/'targets/test').exists()
 for part,records in parts.items():
  count=Counter();weights=[];max_error=0.
  for record in records:
   p=OUT/'targets'/part/(record['filename']+'.npz')
   with np.load(p) as z:data={k:z[k] for k in z.files}
   with gzip.open(p.with_suffix('.json.gz'),'rt') as f:info=json.load(f)
   assert info['record']==record and info['npz_sha256']==sha(p)
   assert info['protocol_sha256']==sha(OUT/'protocol.json')
   assert data['state'].shape[1]==190 and np.isfinite(data['state']).all()
   assert not data['mask'][data['kind']==1,2].any()
   count.update(info['counts']);count['states']+=len(data['frame']);count['post_states']+=info['post_states']
   count['refine_unavailable']+=int((~data['mask'][:,2]).sum())
   best=np.argmax(np.where(data['mask'],data['returns'],-np.inf),axis=1)
   for action in range(3):count[f'best_action_{action}']+=int((best==action).sum())
   for i,branches in enumerate(info['outcomes']):
    for a,outcome in enumerate(branches):
     assert (outcome is not None)==data['mask'][i,a]
     if outcome is None:continue
     c=outcome['metrics']['timely_boundary'];u=2*c['tp']-RHO*(2*c['tp']+c['fp']+c['fn'])
     value=u-outcome['initial_utility']-.02*outcome['extra_delay_sum_ms']/320-.05*outcome['pcm_bytes']/9000
     error=abs(value-data['returns'][i,a]);max_error=max(max_error,error);assert error<1e-8
     assert outcome['action_sequence'][int(data['frame'][i])]==a
     assert len(outcome['requests'])<=1 and outcome['pcm_bytes']<=9000
     assert (np.diff(outcome['finalization_ms'])>=0).all()
   for a,b in [(0,1),(0,2),(1,2)]:
    d=np.abs(data['returns'][:,a]-data['returns'][:,b]);legal=data['mask'][:,a]&data['mask'][:,b]
    valid=legal&(d>CONFIG['equal_return_tolerance'])
    count[f'pairs_{a}{b}']+=int(valid.sum());count['equal_pairs_ignored']+=int((legal&~valid).sum())
    preferred_a=valid&(data['returns'][:,a]>data['returns'][:,b])
    count[f'pair_{a}{b}_prefers_{a}']+=int(preferred_a.sum())
    count[f'pair_{a}{b}_prefers_{b}']+=int((valid&~preferred_a).sum())
    weights.extend(d[valid].tolist())
  summary[part]={**dict(count),'max_return_reconstruction_error':max_error,
    'gap_quantiles':np.quantile(weights,[0,.1,.5,.9,.99,1]).tolist(),'sum_pair_weights':sum(weights)}
  print(part,summary[part],flush=True)
 ids=[{r['source_id'] for r in records} for records in parts.values()];assert not ids[0]&ids[1]
 for p,digest in read(OUT/'source_hashes.json').items():assert sha(ROOT/p)==digest
 for seed,settings in read(OUT/'selected_settings.json').items():
  assert sha(OUT/seed/'best.pt')==settings['checkpoint_sha256']
  config=read(OUT/seed/'config.json');assert config['train_recordings']==parts['train'] and config['validation_recordings']==parts['validation']
 audit_preservation()
 write_json(OUT/'target_audit.json',{'status':'pass','partitions':summary,'test_evaluated':False})

if __name__=='__main__':main()
