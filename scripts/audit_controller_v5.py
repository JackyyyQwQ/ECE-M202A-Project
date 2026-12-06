"""Audit V5 outcome identity, pooled probabilities, selection, and preservation."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from learned_controller_v5.common import *
from learned_controller_v5.data import load,batch
from learned_controller_v5.train import load_model,stochastic_metrics
from learned_controller_v2.tables import load_table

def main():
 parts=partitions();allowed=set(parts);assert allowed=={'train','validation'}
 assert {x.name for x in (OUT/'data').iterdir()}==allowed
 assert not {x['source_id'] for x in parts['train']}&{x['source_id'] for x in parts['validation']}
 protocol=read(OUT/'protocol.json')
 assert sha(SCALER)==protocol['scaler_sha256'] and sha(CHECKPOINT)==protocol['backbone_sha256']
 assert sha(ROOT/'output/controller_v1/splits.json')==protocol['split_sha256']
 for p,h in read(OUT/'source_hashes.json').items():assert sha(ROOT/p)==h,p
 # Existing experiment retained its diagnostic-only repair; a fresh run of
 # the corrected implementation needs no repair or historical source copy.
 if (OUT/'source_revision.json').exists():
  old=read(OUT/'source_hashes_at_training.json');current=read(OUT/'source_hashes.json')
  for p in current:
   if p!='learned_controller_v5/data.py':assert old[p]==current[p]
  assert sha(OUT/'source_at_training/data.py')==old['learned_controller_v5/data.py']
 outcomes=0;targets={}
 for part,records in parts.items():
  items=load(part);targets[part]=items
  for r,d in zip(records,items):
   path=OUT/'data'/part/(r['filename']+'.npz');meta=read(path.with_suffix('.json'))
   original=V2/'tables'/part/(r['filename']+'.npz')
   assert meta['npz_sha256']==sha(path) and meta['record']==r
   assert meta['source_arrays_sha256']==sha(original) and meta['source_outcomes_sha256']==sha(original.with_suffix('.json.gz'))
   feature=V2/'ablations/input190/features'/part/(r['filename']+'.npz');assert sha(feature)==meta['feature_sha256']
   arrays,table=load_table(part,r)
   with np.load(feature) as z:
    state=np.column_stack((arrays['state'],z['appended'])).astype(np.float32)[arrays['candidate_frame']]
   assert np.array_equal(state,d['state']) and np.array_equal(d['frame'],arrays['candidate_frame'])
   assert np.isfinite(state).all() and state.shape[1]==190
   for j,outcome in enumerate([table['baseline']]+table['outcomes']):
    assert d['wire'][j]==outcome['pcm_bytes']<=9000 and len(outcome['requests'])<=1
    assert np.array_equal(d['delay'][j],outcome['delays_ms'])
    for name,k in [('timely_boundary','timely'),('boundary','ordinary')]:
     assert d[k][j].tolist()==[outcome['metrics'][name][x] for x in ['tp','fp','fn']]
    outcomes+=1
 probability={};selections={};all_grid_checks=0
 rows=read(OUT/'comparison.json')['controllers']
 for variant in CONFIG['variants']:
  for seed in CONFIG['seeds']:
   folder=OUT/variant/str(seed);cfg=read(folder/'config.json')
   assert cfg['train_recordings']==parts['train'] and cfg['validation_recordings']==parts['validation']
   assert cfg['regularization']==CONFIG['variants'][variant]
   history=[json.loads(s) for s in (folder/'training.jsonl').read_text().splitlines()]
   assert len(history)==read(folder/'complete.json')['epochs']
   for mode in ['constrained','unconstrained']:
    candidates=[]
    for epoch in history:
     for i,item in enumerate(epoch.get('grid',[])):
      s=item['summary']
      if mode=='constrained' and not feasible(s):continue
      candidates.append(((s['timely_boundary']['micro_f1'],-s['mean_frame_delay_ms'],-s['pcm_bytes'],i),epoch['epoch'],item['threshold']))
    best=max(candidates,key=lambda x:x[0]);model,saved=load_model(folder,mode)
    assert (saved['epoch'],saved['threshold'])==best[1:]
    row=rows[f'{variant}/{seed}/{mode}'];assert row['checkpoint_sha256']==sha(folder/f'best_{mode}.pt')
    if mode=='constrained':assert feasible(row)
    selected={}
    for part,items in targets.items():
     batches=[batch(items[i:i+64]) for i in range(0,len(items),64)]
     selected[part]=stochastic_metrics(model,batches,len(items),CONFIG['variants'][variant])
    probability[f'{variant}/{seed}/{mode}']=selected
    for suffix in ['direct','no_refine','overhead']:
     result=read(folder/f'{mode}_{suffix}.json')
     assert [x['filename'] for x in result['clips']]==[x['filename'] for x in parts['validation']]
     assert result['summary']['invalid_requests']==0
     for x in result['clips']:
      assert len(x['requests'])<=1 and x['pcm_bytes']<=9000
      if suffix=='no_refine':assert x['pcm_bytes']==0 and 2 not in x['action_sequence']
    for name,r in row['matched_comparators'].items():
     assert r['absolute_wire_difference']==abs(r['summary']['pcm_bytes']-row['pcm_bytes'])
    selections[f'{variant}/{seed}/{mode}']={'status':'pass','epoch':best[1],'threshold':best[2]}
   for p in folder.glob('epoch*_threshold_replay_checks.json'):
    checks=read(p);assert checks['recordings']==137 and all(x['lookup_equals_actual'] for x in checks['grid'])
    all_grid_checks+=len(checks['grid'])
 preserve();write_json(OUT/'acceptance_audit.json',{'status':'pass','saved_outcomes_verified':outcomes,
  'all_threshold_checks':all_grid_checks,'selected_probability_metrics':probability,'selection_checks':selections,
  'test_accessed':False,'no_new_target_inference':True})
 print('V5 audit passed:',outcomes,'outcomes;',all_grid_checks,'complete-validation threshold checks')

if __name__=='__main__':main()
