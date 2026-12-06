"""Audit frozen targets, validation selection, full outcomes and preservation."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from learned_controller_v4.common import *
from learned_controller_v4.data import reconstruct
from learned_controller_v1.data import annotations

def main():
 parts=partitions();labels=annotations();timing=read(ROOT/'output/controller_v1/provenance.json')['timing']
 assert not {r['source_id'] for r in parts['train']}&{r['source_id'] for r in parts['validation']}
 assert set(p.name for p in (OUT/'components').iterdir())=={'train','validation'}
 assert sha(SCALER)==read(OUT/'protocol.json')['scaler_sha256']
 assert sha(ROOT/'output/controller_v1/splits.json')==read(OUT/'protocol.json')['split_sha256']
 for p,d in read(OUT/'source_hashes.json').items():assert sha(ROOT/p)==d,p
 pair_stats={};target_count=0
 for part,records in parts.items():
  counts={tag(c):{'unequal_pairs':0,'equal_pairs':0,'sum_weights':0.,'report_wait_weights':0.,'wait_winning_weight':0.,'refine_winning_weight':0.} for c in COEFFICIENTS}
  for r in records:
   path=OUT/'components'/part/(r['filename']+'.npz');info=read(path.with_suffix('.json'))
   src=V3/'targets'/part/(r['filename']+'.npz')
   assert sha(path)==info['components_sha256'] and sha(src)==info['v3_array_sha256']
   assert sha(src.with_suffix('.json.gz'))==info['v3_outcomes_sha256']
   assert info['record']==r and info['protocol_sha256']==sha(OUT/'protocol.json')
   with np.load(path) as z:base=z['base_without_delay'];delay=z['delay_units'];m=z['mask'];kind=z['kind']
   with np.load(src) as z:old=z['returns'];assert np.array_equal(m,z['mask']) and np.array_equal(kind,z['kind'])
   assert not m[kind==1,2].any()
   for c in COEFFICIENTS:
    with np.load(OUT/'targets'/tag(c)/part/(r['filename']+'.npz')) as z:g=z['returns']
    assert np.isfinite(g).all() and np.allclose(g[m],(base-c*delay)[m],rtol=0,atol=1e-8)
    if c==.02:assert np.array_equal(g,old)
    target_count+=int(m.sum())
    stats=counts[tag(c)]
    for a,b in [(0,1),(0,2),(1,2)]:
     delta=g[:,a]-g[:,b];legal=m[:,a]&m[:,b];valid=legal&(np.abs(delta)>CONFIG['equal_return_tolerance'])
     stats['unequal_pairs']+=int(valid.sum());stats['equal_pairs']+=int((legal&~valid).sum())
     stats['sum_weights']+=float(np.abs(delta[valid]).sum())
     if (a,b)==(0,1):
      stats['report_wait_weights']+=float(np.abs(delta[valid]).sum())
      stats['wait_winning_weight']+=float(-delta[valid&(delta<0)].sum())
     if b==2:stats['refine_winning_weight']+=float(-delta[valid&(delta<0)].sum())
  pair_stats[part]=counts
 audited_clips=0;reference=[];selections={}
 for c in COEFFICIENTS:
  for seed in CONFIG['seeds']:
   folder=OUT/tag(c)/str(seed);cfg=read(folder/'config.json');selected=read(folder/'selected.json')
   assert cfg['train_recordings']==parts['train'] and cfg['validation_recordings']==parts['validation']
   assert cfg['delay_coefficient']==c and cfg['seed']==seed
   history=[json.loads(x) for x in (folder/'training.jsonl').read_text().splitlines()]
   assert len(history)==read(folder/'complete.json')['epochs']
   for mode in ['constrained','unconstrained']:
    candidates=[]
    for epoch in history:
     for i,item in enumerate(epoch['grid']):
      s=item['summary']
      if mode=='constrained' and not feasible(s):continue
      candidates.append(((s['timely_boundary']['micro_f1'],-s['mean_frame_delay_ms'],-s['pcm_bytes'],i),epoch['epoch'],item['margin']))
    best=max(candidates,key=lambda z:z[0]);setting=selected[mode]
    assert (setting['epoch'],setting['margin'])==(best[1],best[2])
    checkpoint=folder/f'best_{mode}.pt';assert sha(checkpoint)==setting['checkpoint_sha256']
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert saved['epoch']==setting['epoch'] and saved['margin']==setting['margin']
    for suffix in ['final','no_refine','overhead']:
     r=read(folder/f'{mode}_{suffix}.json');assert [v['filename'] for v in r['clips']]==[v['filename'] for v in parts['validation']]
     if mode=='constrained' and suffix=='final':assert feasible(r['summary'])
     assert r['summary']['invalid_requests']==0
     for clip in r['clips']:
      base,delay,_=reconstruct(clip,labels[clip['filename']],timing)
      assert abs(clip['v4_return']-(base-c*delay))<1e-8
      assert len(clip['requests'])<=1 and len(clip['action_sequence'])==len(clip['delays_ms'])
      assert (np.diff(clip['finalization_ms'])>=0).all()
      if suffix=='no_refine':assert not clip['requests'] and 2 not in clip['action_sequence']
      audited_clips+=1
     assert abs(r['summary']['mean_reward']-np.mean([clip['v4_return'] for clip in r['clips']]))<1e-8
    selections[f'{tag(c)}/{seed}/{mode}']={'epoch':best[1],'margin':best[2],'status':'pass'}
   if c==.02:
    new=torch.load(folder/'best_constrained.pt',map_location='cpu',weights_only=False)
    old=torch.load(V3/str(seed)/'best.pt',map_location='cpu',weights_only=False)
    difference=max(float((new['model'][k]-v).abs().max()) for k,v in old['model'].items())
    reference.append({'seed':seed,'v3_epoch':old['epoch'],'v4_epoch':new['epoch'],
     'v3_margin':old['margin'],'v4_margin':new['margin'],'max_abs_weight_difference':difference,
     'bitwise_identical_weights':all(torch.equal(new['model'][k],v) for k,v in old['model'].items())})
 preserve()
 write_json(OUT/'acceptance_audit.json',{'status':'pass','recalculated_legal_targets_checked':target_count,
  'complete_recording_outcomes_checked':audited_clips,'pair_statistics':pair_stats,
  'selections':selections,'original_coefficient_reproduction':reference,
  'internal_test_evaluated':False,'public_evaluation_evaluated':False})
 print('V4 audit passed:',target_count,'targets;',audited_clips,'recording outcomes;',reference)

if __name__=='__main__':main()
