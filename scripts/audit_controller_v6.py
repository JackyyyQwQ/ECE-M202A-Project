"""Audit training-only normalization, labels, selected policies and preservation."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from learned_controller_v6.common import *
from learned_controller_v6.features import groups,RichFeatures
from learned_controller_v6.data import load_features
from learned_controller_v6.train import load_model
from learned_controller_v1.core import Environment

def main():
 complete=read(OUT/'classifier_complete.json');variants=complete['variants'];parts=partitions()
 assert set(p.name for p in (OUT/'raw').iterdir())=={'train','validation'}
 assert not {r['source_id'] for r in parts['train']}&{r['source_id'] for r in parts['validation']}
 for p,h in read(OUT/'source_hashes.json').items():assert sha(ROOT/p)==h,p
 protocol=read(OUT/'protocol.json');assert sha(CHECKPOINT)==protocol['backbone_sha256'] and sha(SCALER)==protocol['base_scaler_sha256']
 assert sha(ROOT/'output/controller_v1/splits.json')==protocol['split_sha256']
 train=load_outcomes('train');ref=np.sum([d['timely'][0] for d in train],axis=0).astype(np.int64)
 assert ref.tolist()==read(OUT/'label_reference.json')['counts'];D=int(2*ref[0]+ref[1]+ref[2]);cases=0;mask_counts={}
 sums={k:np.zeros(sum(w+1 for w in groups(k))) for k in ['past','next','temporal']}
 squares={k:np.zeros_like(v) for k,v in sums.items()};counts={k:np.zeros_like(v) for k,v in sums.items()}
 for part,records in parts.items():
  items=train if part=='train' else load_outcomes(part)
  for r,d in zip(records,items):
   path=OUT/'raw'/part/(r['filename']+'.npz');meta=read(path.with_suffix('.json'))
   assert sha(path)==meta['npz_sha256'] and meta['record']==r
   v2=V2/'tables'/part/(r['filename']+'.npz');assert sha(v2)==meta['v2_arrays_sha256']
   assert sha(V5/'data'/part/(r['filename']+'.npz'))==meta['v5_data_sha256']
   with np.load(path) as z:
    delta=(d['timely'][1:]-d['timely'][0]).astype(np.int64);assert np.array_equal(z['delta'],delta)
    sign=2*delta[:,0]*D-2*ref[0]*(2*delta[:,0]+delta[:,1]+delta[:,2])
    assert np.array_equal(z['label'],sign>0);cases+=len(sign)
    frame=z['frame'];arr=z['arrived']
    for kind in sums:
     raw=z[kind];offset=0
     for gi,w in enumerate(groups(kind)):
      mask=raw[:,offset+w].astype(bool)
      if kind=='past':expected=frame-(gi+1)>=0
      elif kind=='next':expected=frame+(gi+1)<arr*5
      elif gi<3:expected=(arr-(gi+1)>=1)&(frame<(arr-(gi+1))*5)
      else:
       idx=frame+CONFIG['spatial_probability_offsets'][gi-3];expected=(idx>=0)&(idx<arr*5)
      assert np.array_equal(mask,expected)
      assert (raw[~mask,offset:offset+w]==0).all()
      if part=='train':
       v=raw[mask,offset:offset+w].astype(float);sums[kind][offset:offset+w]+=v.sum(0);squares[kind][offset:offset+w]+=(v*v).sum(0);counts[kind][offset:offset+w]+=len(v)
      offset+=w+1
 for kind in sums:
  mean=np.divide(sums[kind],counts[kind],out=np.zeros_like(sums[kind]),where=counts[kind]>0)
  var=np.divide(squares[kind],counts[kind],out=np.zeros_like(sums[kind]),where=counts[kind]>0)-mean**2
  std=np.maximum(np.sqrt(np.maximum(var,0)),1e-6);offset=0
  for w in groups(kind):mean[offset+w]=0;std[offset+w]=1;offset+=w+1
  with np.load(OUT/'scalers'/f'{kind}.npz') as z:
   assert np.array_equal(z['counts'],counts[kind]);assert np.array_equal(z['mean'],mean.astype(np.float32));assert np.array_equal(z['std'],std.astype(np.float32))
 # Reconstruct exact no-refinement states, including combined inputs.
 records=parts['validation'][:4];pool=Pool(FrozenRuntime(),records);backbone=Backbone();feature_checks={}
 for variant in variants:
  items,x,_,_=load_features('validation',variant,records);features=RichFeatures(variant);count=0
  for d,xx in zip(items,x):
   with pool.clip(d['record']) as clip:
    env=Environment(clip,pool.labels[d['record']['filename']],pool.timing,DEADLINE,RHO);rows={int(f):j for j,f in enumerate(d['frame'])}
    while not env.done:
     if env.mask()[2]:assert np.array_equal(features(env),xx[rows[env.frame]]);count+=1
     env.step(backbone(env.observation(),env.mask()))
  feature_checks[variant]=count
 pool.flush();selected=0;replays=0
 for variant in variants:
  for seed in CONFIG['seeds']:
   folder=OUT/variant/str(seed);history=[json.loads(x) for x in (folder/'training.jsonl').read_text().splitlines()]
   best=max(history,key=lambda r:(r['validation']['average_precision'],-r['validation']['bce']))
   model,saved=load_model(folder);assert saved['epoch']==best['epoch']
   assert saved['config']['train_records']==parts['train'] and saved['config']['validation_records']==parts['validation']
   result=read(folder/'controller_results.json');assert result['checkpoint_sha256']==sha(folder/'best.pt')
   for rate,row in result['traffic'].items():
    assert row['lookup_equals_actual'] and row['invalid_requests']==0
    actual=read(folder/f'validation_{rate}.json')
    assert [x['filename'] for x in actual['clips']]==[r['filename'] for r in parts['validation']]
    assert all(len(x['requests'])<=1 and x['pcm_bytes']<=9000 for x in actual['clips']);replays+=1
   selected+=1
 preserve();write_json(OUT/'acceptance_audit.json',{'status':'pass','candidate_labels_masks_verified':cases,
  'training_only_scalers_recomputed':True,'exact_backbone_feature_rows':feature_checks,
  'selected_classifiers_verified':selected,'complete_validation_operating_points':replays,'test_accessed':False})
 print('V6 audit passed:',cases,'labels/masks;',selected,'selected classifiers;',replays,'causal operating points')

if __name__=='__main__':main()
