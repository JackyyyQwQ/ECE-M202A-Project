from .common import *
from .features import groups,raw_part,normalize
from learned_controller_v1.data import CACHE

def prepare():
 setup()
 if (OUT/'data_complete.json').exists():return
 train=load_outcomes('train');totals=np.sum([d['timely'][0] for d in train],axis=0).astype(np.int64)
 denom=int(2*totals[0]+totals[1]+totals[2]);base=f1(totals)
 reference={'counts':totals.tolist(),'timely_f1':base,'source':'training-only never-refine V1 backbone',
  'median_request_bytes':float(np.median(np.concatenate([d['wire'][1:] for d in train])))}
 write_json(OUT/'label_reference.json',reference)
 stats={};sums={};squares={};counts={}
 for kind in ['past','next','temporal']:
  width=sum(w+1 for w in groups(kind));sums[kind]=np.zeros(width);squares[kind]=np.zeros(width);counts[kind]=np.zeros(width)
 for part,records in partitions().items():
  folder=OUT/'raw'/part;folder.mkdir(parents=True,exist_ok=True)
  items=train if part=='train' else load_outcomes(part);available={k:np.zeros(len(groups(k)),dtype=np.int64) for k in sums}
  positives=0;nstate=0;prefixes=0
  for ri,(r,d) in enumerate(zip(records,items)):
   v2path=V2/'tables'/part/(r['filename']+'.npz')
   with np.load(v2path) as z:arr=z['prefix'][d['frame'],0];state61=z['state'][d['frame']];hist=z['history'][d['frame']];clock=z['before_ms'][d['frame']]
   with (CACHE/(r['filename']+'.pkl')).open('rb') as f:cache=pickle.load(f)
   assert cache['meta']['audio_sha256']==r['sha256']
   raw={k:[] for k in sums}
   for i,(frame,a) in enumerate(zip(d['frame'],arr)):
    frame,a=int(frame),int(a)
    def compact(j):
     assert 0<=j<a*5
     batch,index=divmod(j,5);return cache['batches'][batch][index]
    def prediction(prefix):
     assert 1<=prefix<=a and (prefix,-1) in cache['predictions']
     return cache['predictions'][(prefix,-1)]
    assert np.array_equal(state61[i,:10],prediction(a)[frame])
    for kind in raw:raw[kind].append(raw_part(frame,a,compact,prediction,kind))
   raw={k:np.asarray(v,np.float32) for k,v in raw.items()}
   delta=(d['timely'][1:]-d['timely'][0]).astype(np.int64)
   numerator=2*delta[:,0]*denom-2*int(totals[0])*(2*delta[:,0]+delta[:,1]+delta[:,2])
   y=(numerator>0).astype(np.float32)
   gain=np.array([f1(totals+x)-base for x in delta]);assert np.array_equal(gain>1e-12,y.astype(bool))
   path=folder/(r['filename']+'.npz')
   np.savez_compressed(path,**raw,label=y,delta=delta,marginal_f1=gain,frame=d['frame'],arrived=arr,history=hist,before_ms=clock)
   write_json(path.with_suffix('.json'),{'record':r,'v2_arrays_sha256':sha(v2path),
    'v5_data_sha256':sha(V5/'data'/part/(r['filename']+'.npz')),'npz_sha256':sha(path),'label_reference_sha256':sha(OUT/'label_reference.json')})
   for kind,values in raw.items():
    offset=0
    for gi,w in enumerate(groups(kind)):
     valid=values[:,offset+w]>0;available[kind][gi]+=int(valid.sum())
     if part=='train':
      v=values[valid,offset:offset+w].astype(np.float64)
      sums[kind][offset:offset+w]+=v.sum(0);squares[kind][offset:offset+w]+=(v*v).sum(0);counts[kind][offset:offset+w]+=len(v)
     offset+=w+1
   nstate+=len(y);positives+=int(y.sum());prefixes+=len({int(a) for a in arr})
   if (ri+1)%100==0:log(f'causal features {part} {ri+1}/{len(records)}')
  stats[part]={'recordings':len(records),'candidates':nstate,'positives':positives,'positive_fraction':positives/nstate,
   'availability_counts':{k:v.tolist() for k,v in available.items()},'saved_decision_prefixes':prefixes}
 (OUT/'scalers').mkdir(exist_ok=True)
 for kind in sums:
  mean=np.divide(sums[kind],counts[kind],out=np.zeros_like(sums[kind]),where=counts[kind]>0)
  variance=np.divide(squares[kind],counts[kind],out=np.zeros_like(sums[kind]),where=counts[kind]>0)-mean**2
  std=np.maximum(np.sqrt(np.maximum(variance,0)),1e-6);offset=0
  for w in groups(kind):mean[offset+w]=0;std[offset+w]=1;offset+=w+1
  np.savez(OUT/'scalers'/f'{kind}.npz',mean=mean.astype(np.float32),std=std.astype(np.float32),counts=counts[kind])
 write_json(OUT/'data_complete.json',{'status':'pass','partitions':stats,'new_inference_calls':0,'new_refinement_outcomes':0,
  'scalers':{k:sha(OUT/'scalers'/f'{k}.npz') for k in sums},'available_prefixes':'all requested already-observed unrefined prefix outputs found'})

def load_features(part,variant,records=None):
 records=partitions()[part] if records is None else records;items=load_outcomes(part,records)
 scalers={}
 for k,_ in specs(variant):
  with np.load(OUT/'scalers'/f'{k}.npz') as z:scalers[k]={a:z[a] for a in z.files}
 x=[];labels=[];gains=[]
 for d in items:
  with np.load(OUT/'raw'/part/(d['record']['filename']+'.npz')) as z:
   parts=[d['state']]
   for k,n in specs(variant):
    v=normalize(z[k],k,scalers[k]);parts.append(v[:,:n*129] if k in ('past','next') else v)
   x.append(np.concatenate(parts,axis=1).astype(np.float32));labels.append(z['label']);gains.append(z['marginal_f1'])
 return items,x,labels,gains
