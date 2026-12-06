from .common import *
from learned_controller_v2.tables import load_table
from score_usb_traces import summarize

def prepare():
 setup();totals={}
 for part,records in partitions().items():
  folder=OUT/'data'/part;folder.mkdir(parents=True,exist_ok=True);candidates=0
  for i,r in enumerate(records):
   path=folder/(r['filename']+'.npz')
   if path.exists():
    with np.load(path) as z:candidates+=len(z['state'])
    continue
   arrays,table=load_table(part,r)
   original=V2/'tables'/part/(r['filename']+'.npz')
   feature=V2/'ablations/input190/features'/part/(r['filename']+'.npz')
   with np.load(feature) as z:
    assert np.array_equal(z['frame'],arrays['frame'])
    state=np.column_stack((arrays['state'],z['appended'])).astype(np.float32)
   v3=ROOT/'output/controller_v3/targets'/part/(r['filename']+'.npz')
   with np.load(v3) as z:
    b=z['kind']==0
    assert np.array_equal(z['frame'][b],arrays['frame']) and np.array_equal(state,z['state'][b])
   frames=arrays['candidate_frame'];assert np.array_equal(frames,np.flatnonzero(arrays['mask'][:,2]))
   outcomes=[table['baseline']]+table['outcomes']
   assert len(outcomes)==len(frames)+1 and all(x['candidate_frame']==int(f) for x,f in zip(outcomes[1:],frames))
   payload={'state':state[frames],'frame':frames,
    'timely':np.array([[x['metrics']['timely_boundary'][k] for k in ['tp','fp','fn']] for x in outcomes],dtype=np.float64),
    'ordinary':np.array([[x['metrics']['boundary'][k] for k in ['tp','fp','fn']] for x in outcomes],dtype=np.float64),
    'wire':np.array([x['pcm_bytes'] for x in outcomes],dtype=np.float64),
    'delay':np.array([x['delays_ms'] for x in outcomes],dtype=np.float64),
    'delay_units':np.array([x['extra_delay_sum_ms']/320 for x in outcomes]),
    'boundary_return':np.array([x['boundary_return'] for x in outcomes]),
    'actions':np.array([[x['actions'].get(k,0) for k in ['REPORT','LOOKAHEAD','REFINE','REPLACED_FEATURES']] for x in outcomes],dtype=np.int32)}
   assert np.all(payload['wire']<=9000) and payload['wire'][0]==0
   np.savez_compressed(path,**payload)
   write_json(path.with_suffix('.json'),{'record':r,'source_arrays_sha256':sha(original),
    'source_outcomes_sha256':sha(original.with_suffix('.json.gz')),'feature_sha256':sha(feature),
    'v3_sha256':sha(v3),'npz_sha256':sha(path),'protocol_sha256':sha(OUT/'protocol.json')})
   candidates+=len(frames)
   if (i+1)%50==0:log(f'compact outcomes {part} {i+1}/{len(records)}')
  totals[part]={'recordings':len(records),'candidates':candidates}
 write_json(OUT/'data_complete.json',{'status':'pass','partitions':totals,'new_inference_trajectories':0})

def load(part,records=None):
 records=partitions()[part] if records is None else records;result=[]
 for r in records:
  p=OUT/'data'/part/(r['filename']+'.npz')
  with np.load(p) as z:data={k:z[k] for k in z.files}
  result.append({'record':r,**data})
 return result

def lookup(items,choices):
 clips=[]
 for d,j in zip(items,choices):
  assert 0<=j<len(d['wire']);r=d['record']
  metrics={k:summarize(dict(zip(('tp','fp','fn'),map(int,d[v][j]))),[]) for k,v in [('timely_boundary','timely'),('boundary','ordinary')]}
  clips.append({'filename':r['filename'],'source_id':r['source_id'],'metrics':metrics,
   'delays_ms':d['delay'][j].tolist(),'actions':dict(zip(('REPORT','LOOKAHEAD','REFINE','REPLACED_FEATURES'),map(int,d['actions'][j]))),
   'pcm_bytes':int(d['wire'][j]),'pcm_wire_bytes':int(d['wire'][j]),'invalid_requests':0,'controller_ms':[],
   'boundary_matches_lost_to_deadline':int(d['ordinary'][j,0]-d['timely'][j,0])})
 return {'summary':aggregate(clips,DEADLINE),'clips':clips,'choices':list(map(int,choices))}

def choices_for(scores,threshold,less=False):
 choices=[]
 for s in scores:
  eligible=[] if threshold is None else np.flatnonzero(s<threshold if less else s>threshold)
  choices.append(int(eligible[0])+1 if len(eligible) else 0)
 return choices

@torch.inference_mode()
def scores_for(model,items):
 sizes=[len(d['state']) for d in items];x=torch.from_numpy(np.concatenate([d['state'] for d in items]))
 p=model(x).double().numpy();return np.split(p,np.cumsum(sizes)[:-1])

def batch(items):
 n=max([len(d['state']) for d in items]+[0]);N=len(items)
 x=np.zeros((N,n,190),np.float32);mask=np.zeros((N,n),bool);target=np.zeros((N,n+1,4),np.float64)
 for i,d in enumerate(items):
  k=len(d['state']);x[i,:k]=d['state'];mask[i,:k]=True
  target[i,:k+1,:3]=d['timely'];target[i,:k+1,3]=d['wire']
 return torch.from_numpy(x),torch.from_numpy(mask),torch.from_numpy(target)

def expected(model,b):
 x,mask,target=b;p=selection_probabilities(model.logits(x),mask)
 return (p[:,:,None]*target).sum((0,1)),p

def useful(items,choices):
 counts=sum(d['timely'][j] for d,j in zip(items,choices));base=sum(d['timely'][0] for d in items)
 requests=[]
 for d,j in zip(items,choices):
  if j:
   marginal=f1(counts)-f1(counts-d['timely'][j]+d['timely'][0])
   net=(d['boundary_return'][j]-d['boundary_return'][0]-.005*(d['delay_units'][j]-d['delay_units'][0])-.05*d['wire'][j]/9000)
   requests.append({'filename':d['record']['filename'],'frame':int(d['frame'][j-1]),'marginal_pooled_f1':marginal,'anchor_net_gain':float(net)})
 return {'requests':len(requests),'useful_requests':int(sum(x['marginal_pooled_f1']>1e-12 for x in requests)),
  'useful_request_precision':sum(x['marginal_pooled_f1']>1e-12 for x in requests)/len(requests) if requests else None,
  'positive_anchor_reward_requests':int(sum(x['anchor_net_gain']>1e-10 for x in requests)),
  'full_vs_no_refine_f1':f1(counts)-f1(base),'per_request':requests}
