import gzip
import json
import time
from collections import Counter
import numpy as np
from .core import *
from learned_controller_v2.tables import load_table
from learned_controller_v2.checks import same_outcome

def generate_one(runtime,record,partition,verify=False):
 start=time.monotonic();arrays,table=load_table(partition,record)
 backbone=Backbone();follow=continuation(backbone);features=Features();rows=[];outcomes=[];counts=Counter()
 lookup={r['candidate_frame']:r for r in table['outcomes']}
 with runtime.clip(record) as clip:
  env=Environment(clip,runtime.labels[record['filename']],runtime.timing,DEADLINE,RHO)
  snaps=[];actions=[]
  while not env.done:
   i=env.frame;s=snapshot(env,actions)
   assert env.history_id()==int(arrays['history'][i])
   assert np.array_equal(env.observation(),arrays['state'][i])
   snaps.append(s);a=follow(env);env.step(a);actions.append(a)
  same_outcome(finish(env,record,actions),table['baseline'])
  def add(s,kind,known=None):
   env.restore(s);state=features(env);mask=env.mask();history=env.history_id();base=follow(env)
   result=[None,None,None];reuse=np.zeros(3,bool)
   for a in np.flatnonzero(mask):
    if known and int(a) in known:
     result[a]=known[int(a)];reuse[a]=True;counts['reused_outcomes']+=1
     if verify and (s['frame']==0 or s['frame']==len(arrays['frame'])-1):
      same_outcome(complete_branch(env,record,s,int(a),follow),result[a])
    else:
     result[a]=complete_branch(env,record,s,int(a),follow);counts['new_outcomes']+=1
   rows.append({'state':state,'mask':mask,'returns':[0. if r is None else r['return_value'] for r in result],
     'frame':s['frame'],'history':history,'kind':kind,'refined':s['refined'],'reuse':reuse,
     'before_ms':s['now'],'budget':9000-s['bytes'],'base_action':base})
   outcomes.append(result)
  for i,s in enumerate(snaps):
   known={int(arrays['base_action'][i]):table['baseline']}
   if i in lookup:known[2]=lookup[i]
   add(s,0,known)
  # Uniform request positions avoid selecting histories using labels/benefits.
  candidates=arrays['candidate_frame'];positions=sorted({int(candidates[int(q*(len(candidates)-1))]) for q in (.25,.75)}) if len(candidates) else []
  seen=set()
  for request in positions:
   env.restore(snaps[request]);actions=list(snaps[request]['_sequence']);env.step(2);actions.append(2)
   post=[]
   while not env.done:
    if env.frame%10==0 or env.frame==request+1 or env.frame==env.total-1:
     post.append(snapshot(env,actions))
    a=follow(env);env.step(a);actions.append(a)
   same_outcome(finish(env,record,actions),lookup[request])
   for s in post:
    env.restore(s);identity=env.history_id()
    if identity in seen:continue
    seen.add(identity);assert not env.mask()[2]
    add(s,1,{follow(env):lookup[request]})
 out={}
 for k in rows[0]:
  dtype=np.float32 if k=='state' else bool if k in ('mask','reuse') else np.uint64 if k=='history' else np.float64 if k in ('returns','before_ms') else np.int32
  out[k]=np.asarray([r[k] for r in rows],dtype=dtype)
 assert np.isfinite(out['state']).all() and out['state'].shape[1]==190
 return out,{'record':record,'outcomes':outcomes,'counts':dict(counts),'seconds':time.monotonic()-start,
    'post_request_positions':positions,'states':len(rows),'post_states':int((out['kind']==1).sum())}

def generate(runtime,records,partition,verify=False):
 allowed={r['filename'] for r in partitions()[partition]};folder=OUT/'targets'/partition;folder.mkdir(parents=True,exist_ok=True)
 stats=Counter()
 for i,r in enumerate(records):
  assert r['filename'] in allowed
  path=folder/(r['filename']+'.npz');meta=path.with_suffix('.json.gz')
  if not(path.exists() and meta.exists()):
   data,info=generate_one(runtime,r,partition,verify)
   temp=path.with_suffix('.tmp.npz');np.savez_compressed(temp,**data);temp.replace(path)
   info.update(npz_sha256=sha(path),protocol_sha256=sha(OUT/'protocol.json'))
   temp=meta.with_suffix('.tmp')
   with gzip.open(temp,'wt') as f:json.dump(info,f,allow_nan=False)
   temp.replace(meta)
  with gzip.open(meta,'rt') as f:info=json.load(f)
  assert info['npz_sha256']==sha(path) and info['protocol_sha256']==sha(OUT/'protocol.json')
  stats.update(info['counts']);stats['states']+=info['states'];stats['post_states']+=info['post_states']
  if (i+1)%5==0 or i+1==len(records):log(f'{partition} targets {i+1}/{len(records)}, {stats["states"]} states')
 return dict(stats)

def load_buffer(records,partition):
 pieces=[]
 for r in records:
  with np.load(OUT/'targets'/partition/(r['filename']+'.npz')) as z:pieces.append({k:z[k] for k in z.files})
 return {k:np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
