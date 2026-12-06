from .common import *
from .data import lookup,choices_for,scores_for,useful
from learned_controller_v2.tables import load_table
from learned_controller_v2.checks import same_outcome

def cached(path,fn):
 if path.exists():return read(path)
 r=fn();write_json(path,r);return r

def verify(actual,expected,items,full=True):
 assert [x['filename'] for x in actual['clips']]==[x['record']['filename'] for x in items]
 for a,d,j in zip(actual['clips'],items,expected['choices']):
  if full:
   _,table=load_table('validation',d['record']);reference=table['baseline'] if j==0 else table['outcomes'][j-1]
   same_outcome(a,reference)
  assert a['pcm_bytes']==d['wire'][j] and np.allclose(a['delays_ms'],d['delay'][j],rtol=0,atol=1e-8)
  for name,key in [('timely_boundary','timely'),('boundary','ordinary')]:
   assert [a['metrics'][name][k] for k in ['tp','fp','fn']]==d[key][j].tolist()
 for key in ['timely_boundary','boundary','mean_frame_delay_ms','p95_frame_delay_ms','pcm_bytes','late_frames','invalid_requests']:
  assert actual['summary'][key]==expected['summary'][key],key

def score_comparator(items,kind,seed=None):
 if kind=='uncertainty':return [np.abs(d['state'][:,20:30]).min(1).astype(float) for d in items]
 return [np.array([random_uniform(seed,d['record']['filename'],int(f)) for f in d['frame']]) for d in items]

def traffic_threshold(items,scores,target):
 # Sweep all score breakpoints, including changes of first position within
 # a recording. Only traffic determines the match; no metric or label is read.
 events=sorted((float(s),i,j+1) for i,x in enumerate(scores) for j,s in enumerate(x))
 selected=[0]*len(items);wire=0.;best=((abs(target),0.,0.),None,list(selected));k=0
 while k<len(events):
  value=events[k][0]
  while k<len(events) and events[k][0]==value:
   _,i,j=events[k];old=selected[i]
   if old==0 or j<old:wire+=items[i]['wire'][j]-items[i]['wire'][old];selected[i]=j
   k+=1
  threshold=float(np.nextafter(value,np.inf));key=(abs(wire-target),wire,threshold)
  if key<best[0]:best=(key,threshold,list(selected))
 assert choices_for(scores,best[1],less=True)==best[2]
 return best[1],best[2]

def run_selected(pool,items,variant,seed,folder,model,saved,mode):
 threshold=saved['threshold'];backbone=Backbone();records=[d['record'] for d in items]
 policy=Policy(backbone,model,threshold);expected=lookup(items,choices_for(scores_for(model,items),threshold))
 result=cached(folder/f'{mode}_direct.json',lambda:replay(pool,records,policy))
 verify(result,expected,items)
 masked=cached(folder/f'{mode}_no_refine.json',lambda:replay(pool,records,Policy(backbone,model,threshold,allow_refine=False)))
 verify(masked,lookup(items,[0]*len(items)),items)
 overhead=result['summary']['controller_p95_ms']
 timed=cached(folder/f'{mode}_overhead.json',lambda:replay(pool,records,policy,overhead))
 diagnostics=useful(items,expected['choices']);write_json(folder/f'{mode}_useful_requests.json',diagnostics)
 comparators={};target=result['summary']['pcm_bytes']
 jobs=[('uncertainty',None)]+[('random',s) for s in CONFIG['random_seeds']]
 for kind,rs in jobs:
  scores=score_comparator(items,kind,rs);t,js=traffic_threshold(items,scores,target);expected_other=lookup(items,js)
  name=kind if rs is None else f'random-{rs}'
  other=cached(folder/f'{mode}_matched_{name}.json',lambda kind=kind,t=t,rs=rs:replay(pool,records,Policy(backbone,threshold=t,kind=kind,seed=rs)))
  verify(other,expected_other,items,full=False)
  comparators[name]={'threshold':t,'seed':rs,'summary':other['summary'],'useful':useful(items,js),
   'absolute_wire_difference':abs(other['summary']['pcm_bytes']-target),'paired_v5_minus_comparator':paired_bootstrap(other,result)}
 ref=references()
 return {**result['summary'],'variant':variant,'seed':seed,'mode':mode,'epoch':saved['epoch'],'threshold':threshold,
  'checkpoint_sha256':sha(folder/f'best_{mode}.pt'),'useful':diagnostics,'no_refine':masked['summary'],
  'paired_vs_no_refine':paired_bootstrap(masked,result),'overhead':timed['summary'],'charged_controller_ms':overhead,
  'matched_comparators':comparators,**{'paired_vs_'+k:paired_bootstrap(ref[k],result) for k in ['V1','guarded','V2-B-190']}}

def verify_threshold_grid(pool,items,model,folder,epoch):
 path=folder/f'epoch{epoch}_threshold_replay_checks.json'
 if path.exists():return
 scores=scores_for(model,items);backbone=Backbone();rows=[];seen={}
 for t in CONFIG['thresholds']:
  expected=lookup(items,choices_for(scores,t));identity=tuple(expected['choices'])
  if identity in seen:actual=seen[identity]
  else:
   actual=replay(pool,[d['record'] for d in items],Policy(backbone,model,t));verify(actual,expected,items,full=False);seen[identity]=actual
  rows.append({'threshold':t,'summary':actual['summary'],'lookup_equals_actual':True})
 write_json(path,{'status':'pass','recordings':len(items),'grid':rows,'distinct_trajectories':len(seen)})
