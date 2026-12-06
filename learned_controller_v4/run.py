import argparse,subprocess,sys,os
from .common import *
from .data import prepare,refresh_statistics
from .train import fit,load_policy
from .checks import checks
from learned_controller_v2.checks import same_outcome
from learned_controller_v1.evaluate import paired_bootstrap

def cached(path,fn):
 if path.exists():return read(path)
 r=fn();write_json(path,r);return r

def worker(c):
 parts=partitions();rt=FrozenRuntime();pool=Pool(rt,parts['validation'])
 for seed in CONFIG['seeds']:
  folder=OUT/tag(c)/str(seed);fit(pool,parts['train'],parts['validation'],c,seed,folder)
  selected={};duplicates={}
  for mode in ['constrained','unconstrained']:
   policy,saved=load_policy(folder,mode);key=(saved['epoch'],saved['margin'])
   if key in duplicates:
    previous=duplicates[key]
    for suffix in ['final','no_refine','overhead']:
     write_json(folder/f'{mode}_{suffix}.json',read(folder/f'{previous}_{suffix}.json'))
   else:
    r=cached(folder/f'{mode}_final.json',lambda:rescore(replay(pool,parts['validation'],policy),c))
    expected=read(folder/f'best_{mode}_validation.json')
    for a,b in zip(r['clips'],expected['clips']):same_outcome(a,b)
    cached(folder/f'{mode}_no_refine.json',lambda:rescore(replay(pool,parts['validation'],Policy(policy.model,policy.margin,False)),c))
    overhead=r['summary']['controller_p95_ms']
    cached(folder/f'{mode}_overhead.json',lambda:rescore(replay(pool,parts['validation'],policy,overhead),c))
    duplicates[key]=mode
   selected[mode]={'epoch':saved['epoch'],'margin':saved['margin'],'checkpoint_sha256':sha(folder/f'best_{mode}.pt')}
  write_json(folder/'selected.json',selected)
 pool.flush();write_json(OUT/tag(c)/'worker_complete.json',{'status':'pass','coefficient':c})

def combine():
 refs=references();rows={};selected={};groups={}
 for c in COEFFICIENTS:
  summaries=[]
  for seed in CONFIG['seeds']:
   folder=OUT/tag(c)/str(seed);selected[f'{tag(c)}/{seed}']=read(folder/'selected.json')
   for mode in ['constrained','unconstrained']:
    r=read(folder/f'{mode}_final.json');nr=read(folder/f'{mode}_no_refine.json');oh=read(folder/f'{mode}_overhead.json')
    row={**r['summary'],'coefficient':c,'seed':seed,'mode':mode,
     'selected':selected[f'{tag(c)}/{seed}'][mode],
     'no_refine':nr['summary'],'overhead':oh['summary'],'charged_controller_ms':oh['charged_controller_ms'],
     'paired_vs_no_refine':paired_bootstrap(nr,r)}
    for ref in ['REPORT','V1','guarded','V2-B-190',f'V3-{seed}']:row['paired_vs_'+ref]=paired_bootstrap(refs[ref],r)
    rows[f'{tag(c)}/{seed}/{mode}']=row
    if mode=='constrained':summaries.append(row)
  groups[tag(c)]={k:{'mean':float(np.mean(v)),'std':float(np.std(v,ddof=1)),'values':v} for k,v in {
   'timely_f1':[x['timely_boundary']['micro_f1'] for x in summaries],
   'mean_delay_ms':[x['mean_frame_delay_ms'] for x in summaries],
   'p95_delay_ms':[x['p95_frame_delay_ms'] for x in summaries],
   'pcm_bytes':[x['pcm_bytes'] for x in summaries],
   'refine_f1_gain':[x['paired_vs_no_refine']['timely_boundary']['point'] for x in summaries]}.items()}
 reference={k:{**v['summary'],'rewards':{tag(c):rescore(v,c)['summary']['mean_reward'] for c in COEFFICIENTS}} for k,v in refs.items()}
 write_json(OUT/'comparison.json',{'baselines':reference,'controllers':rows,'coefficient_summary':groups,
  'highest_mean_constrained_f1_coefficient':max(groups,key=lambda k:groups[k]['timely_f1']['mean'])})
 preserve();write_json(OUT/'complete.json',{'status':'pass','configurations':12,'seeds':CONFIG['seeds'],
  'coefficients':COEFFICIENTS,'validation_recordings':137,'internal_test_evaluated':False,'public_evaluation_evaluated':False})

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=['all','prepare','pilot','worker','combine'],default='all')
 p.add_argument('--coefficient',type=float,choices=COEFFICIENTS,default=.005);a=p.parse_args()
 if a.stage=='worker':worker(a.coefficient);return
 setup();prepare();refresh_statistics()
 if a.stage=='prepare':return
 if a.stage=='combine':combine();return
 sources={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'learned_controller_v4').glob('*.py')}
 if (OUT/'source_hashes.json').exists():assert read(OUT/'source_hashes.json')==sources
 else:write_json(OUT/'source_hashes.json',sources)
 if not (OUT/'smoke_passed.json').exists():
  parts=partitions();rt=FrozenRuntime();pool=Pool(rt,parts['validation'][:4]);checks(pool)
  fit(pool,parts['train'][:12],parts['validation'][:4],.005,2026,OUT/'smoke',epochs=2);pool.flush()
  write_json(OUT/'smoke_passed.json',{'status':'pass','coefficient':.005,'epochs':2,'training_recordings':12,'validation_recordings':4})
 if a.stage=='pilot':return
 procs=[];handles=[]
 for c in COEFFICIENTS:
  handle=(OUT/f'worker_{tag(c)}.log').open('a');handles.append(handle)
  procs.append(subprocess.Popen([sys.executable,'-u','-m','learned_controller_v4.run','--stage','worker','--coefficient',str(c)],
   stdout=handle,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='1',TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1')))
 while any(p.poll() is None for p in procs):time.sleep(2)
 for h in handles:h.close()
 assert all(p.returncode==0 for p in procs),'inspect worker logs'
 combine();log('V4 experiment complete')

if __name__=='__main__':main()
