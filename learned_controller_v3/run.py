import argparse
import subprocess
import sys
import os
import time
import gzip
from .core import *
from .data import generate
from .checks import run as checks
from .train import fit
from .diagnostics import on_policy
from learned_controller_v1.evaluate import paired_bootstrap

def cached(path,fn):
 if path.exists():return read(path)
 result=fn();write_json(path,result);return result

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['all','worker','pilot'],default='all')
 parser.add_argument('--worker',type=int,default=0);parser.add_argument('--workers',type=int,default=4)
 args=parser.parse_args();parts=partitions()
 if args.stage=='worker':
  rt=FrozenRuntime();stats={}
  for part in parts:stats[part]=generate(rt,parts[part][args.worker::args.workers],part)
  write_json(OUT/f'generation/worker{args.worker}_complete.json',stats);return
 setup();sources={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'learned_controller_v3').glob('*.py')}
 if (OUT/'source_hashes.json').exists():assert read(OUT/'source_hashes.json')==sources
 else:write_json(OUT/'source_hashes.json',sources)
 rt=FrozenRuntime()
 if not (OUT/'smoke_passed.json').exists():
  for part,n in [('train',12),('validation',4)]:generate(rt,parts[part][:n],part,verify=True)
  checks(rt,parts['train'][:12]);pool=Pool(rt,parts['validation'][:4])
  fit(pool,parts['train'][:12],parts['validation'][:4],2026,OUT/'smoke',epochs=2);pool.flush()
  write_json(OUT/'smoke_passed.json',{'status':'pass','epochs':2})
 if args.stage=='pilot':return
 folder=OUT/'generation';folder.mkdir(exist_ok=True);procs=[];handles=[]
 for i in range(args.workers):
  handle=(folder/f'worker{i}.log').open('a');handles.append(handle)
  procs.append(subprocess.Popen([sys.executable,'-u','-m','learned_controller_v3.run','--stage','worker',
   '--worker',str(i),'--workers',str(args.workers)],stdout=handle,stderr=subprocess.STDOUT,
   env=dict(os.environ,OMP_NUM_THREADS='1',TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1')))
 last=0
 while any(p.poll() is None for p in procs):
  if time.monotonic()-last>30:
   log('generation '+str({p:len(list((OUT/'targets'/p).glob('*.json.gz'))) for p in parts}));last=time.monotonic()
  time.sleep(2)
 for h in handles:h.close()
 assert all(p.returncode==0 for p in procs),'inspect worker logs'
 pool=Pool(rt,parts['validation']);results={
  'V1':read(V2/'validation_original_v1.json'),
  'REPORT':read(V2/'validation_matched_report.json'),
  'guarded':read(V2/'validation_matched_guarded-no-pcm.json'),
  'V2-A-61':read(V2/'A/2026/validation_direct.json'),
  'V2-B-61':read(V2/'B/2026/validation_direct.json'),
  'V2-A-190':read(V2/'ablations/input190/A/2026/validation_direct.json'),
  'V2-B-190':read(V2/'ablations/input190/B/2026/validation_direct.json')}
 selected={}
 for seed in CONFIG['seeds']:
  folder=OUT/str(seed);fit(pool,parts['train'],parts['validation'],seed,folder)
  policy,saved=load_policy(folder)
  result=cached(folder/'validation_final.json',lambda:replay(pool,parts['validation'],policy))
  # Full rollout, not V2 lookup, is required for unified policies.
  old=read(folder/'best_validation.json')
  from learned_controller_v2.checks import same_outcome
  for a,b in zip(result['clips'],old['clips']):same_outcome(a,b)
  overhead=result['summary']['controller_p95_ms']
  results[f'V3-{seed}']=result
  results[f'V3-{seed}-overhead']=cached(folder/'validation_overhead.json',lambda:replay(pool,parts['validation'],policy,overhead))
  masked=Policy(policy.model,policy.margin,allow_refine=False)
  results[f'V3-{seed}-no-refine']=cached(folder/'validation_no_refine.json',lambda:replay(pool,parts['validation'],masked))
  if not (folder/'on_policy_diagnostic.json').exists():
   diag=on_policy(pool,parts['validation'],policy)
   with gzip.open(folder/'diagnostic_outcomes.json.gz','wt') as f:json.dump(diag.pop('outcomes'),f,allow_nan=False)
   write_json(folder/'on_policy_diagnostic.json',diag)
  selected[str(seed)]={'epoch':saved['epoch'],'margin':saved['margin'],'checkpoint_sha256':sha(folder/'best.pt'),
   'overhead_ms':overhead,'primary':seed==2026}
 pool.flush()
 comparisons={}
 for name,r in results.items():
  comparisons[name]={**r['summary'],'mean_reward':float(np.mean([c['return_value'] for c in r['clips']])),
   'requests':sum(len(c['requests']) for c in r['clips']),
   **{'paired_vs_'+ref:paired_bootstrap(results[ref],r) for ref in ['V1','REPORT','guarded','V2-B-190']}}
  if name.startswith('V3-') and name.count('-')==1:
   comparisons[name]['paired_vs_own_no_refine']=paired_bootstrap(results[name+'-no-refine'],r)
 write_json(OUT/'comparison.json',comparisons);write_json(OUT/'selected_settings.json',selected)
 primary=comparisons['V3-2026'];reference=comparisons['V1']
 gate=(primary['timely_boundary']['micro_f1']-reference['timely_boundary']['micro_f1']>=.005
       and primary['paired_vs_V1']['timely_boundary']['low']>0 and primary['mean_reward']>=reference['mean_reward'])
 write_json(OUT/'iteration_assessment.json',{'promising_gate':gate,'criterion':CONFIG['iteration_consideration'],
  'decision':'consider separately after inspecting seed stability; no automatic repeated validation tuning'})
 audit_preservation();write_json(OUT/'complete.json',{'status':'pass','seeds':CONFIG['seeds'],'validation_recordings':137,'test_evaluated':False})
 log('V3 initial experiment complete')

if __name__=='__main__':main()
