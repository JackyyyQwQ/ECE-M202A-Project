import argparse,subprocess,sys,os
from .common import *
from .data import prepare
from .train import fit
from .evaluate import evaluate
from .checks import run as checks

def summary(variant):
 rows=[read(OUT/variant/str(s)/'controller_results.json') for s in CONFIG['seeds']]
 return {'mean_ap':float(np.mean([r['prediction']['average_precision'] for r in rows])),
  'ap':[r['prediction']['average_precision'] for r in rows],
  'f1':[[r['traffic'][f'{rate:g}']['timely_boundary']['micro_f1'] for rate in CONFIG['rates']] for r in rows],
  'all_latency_feasible':all(x['latency_feasible'] for r in rows for x in r['traffic'].values())}

def passes(variant,baseline='V6-0'):
 a,b=summary(variant),summary(baseline);ad=np.array(a['ap'])-b['ap'];fd=np.array(a['f1'])-b['f1']
 conditions={'all_seed_ap_improves':bool((ad>0).all()),'mean_ap_gain_0.005':bool(ad.mean()>=.005),
  'all_seed_average_f1_improves':bool((fd.mean(1)>0).all()),'mean_f1_gain_0.002':bool(fd.mean()>=.002),
  'three_traffic_levels_improve':bool((fd.mean(0)>0).sum()>=3),'latency_feasible':a['all_latency_feasible']}
 return {'variant':variant,'pass':all(conditions.values()),'conditions':conditions,'ap_differences':ad.tolist(),
  'f1_differences':fd.tolist(),'mean_ap_gain':float(ad.mean()),'mean_f1_gain':float(fd.mean())}

def train_parallel(variants):
 processes=[];handles=[]
 for variant in variants:
  h=(OUT/f'worker_{variant}.log').open('a');handles.append(h)
  processes.append(subprocess.Popen([sys.executable,'-u','-m','learned_controller_v6.run','--stage','train','--variant',variant],stdout=h,stderr=subprocess.STDOUT,
   env=dict(os.environ,OMP_NUM_THREADS='1',TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1')))
 while any(p.poll() is None for p in processes):time.sleep(2)
 for h in handles:h.close()
 assert all(p.returncode==0 for p in processes),'Inspect worker logs; completed runs preserved.'

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=['prepare','pilot','train','independent','evaluate','finish','all'],default='all')
 p.add_argument('--variant',default='V6-0');a=p.parse_args()
 if a.stage=='train':
  for seed in CONFIG['seeds']:fit(a.variant,seed,OUT/a.variant/str(seed))
  return
 prepare()
 if a.stage=='prepare':return
 if a.stage=='pilot' or not (OUT/'smoke_passed.json').exists():
  parts=partitions();rt=FrozenRuntime();pool=Pool(rt,parts['validation'][:4]);checks(pool,parts['validation'][:4])
  for variant in INDEPENDENT:fit(variant,2026,OUT/'smoke'/variant,epochs=2,train_records=parts['train'][:12],val_records=parts['validation'][:4])
  pool.flush();write_json(OUT/'smoke_passed.json',{'status':'pass','variants':list(INDEPENDENT),'train_recordings':12,'validation_recordings':4,'epochs':2})
 if a.stage=='pilot':return
 sources={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'learned_controller_v6').glob('*.py')}
 if (OUT/'source_hashes.json').exists():assert read(OUT/'source_hashes.json')==sources
 else:write_json(OUT/'source_hashes.json',sources)
 if a.stage in ('independent','all'):train_parallel(list(INDEPENDENT))
 if a.stage=='independent':return
 pool=Pool(FrozenRuntime(),partitions()['validation'])
 for variant in INDEPENDENT:
  for seed in CONFIG['seeds']:evaluate(variant,seed,pool)
 write_json(OUT/'independent_summary.json',{v:summary(v) for v in INDEPENDENT})
 if a.stage=='evaluate':pool.flush();return
 extension=passes('V6-1');write_json(OUT/'history_extension_decision.json',extension)
 histories=['V6-1']
 if extension['pass']:
  histories+=['V6-1-w3','V6-1-w9'];train_parallel(histories[1:])
  for v in histories[1:]:
   for s in CONFIG['seeds']:evaluate(v,s,pool)
 chosen_history=max(histories,key=lambda v:summary(v)['mean_ap'])
 candidates=[chosen_history,'V6-2','V6-3']
 chosen=sorted(candidates,key=lambda v:(summary(v)['mean_ap'],np.mean(summary(v)['f1'])),reverse=True)[:2]
 combined={'families':chosen,'specs':[x for v in chosen for x in specs(v)],
  'reason':'highest two independent-family validation AP means; combination remains exploratory, even if individual gains are weak',
  'independent_results':{v:summary(v) for v in candidates}}
 if (OUT/'combination_decision.json').exists():assert read(OUT/'combination_decision.json')==json.loads(json.dumps(combined))
 else:write_json(OUT/'combination_decision.json',combined)
 train_parallel(['V6-4'])
 for seed in CONFIG['seeds']:evaluate('V6-4',seed,pool)
 variants=list(INDEPENDENT)+histories[1:]+['V6-4'];assessment={v:passes(v) for v in variants if v!='V6-0'}
 eligible=[v for v,d in assessment.items() if d['pass']]
 write_json(OUT/'stage4_decision.json',{'assessments':assessment,'eligible':eligible,
  'chosen':max(eligible,key=lambda v:assessment[v]['mean_f1_gain']) if eligible else None,
  'full_policy_optimization_authorized_by_gate':bool(eligible)})
 pool.flush();preserve();write_json(OUT/'comparison.json',{'variants':{v:summary(v) for v in variants},
  'controllers':{f'{v}/{s}':read(OUT/v/str(s)/'controller_results.json') for v in variants for s in CONFIG['seeds']}})
 write_json(OUT/'classifier_complete.json',{'status':'pass','variants':variants,'seeds':CONFIG['seeds'],'test_accessed':False})
 log('V6 classification/causal evaluation complete; inspect Stage 4 gate')

if __name__=='__main__':main()
