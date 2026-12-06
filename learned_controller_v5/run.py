import argparse,subprocess,os,sys
from .common import *
from .data import prepare,load,scores_for,choices_for,lookup
from .diagnostic import run as diagnostic
from .train import fit,load_model
from .evaluate import run_selected,verify_threshold_grid,verify
from .checks import checks

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=['prepare','pilot','train','evaluate','all'],default='all')
 p.add_argument('--variant',choices=list(CONFIG['variants']),default='accuracy');a=p.parse_args()
 if a.stage=='train':
  train=load('train');val=load('validation')
  for seed in CONFIG['seeds']:fit(train,val,a.variant,seed,OUT/a.variant/str(seed))
  return
 setup();prepare();diagnostic()
 if a.stage=='prepare':return
 if not (OUT/'smoke_passed.json').exists():
  train=load('train',partitions()['train'][:12]);val=load('validation',partitions()['validation'][:4])
  rt=FrozenRuntime();pool=Pool(rt,[x['record'] for x in val]);checks(pool,train,val)
  for variant in CONFIG['variants']:
   folder=OUT/'smoke'/variant;fit(train,val,variant,2026,folder,epochs=2)
   model,saved=load_model(folder,'constrained')
   expected=lookup(val,choices_for(scores_for(model,val),saved['threshold']))
   actual=replay(pool,[x['record'] for x in val],Policy(Backbone(),model,saved['threshold']));verify(actual,expected,val)
  pool.flush();write_json(OUT/'smoke_passed.json',{'status':'pass','variants':list(CONFIG['variants']),
   'training_recordings':12,'validation_recordings':4,'epochs_each':2,'lookup_equals_actual':True})
 if a.stage=='pilot':return
 sources={str(x.relative_to(ROOT)):sha(x) for x in (ROOT/'learned_controller_v5').glob('*.py')}
 if (OUT/'source_hashes.json').exists():assert read(OUT/'source_hashes.json')==sources
 else:write_json(OUT/'source_hashes.json',sources)
 if a.stage=='all':
  processes=[];handles=[]
  for variant in CONFIG['variants']:
   handle=(OUT/f'worker_{variant}.log').open('a');handles.append(handle)
   processes.append(subprocess.Popen([sys.executable,'-u','-m','learned_controller_v5.run','--stage','train','--variant',variant],stdout=handle,stderr=subprocess.STDOUT,
    env=dict(os.environ,OMP_NUM_THREADS='1',TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1')))
  while any(p.poll() is None for p in processes):time.sleep(2)
  for h in handles:h.close()
  assert all(p.returncode==0 for p in processes),'Inspect worker logs; preserve completed runs.'
 val=load('validation');rt=FrozenRuntime();pool=Pool(rt,[d['record'] for d in val]);rows={}
 for variant in CONFIG['variants']:
  for seed in CONFIG['seeds']:
   folder=OUT/variant/str(seed)
   for mode in ['constrained','unconstrained']:
    resultpath=folder/f'{mode}_comparison.json'
    if resultpath.exists():r=read(resultpath)
    else:
     model,saved=load_model(folder,mode);verify_threshold_grid(pool,val,model,folder,saved['epoch'])
     r=run_selected(pool,val,variant,seed,folder,model,saved,mode);write_json(resultpath,r)
    rows[f'{variant}/{seed}/{mode}']=r
   log(f'complete validation/replay/matched traffic: {variant}/{seed}')
 pool.flush()
 refs={k:v for k,v in references().items() if k in ['REPORT','V1','guarded','V2-A-61','V2-B-61','V2-A-190','V2-B-190']}
 refs['uncertainty-0.15']=read(V2/'validation_backbone_uncertainty.json')
 write_json(OUT/'comparison.json',{'controllers':rows,'baselines':{k:v['summary'] for k,v in refs.items()},
  'variants':{v:{'timely_f1_mean':float(np.mean([rows[f'{v}/{s}/constrained']['timely_boundary']['micro_f1'] for s in CONFIG['seeds']])),
    'timely_f1_sample_std':float(np.std([rows[f'{v}/{s}/constrained']['timely_boundary']['micro_f1'] for s in CONFIG['seeds']],ddof=1))} for v in CONFIG['variants']}})
 preserve();write_json(OUT/'complete.json',{'status':'pass','variants':list(CONFIG['variants']),'seeds':CONFIG['seeds'],
  'training_runs':6,'validation_recordings':len(val),'internal_test_accessed':False,'public_evaluation_accessed':False})
 log('V5 experiments complete')

if __name__=='__main__':main()
