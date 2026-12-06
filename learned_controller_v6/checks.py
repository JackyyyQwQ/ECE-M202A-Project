from .common import *
from .data import load_features
from .features import RichFeatures,Gate
from .metrics import score_model,match_threshold
from learned_controller_v1.core import Environment

def run(pool,records,variants=list(INDEPENDENT)):
 results={};backbone=Backbone()
 for variant in variants:
  items,x,y,g=load_features('validation',variant,records);feature=RichFeatures(variant);checked=0;perturbed=0
  for d,xx in zip(items,x):
   path=OUT/'raw/validation'/(d['record']['filename']+'.npz')
   with np.load(path) as z:arr=z['arrived'];history=z['history'];before=z['before_ms']
   row_for={int(f):i for i,f in enumerate(d['frame'])}
   with pool.clip(d['record']) as clip:
    env=Environment(clip,pool.labels[d['record']['filename']],pool.timing,DEADLINE,RHO)
    while not env.done:
     if env.mask()[2]:
      row=row_for[env.frame];observed=feature(env)
      assert np.array_equal(observed,xx[row]),(variant,d['record']['filename'],env.frame)
      assert env.arrived==arr[row] and env.now==before[row] and env.history_id()==history[row]
      # Annotation, unreceived compact vectors and future-prefix model output
      # perturbations must leave the input unchanged. Replacement tensors too.
      if env.frame in (0,5,25):
       labels=env.labels;env.labels=[]
       batch_backup={i:clip.batches[i] for i in range(env.arrived,len(clip.batches))}
       prediction_backup={k:v for k,v in clip.predictions.items() if k[0]>env.arrived or k[1]>=0}
       teacher=clip.refinements
       for i,b in batch_backup.items():clip.batches[i]=b+9876
       for k,v in prediction_backup.items():clip.predictions[k]=v+9876
       clip.refinements={k:v+9876 for k,v in teacher.items()}
       assert np.array_equal(observed,feature(env)),variant
       env.labels=labels
       for i,b in batch_backup.items():clip.batches[i]=b
       clip.predictions.update(prediction_backup);clip.refinements=teacher;perturbed+=1
      checked+=1
     env.step(backbone(env.observation(),env.mask()))
  torch.manual_seed(2026);model=network(dimension(variant));scores=[score_model(model,a,exact=True) for a in x]
  threshold,choices=match_threshold(items,scores,len(items)*.5*read(OUT/'label_reference.json')['median_request_bytes'])
  actual=replay(pool,records,Gate(variant,model,threshold,backbone));verify_replay(actual,lookup(items,choices),items)
  results[variant]={'dimension':dimension(variant),'exact_backbone_states':checked,'perturbation_checks':perturbed,'random_model_lookup_replay':True}
 # Labels are exact integers, with no validation-dependent reference.
 ref=np.asarray(read(OUT/'label_reference.json')['counts'],np.int64);D=int(2*ref[0]+ref[1]+ref[2])
 for part in ('train','validation'):
  for p in (OUT/'raw'/part).glob('*.npz'):
   with np.load(p) as z:
    delta=z['delta'];sign=2*delta[:,0]*D-2*ref[0]*(2*delta[:,0]+delta[:,1]+delta[:,2])
    assert np.array_equal(z['label'],sign>0)
 write_json(OUT/'correctness.json',{'status':'pass','variants':results,'all_labels_training_reference_verified':True,
  'no_future_or_teacher_inputs':True,'test_recordings_accessed':False})
 return results
