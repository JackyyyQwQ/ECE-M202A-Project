from .common import *
from .data import load,lookup
from learned_controller_v4.data import statistics
from replay_controller_eval import usb_bytes

def run():
 if (OUT/'communication_diagnostic.json').exists():return
 result={}
 for part in ('train','validation'):
  items=load(part);base=lookup(items,[0]*len(items));rows={}
  # Saved V3 three-way states permit a second, directly comparable preference analysis.
  groups=[];masks=[];wires=[]
  for d in items:
   name=d['record']['filename']
   with np.load(ROOT/'output/controller_v3/targets'/part/(name+'.npz')) as z:
    mask=z['mask'];frame=z['frame'];refined=z['refined'];masks.append(mask)
   with np.load(ROOT/'output/controller_v4/targets/0.005'/part/(name+'.npz')) as z:groups.append(z['returns'])
   wire=np.zeros(mask.shape,dtype=float)
   for i,(f,r) in enumerate(zip(frame,refined)):
    if r>=0:wire[i,:]=usb_bytes(int(r),max(0,4096+int(r)*1024-2048))
    else:wire[i,2]=usb_bytes(int(f),max(0,4096+int(f)*1024-2048))
   wires.append(wire)
  old=np.concatenate(groups);m=np.concatenate(masks);w=np.concatenate(wires)
  for coefficient in CONFIG['diagnostic_communication_coefficients']:
   choices=[];gains=[];has_positive=0
   for d in items:
    values=d['boundary_return']-.005*d['delay_units']-coefficient*d['wire']/9000
    delta=values-values[0];gains.extend(delta[1:]);has_positive+=bool((delta[1:]>1e-10).any())
    maximum=values.max();ties=np.flatnonzero(values>=maximum-1e-10)
    # Optional request: abstain on an equal return; otherwise fewer bytes, less delay, earlier position.
    j=min(ties,key=lambda j:(d['wire'][j],d['delay'][j].mean(),j));choices.append(int(j))
   positive=np.asarray(gains)[np.asarray(gains)>1e-10]
   oracle=lookup(items,choices)
   rows[f'{coefficient:g}']={'beneficial_refine_vs_never':len(positive),'candidate_count':len(gains),
    'recordings_with_beneficial_option':has_positive,'mean_positive_gain':float(positive.mean()) if len(positive) else 0.,
    'sum_positive_gain':float(positive.sum()),'positive_quantiles':np.quantile(positive,[0,.5,.9,1]).tolist() if len(positive) else [],
    'three_action_preferences':statistics(old+(.05-coefficient)*w/9000,m),
    'reward_oracle':oracle['summary'],'oracle_choices':choices}
  # Exact unrestricted pooled-F1 oracle over the finite one-request outcome product.
  q=base['summary']['timely_boundary']['micro_f1'];sequence=[]
  for iteration in range(100):
   choices=[]
   for d in items:
    counts=d['timely'];value=2*counts[:,0]-q*(2*counts[:,0]+counts[:,1]+counts[:,2]);top=value.max()
    ties=np.flatnonzero(value>=top-1e-12);choices.append(int(min(ties,key=lambda j:(d['wire'][j],d['delay'][j].mean(),j))))
   oracle=lookup(items,choices);new=oracle['summary']['timely_boundary']['micro_f1'];sequence.append(new)
   if abs(new-q)<1e-12:break
   q=new
  else:raise AssertionError('F1 oracle failed to converge')
  result[part]={'baseline':base['summary'],'communication_coefficients':rows,'pooled_f1_oracle':oracle['summary'],
   'pooled_f1_oracle_choices':choices,'dinkelbach_iterations':sequence,
   'oracle_limits':'deadline and per-recording byte cap enforced; aggregate 850/1400 limits are reported, not imposed on the privileged oracle'}
 write_json(OUT/'communication_diagnostic.json',{'delay_coefficient':.005,'rho':RHO,'partitions':result,
  'timing':'before fitting; no inference trajectories generated','training_sweep_launched':False})
 log('communication diagnostic complete')
