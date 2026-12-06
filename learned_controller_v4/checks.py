from .common import *
from .data import load_buffer,reconstruct
from learned_controller_v2.checks import same_outcome

def checks(runtime):
 parts=partitions();train=parts['train'][:12];val=parts['validation'][:4]
 b=load_buffer(train,'train',.005)
 assert b['state'].shape[1]==190 and b['mask'][:,0].all()
 assert (b['kind']==1).any() and (~b['mask'][:,2]).any()
 for c in COEFFICIENTS:
  x=load_buffer(train,'train',c)
  assert np.array_equal(x['state'],b['state']) and np.array_equal(x['mask'],b['mask'])
 q=torch.tensor([[.3,-.2,.1]],requires_grad=True)
 g=torch.tensor([[2.,1.,999.]],dtype=torch.float64);m=torch.tensor([[True,True,False]])
 loss=ranking_loss(q,g,m);assert torch.allclose(loss,torch.nn.functional.softplus(torch.tensor(-.5,dtype=torch.float64)))
 loss.backward();assert q.grad[0,2]==0 and q.grad[0,0]<0 and q.grad[0,1]>0
 assert ranking_loss(q,torch.ones_like(g),m)==0
 assert feasible({'mean_frame_delay_ms':850,'p95_frame_delay_ms':1400})
 assert not feasible({'mean_frame_delay_ms':850.01,'p95_frame_delay_ms':1400})
 ref=load_buffer(train,'train',.02)
 for r in train:
  with np.load(V3/'targets/train'/(r['filename']+'.npz')) as z:
   with np.load(OUT/'targets/0.02/train'/(r['filename']+'.npz')) as v:assert np.array_equal(z['returns'],v['returns'])
 # Independent true scorer on fresh small complete rollouts and all coefficients.
 torch.manual_seed(2026);policy=Policy(network(),0)
 replayed=replay(runtime,val,policy)
 for c in COEFFICIENTS:
  r=rescore(replayed,c)
  for clip in r['clips']:
   base,delay,old=reconstruct(clip,runtime.labels[clip['filename']],runtime.timing)
   assert abs(clip['v4_return']-(base-c*delay))<1e-8
 write_json(OUT/'correctness.json',{'status':'pass','feature_dimension':190,'reference_targets_bitwise_equal':True,
  'independent_rollout_reward_reconstruction':True,'legal_weighted_pair_loss':True,'latency_selection_boundaries':True,
  'post_refinement_and_unavailable_states':True,'test_evaluated':False})
