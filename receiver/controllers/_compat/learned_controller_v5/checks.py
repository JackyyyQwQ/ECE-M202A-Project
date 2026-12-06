from .common import *
from .data import load,batch,expected,lookup,scores_for,choices_for
from .train import pooled_gradient,objective
from .evaluate import verify

def checks(pool,train,val):
 p=selection_probabilities(torch.logit(torch.tensor([[.2,.3]],dtype=torch.float64)),torch.ones((1,2),dtype=torch.bool))
 assert torch.allclose(p,torch.tensor([[.56,.2,.24]],dtype=torch.float64),rtol=0,atol=1e-12)
 empty=selection_probabilities(torch.empty((1,0)),torch.empty((1,0),dtype=torch.bool));assert empty.item()==1
 logits=torch.tensor([[-1000.,1000.,0.],[3.,-5.,9.]],dtype=torch.float64,requires_grad=True)
 mask=torch.tensor([[True,True,True],[False,False,False]])
 p=selection_probabilities(logits,mask);assert torch.isfinite(p).all() and torch.allclose(p.sum(1),torch.ones(2,dtype=torch.float64))
 p.sum().backward();assert torch.isfinite(logits.grad).all()
 z=torch.randn(2,4,dtype=torch.float64,requires_grad=True);m=torch.tensor([[1,1,1,0],[1,1,0,0]],dtype=torch.bool)
 assert torch.autograd.gradcheck(lambda z:selection_probabilities(z,m),(z,),eps=1e-6,atol=1e-6)
 torch.manual_seed(2026);model=Model();batches=[batch(train[:3]),batch(train[3:6])]
 all_totals=sum(expected(model,b)[0] for b in batches);objective(all_totals,6,.005).backward()
 exact=[p.grad.clone() for p in model.parameters()];model.zero_grad(set_to_none=True)
 pooled_gradient(model,batches,6,.005)
 errors=[float((p.grad-g).abs().max()) for p,g in zip(model.parameters(),exact)]
 assert max(errors)<1e-7,errors
 # Training changes labels and outcome statistics only through the objective.
 backbone=Backbone();features=Features()
 from learned_controller_v1.core import Environment
 for d in val:
  with pool.clip(d['record']) as clip:
   env=Environment(clip,pool.labels[d['record']['filename']],pool.timing,DEADLINE,RHO)
   rows={int(f):x for f,x in zip(d['frame'],d['state'])}
   while not env.done:
    if env.mask()[2]:
     x=features(env);assert np.array_equal(x,rows[env.frame])
     old=env.labels;env.labels=[];assert np.array_equal(features(env),x);env.labels=old
     last=len(clip.batches)-1
     if last>=env.arrived:
      previous=clip.batches[last];clip.batches[last]=previous+1000
      assert np.array_equal(features(env),x);clip.batches[last]=previous
    env.step(backbone(env.observation(),env.mask()))
 for threshold in [0.,.01,None]:
  actual=replay(pool,[d['record'] for d in val],Policy(backbone,model,threshold))
  expected_result=lookup(val,choices_for(scores_for(model,val),threshold));verify(actual,expected_result,val)
 write_json(OUT/'correctness.json',{'status':'pass','hand_distribution':[.56,.2,.24],
  'empty_and_padded_eligibility':True,'extreme_logits_finite':True,'probability_gradient_check':True,
  'full_pool_vs_chunked_gradient_max_errors':errors,'causal_features_exact':True,'label_and_unreceived_feature_invariance':True,
  'pilot_lookup_replay_equivalent':True})
