from .core import *
from .data import load_buffer
from learned_controller_v2.tables import load_table

def run(runtime,records):
 checks=[]
 q=torch.tensor([[.3,-.2,100.],[.2,.4,.1]],requires_grad=True)
 g=torch.tensor([[2.,1.,999.],[1.,1.,1.]])
 m=torch.tensor([[True,True,False],[True,True,True]])
 loss=ranking_loss(q,g,m)
 assert torch.allclose(loss,torch.nn.functional.softplus(torch.tensor(-.5)))
 loss.backward();assert q.grad[0,2]==0 and not q.grad[1].any()
 assert q.grad[0,0]<0 and q.grad[0,1]>0
 assert choose([0.,0.,0.],np.ones(3,bool),0.)==0
 assert choose([0.,1.,999.],np.array([True,True,False]),.2)==1
 assert choose([0.,.1,.1],np.ones(3,bool),.1)==0
 assert choose([0.,1.,999.],np.ones(3,bool),None)==0
 assert torch.allclose(ranking_loss(q.detach()+20,g,m),loss.detach(),atol=1e-6)
 zero=ranking_loss(torch.zeros((2,3),requires_grad=True),torch.zeros((2,3)),m);zero.backward();assert zero==0
 checks.append('weighted logistic direction, illegal/equal zero gradients, score-shift invariance, masks/margins/ties')
 features=Features();b=Backbone()
 for record in records[:3]:
  a,_=load_table('train',record)
  with np.load(V2/'ablations/input190/features/train'/(record['filename']+'.npz')) as z:extra=z['appended']
  with runtime.clip(record) as clip:
   env=Environment(clip,runtime.labels[record['filename']],runtime.timing,DEADLINE,RHO)
   while not env.done:
    x=features(env);assert np.array_equal(x,np.concatenate((a['state'][env.frame],extra[env.frame])))
    snap=env.snapshot();labels=env.labels;env.labels=[]
    assert np.array_equal(features(env),x);env.labels=labels
    if env.mask()[2]:
     env.step(2);assert not env.mask()[2];env.restore(snap)
     assert np.array_equal(features(env),x)
    env.step(b(env.observation(),env.mask()))
   assert not env.mask().any()
  checks.append('190-input exact reuse, label invisibility, snapshot/one-request/terminal/'+record['filename'])
 buffer=load_buffer(records,'train')
 assert (buffer['kind']==1).any() and (~buffer['mask'][:,2]).any()
 assert not buffer['mask'][buffer['kind']==1,2].any()
 assert np.isfinite(buffer['returns']).all()
 result={'status':'pass','checks':checks,'pilot_states':len(buffer['state']),
  'post_states':int((buffer['kind']==1).sum()),'refine_unavailable':int((~buffer['mask'][:,2]).sum())}
 write_json(OUT/'acceptance_checks.json',result)
