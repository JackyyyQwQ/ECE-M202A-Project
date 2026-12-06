from .common import *

def groups(kind):
 if kind=='past':return [128]*8
 if kind=='next':return [128]*4
 if kind=='temporal':return [20]*3+[10]*8
 raise ValueError(kind)

def raw_part(frame,arrived,get_compact,get_prediction,kind):
 """Accessors assert visibility; never inspect replacement features or duration."""
 values=[]
 if kind in ('past','next'):
  offsets=range(1,9) if kind=='past' else range(1,5)
  for offset in offsets:
   j=frame-offset if kind=='past' else frame+offset
   valid=0<=j<arrived*5
   values.extend((get_compact(j) if valid else np.zeros(128,np.float32),np.array([valid],np.float32)))
 else:
  current=get_prediction(arrived)[frame]
  for back in (1,2,3):
   prefix=arrived-back;valid=prefix>=1 and frame<prefix*5
   old=get_prediction(prefix)[frame] if valid else np.zeros(10,np.float32)
   values.extend((np.concatenate((old,current-old)) if valid else np.zeros(20,np.float32),np.array([valid],np.float32)))
  scores=get_prediction(arrived)
  for offset in CONFIG['spatial_probability_offsets']:
   j=frame+offset;valid=0<=j<arrived*5
   values.extend((scores[j] if valid else np.zeros(10,np.float32),np.array([valid],np.float32)))
 return np.concatenate(values).astype(np.float32)

def normalize(raw,kind,scaler):
 result=np.zeros_like(raw);offset=0
 for width in groups(kind):
  valid=raw[...,offset+width]>0
  result[...,offset:offset+width]=np.where(valid[...,None],(raw[...,offset:offset+width]-scaler['mean'][offset:offset+width])/scaler['std'][offset:offset+width],0.)
  result[...,offset+width]=raw[...,offset+width];offset+=width+1
 return result

class RichFeatures:
 def __init__(self,variant):
  self.specs=specs(variant);self.base=Features();self.scalers={}
  for kind,_ in self.specs:
   with np.load(OUT/'scalers'/f'{kind}.npz') as z:self.scalers[kind]={k:z[k] for k in z.files}
 def __call__(self,env):
  assert env.refined==-1
  frame,arrived=env.frame,env.arrived
  def compact(j):
   assert 0<=j<arrived*5
   a,b=divmod(j,5);return env.clip.batches[a][b].numpy()
  def prediction(a):
   assert 1<=a<=arrived
   # Every received prefix was evaluated by the unchanged replay; reading
   # retained outputs requires no new model call or communication.
   assert (a,-1) in env.clip.predictions
   return env.clip.predictions[(a,-1)]
  parts=[self.base(env)]
  for kind,n in self.specs:
   v=normalize(raw_part(frame,arrived,compact,prediction,kind),kind,self.scalers[kind])
   parts.append(v[:n*129] if kind in ('past','next') else v)
  return np.concatenate(parts).astype(np.float32)

class Gate:
 def __init__(self,variant,model,threshold,backbone):
  self.features=RichFeatures(variant);self.model=model.eval();self.threshold=threshold;self.backbone=backbone
 @torch.inference_mode()
 def __call__(self,env):
  state=env.observation();mask=env.mask()
  if mask[2] and self.threshold is not None:
   score=float(torch.sigmoid(self.model(torch.from_numpy(self.features(env))).squeeze()))
   if score>self.threshold:return 2
  return self.backbone(state,mask)
