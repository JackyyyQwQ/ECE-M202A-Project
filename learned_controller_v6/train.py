from .common import *
from .data import load_features
from .metrics import score_model,prediction_metrics

def fit(variant,seed,folder,epochs=None,train_records=None,val_records=None):
 folder.mkdir(parents=True,exist_ok=True)
 if (folder/'complete.json').exists():return
 assert not (folder/'training.jsonl').exists(),'Preserve interrupted runs before restarting.'
 tr,tx,ty,tg=load_features('train',variant,train_records);va,vx,vy,vg=load_features('validation',variant,val_records)
 x=torch.from_numpy(np.concatenate(tx));y=torch.from_numpy(np.concatenate(ty));v=np.concatenate(vx)
 torch.manual_seed(seed);np.random.seed(seed);torch.set_num_threads(1)
 model=network(dimension(variant));optimizer=torch.optim.Adam(model.parameters(),lr=CONFIG['lr']);generator=torch.Generator().manual_seed(seed)
 cfg={**CONFIG,'variant':variant,'seed':seed,'inputs':dimension(variant),'specs':specs(variant),
  'train_records':[d['record'] for d in tr],'validation_records':[d['record'] for d in va],
  'label_reference_sha256':sha(OUT/'label_reference.json'),'protocol_sha256':sha(OUT/'protocol.json'),'epoch_limit':epochs or CONFIG['max_epochs']}
 write_json(folder/'config.json',cfg);best=(-float('inf'),-float('inf'));primary=-float('inf');stale=0;started=time.monotonic()
 for epoch in range(1,cfg['epoch_limit']+1):
  model.train();order=torch.randperm(len(x),generator=generator);total=0.
  for start in range(0,len(x),CONFIG['batch_size']):
   ids=order[start:start+CONFIG['batch_size']];loss=nn.functional.binary_cross_entropy_with_logits(model(x[ids]).squeeze(-1),y[ids])
   assert torch.isfinite(loss);optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step();total+=float(loss.detach())*len(ids)
  model.eval();vp=score_model(model,v);vs=np.split(vp,np.cumsum([len(z) for z in vy])[:-1]);metrics=prediction_metrics(vy,vs)
  key=(metrics['average_precision'],-metrics['bce']);selected=key>best
  row={'epoch':epoch,'training_bce':total/len(x),'validation':metrics,'selected':selected}
  with (folder/'training.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
  saved={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,'config':cfg,'torch_rng':torch.get_rng_state(),'shuffle_rng':generator.get_state()}
  torch.save(saved,folder/'last.pt')
  if selected:best=key;torch.save(saved,folder/'best.pt')
  if key[0]>primary:primary=key[0];stale=0
  else:stale+=1
  log(f'{variant} seed{seed} epoch{epoch} BCE={row["training_bce"]:.4f} val AP={key[0]:.4f} stale={stale}')
  if stale>=CONFIG['patience']:break
 write_json(folder/'complete.json',{'epochs':epoch,'seconds':time.monotonic()-started,'best_key':list(best),'checkpoint_sha256':sha(folder/'best.pt')})
 model,saved=load_model(folder)
 for part,xx,yy,gg in [('train',tx,ty,tg),('validation',vx,vy,vg)]:
  p=score_model(model,np.concatenate(xx));scores=np.split(p,np.cumsum([len(z) for z in yy])[:-1])
  write_json(folder/f'{part}_prediction.json',prediction_metrics(yy,scores,gg))
  np.savez_compressed(folder/f'{part}_scores.npz',score=p,offsets=np.cumsum([0]+[len(z) for z in yy]))

def load_model(folder):
 s=torch.load(folder/'best.pt',map_location='cpu',weights_only=False);model=network(s['config']['inputs']);model.load_state_dict(s['model']);return model.eval(),s
