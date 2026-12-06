from .common import *
from .data import batch,expected,lookup,scores_for,choices_for

def objective(totals,n,regularization):
 tp,fp,fn,wire=totals;den=(2*tp+fp+fn).clamp_min(1e-12)
 return -2*tp/den+regularization*wire/(9000*n)

def pooled_gradient(model,batches,n,regularization):
 """Exact chain rule for a ratio of sums, not an average of batch ratios."""
 with torch.no_grad():totals=sum(expected(model,b)[0] for b in batches)
 independent=totals.detach().requires_grad_(True);loss=objective(independent,n,regularization)
 derivative=torch.autograd.grad(loss,independent)[0].detach()
 for b in batches:
  chunk,_=expected(model,b);(chunk*derivative).sum().backward()
 return float(loss.detach()),totals

@torch.inference_mode()
def stochastic_metrics(model,batches,n,regularization):
 totals=torch.zeros(4,dtype=torch.float64);mass=[];never=[];hazards=[]
 for b in batches:
  t,p=expected(model,b);totals+=t;mass.extend(p.sum(1).tolist());never.extend(p[:,0].tolist())
  x,mask,_=b;hazards.extend(model(x)[mask].tolist())
 assert np.max(np.abs(np.asarray(mass)-1))<1e-10
 h=np.asarray(hazards)
 return {'expected_timely_f1':f1(totals[:3].numpy()),'expected_counts':totals[:3].tolist(),
  'expected_wire_bytes':float(totals[3]),'objective':-float(objective(totals,n,regularization)),
  'mean_never_probability':float(np.mean(never)),'max_probability_mass_error':float(np.max(np.abs(np.asarray(mass)-1))),
  'hazard_quantiles':np.quantile(h,[0,.01,.5,.99,1]).tolist(),'saturated_hazard_fraction':float(((h<1e-6)|(h>1-1e-6)).mean())}

def fit(train,val,variant,seed,folder,epochs=None):
 folder.mkdir(parents=True,exist_ok=True)
 if (folder/'complete.json').exists():return
 assert not (folder/'training.jsonl').exists(),'Preserve an interrupted run in a separate directory before restarting.'
 torch.manual_seed(seed);np.random.seed(seed);torch.set_num_threads(1)
 model=Model();optimizer=torch.optim.Adam(model.parameters(),lr=CONFIG['lr'])
 lam=CONFIG['variants'][variant];chunk=CONFIG['complete_recording_chunk']
 train_batches=[batch(train[i:i+chunk]) for i in range(0,len(train),chunk)]
 val_batches=[batch(val[i:i+chunk]) for i in range(0,len(val),chunk)]
 settings={**CONFIG,'variant':variant,'regularization':lam,'seed':seed,'epochs_limit':epochs or CONFIG['max_epochs'],
  'train_recordings':[x['record'] for x in train],'validation_recordings':[x['record'] for x in val],
  'protocol_sha256':sha(OUT/'protocol.json')}
 write_json(folder/'config.json',settings)
 write_json(folder/'initial_probabilities.json',{'train':stochastic_metrics(model,train_batches,len(train),lam),
  'validation':stochastic_metrics(model,val_batches,len(val),lam)})
 modes=['constrained','unconstrained'];best={k:(-float('inf'),)*4 for k in modes};best_primary=-float('inf');stale=0
 started=time.monotonic();final_epoch=0
 for epoch in range(1,settings['epochs_limit']+1):
  model.train();optimizer.zero_grad(set_to_none=True)
  loss,totals=pooled_gradient(model,train_batches,len(train),lam)
  assert np.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
  norm=nn.utils.clip_grad_norm_(model.parameters(),CONFIG['gradient_clip_norm']);optimizer.step();model.eval();final_epoch=epoch
  row={'epoch':epoch,'negative_preupdate_objective':loss,'preupdate_expected_counts':totals[:3].tolist(),
   'preupdate_expected_wire_bytes':float(totals[3]),'gradient_norm':float(norm)}
  saved={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,'config':settings,'torch_rng':torch.get_rng_state()}
  if epoch==1 or epoch%CONFIG['validation_interval']==0 or epoch==settings['epochs_limit']:
   scores=scores_for(model,val);grid=[]
   for i,threshold in enumerate(CONFIG['thresholds']):
    result=lookup(val,choices_for(scores,threshold));s=result['summary']
    key=(s['timely_boundary']['micro_f1'],-s['mean_frame_delay_ms'],-s['pcm_bytes'],i)
    grid.append((key,threshold,result))
   choices={k:max((x for x in grid if k=='unconstrained' or feasible(x[2]['summary'])),key=lambda x:x[0]) for k in modes}
   row.update(grid=[{'threshold':t,'summary':r['summary']} for _,t,r in grid],choices={},
    stochastic_train=stochastic_metrics(model,train_batches,len(train),lam),
    stochastic_validation=stochastic_metrics(model,val_batches,len(val),lam))
   for mode,(key,threshold,result) in choices.items():
    row['choices'][mode]={'threshold':threshold,'selected':key>best[mode],'summary':result['summary']}
    if key>best[mode]:
     best[mode]=key;torch.save({**saved,'threshold':threshold,'selection_mode':mode},folder/f'best_{mode}.pt')
     write_json(folder/f'best_{mode}_lookup.json',result)
   primary=choices['constrained'][0][0]
   if primary>best_primary:best_primary=primary;stale=0
   else:stale+=1
   log(f'{variant} {seed} epoch {epoch}: train expected F1={row["stochastic_train"]["expected_timely_f1"]:.5f}, constrained F1={primary:.5f}, stale={stale}')
  with (folder/'training.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
  torch.save(saved,folder/'last.pt')
  if epoch>=CONFIG['minimum_epochs'] and stale>=CONFIG['patience_checks']:break
 write_json(folder/'complete.json',{'epochs':final_epoch,'seconds':time.monotonic()-started,'best_keys':{k:list(v) for k,v in best.items()},
  'checkpoint_sha256':{k:sha(folder/f'best_{k}.pt') for k in modes}})

def load_model(folder,mode):
 saved=torch.load(folder/f'best_{mode}.pt',map_location='cpu',weights_only=False)
 model=Model();model.load_state_dict(saved['model']);return model.eval(),saved
