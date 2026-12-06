from .core import *
from .data import load_buffer

@torch.inference_mode()
def ranking_metrics(model,buffer):
 q=model(torch.from_numpy(buffer['state'])).numpy();g=buffer['returns'];m=buffer['mask']
 correct=[];weights=[]
 for a,b in [(0,1),(0,2),(1,2)]:
  d=g[:,a]-g[:,b];valid=m[:,a]&m[:,b]&(np.abs(d)>CONFIG['equal_return_tolerance'])
  correct.extend(((q[valid,a]-q[valid,b])*d[valid]>0).tolist());weights.extend(np.abs(d[valid]).tolist())
 greedy=np.argmax(np.where(m,q,-np.inf),axis=1);best=np.max(np.where(m,g,-np.inf),axis=1)
 regret=best-g[np.arange(len(g)),greedy]
 return {'pairs':len(weights),'accuracy':float(np.mean(correct)),
  'return_gap_weighted_accuracy':float(np.average(correct,weights=weights)),
  'mean_greedy_return_regret':float(regret.mean()),'max_abs_score':float(np.max(np.abs(q))),
  'post_refinement_mean_regret':float(regret[buffer['kind']==1].mean()),
  'refine_unavailable_states':int((~m[:,2]).sum())}

def fit(runtime,train_records,val_records,seed,folder,epochs=None):
 folder.mkdir(parents=True,exist_ok=True)
 if (folder/'complete.json').exists():return read(folder/'complete.json')
 tb=load_buffer(train_records,'train');vb=load_buffer(val_records,'validation')
 torch.manual_seed(seed);np.random.seed(seed);torch.set_num_threads(1)
 model=network();optimizer=torch.optim.Adam(model.parameters(),lr=CONFIG['lr'])
 x=torch.from_numpy(tb['state']);g=torch.from_numpy(tb['returns']);m=torch.from_numpy(tb['mask'])
 gen=torch.Generator().manual_seed(seed);best=(-float('inf'),)*4;best_primary=-float('inf');stale=0;history=[]
 settings={**CONFIG,'seed':seed,'epochs_limit':epochs or CONFIG['max_epochs'],
  'train_recordings':train_records,'validation_recordings':val_records,'protocol_sha256':sha(OUT/'protocol.json')}
 write_json(folder/'config.json',settings)
 report=replay(runtime,val_records,lambda env:0)
 started=time.monotonic()
 for epoch in range(1,settings['epochs_limit']+1):
  model.train();order=torch.randperm(len(x),generator=gen);loss_sum=0.;n=0
  for start in range(0,len(x),CONFIG['batch_size']):
   ids=order[start:start+CONFIG['batch_size']];q=model(x[ids]);loss=ranking_loss(q,g[ids],m[ids])
   assert torch.isfinite(loss)
   optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
   loss_sum+=float(loss.detach())*len(ids);n+=len(ids)
  model.eval();grid=[]
  for index,margin in enumerate(CONFIG['margins']):
   result=report if margin is None else replay(runtime,val_records,Policy(model,margin))
   s=result['summary'];key=(s['timely_boundary']['micro_f1'],-s['mean_frame_delay_ms'],-s['pcm_bytes'],index)
   grid.append((key,margin,result))
  key,margin,result=max(grid,key=lambda z:z[0])
  row={'epoch':epoch,'loss':loss_sum/n,'validation':result['summary'],'margin':margin,'selected':key>best,
   'ranking':ranking_metrics(model,vb),'grid':[{'margin':v,'summary':r['summary']} for _,v,r in grid]}
  history.append(row)
  with (folder/'training.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
  saved={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,'margin':margin,
   'config':settings,'torch_rng':torch.get_rng_state(),'shuffle_rng':gen.get_state()}
  torch.save(saved,folder/'last.pt')
  if key>best:
   best=key;torch.save(saved,folder/'best.pt');write_json(folder/'best_validation.json',result)
   write_json(folder/'selected_ranking.json',{'train':ranking_metrics(model,tb),'validation':row['ranking']})
  if key[0]>best_primary:best_primary=key[0];stale=0
  else:stale+=1
  log(f'{folder.name} epoch {epoch}: loss={row["loss"]:.4f}, val F1={key[0]:.5f}, margin={margin}, selected={row["selected"]}, stale={stale}')
  if stale>=CONFIG['patience']:break
 result={'epochs':len(history),'seconds':time.monotonic()-started,'history':history,
  'best_key':list(best),'best_sha256':sha(folder/'best.pt')}
 write_json(folder/'complete.json',result);return result
