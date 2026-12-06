"""Same V3 optimizer and ranking loss; dual validation-only selection rules."""
from .common import *
from .data import load_buffer
from learned_controller_v3.train import ranking_metrics

def fit(runtime,train_records,val_records,c,seed,folder,epochs=None):
 folder.mkdir(parents=True,exist_ok=True)
 if (folder/'complete.json').exists():return read(folder/'complete.json')
 assert not (folder/'training.jsonl').exists(), 'Interrupted run: preserve it and use a fresh run directory.'
 tb=load_buffer(train_records,'train',c);vb=load_buffer(val_records,'validation',c)
 torch.manual_seed(seed);np.random.seed(seed);torch.set_num_threads(1)
 model=network();optimizer=torch.optim.Adam(model.parameters(),lr=CONFIG['lr'])
 x=torch.from_numpy(tb['state']);g=torch.from_numpy(tb['returns']);m=torch.from_numpy(tb['mask'])
 gen=torch.Generator().manual_seed(seed);modes=['constrained','unconstrained']
 best={k:(-float('inf'),)*4 for k in modes};best_primary=-float('inf');stale=0;history=[]
 settings={**CONFIG,'seed':seed,'delay_coefficient':c,'epochs_limit':epochs or CONFIG['max_epochs'],
  'train_recordings':train_records,'validation_recordings':val_records,'protocol_sha256':sha(OUT/'protocol.json')}
 write_json(folder/'config.json',settings)
 report=rescore(replay(runtime,val_records,lambda env:0),c);started=time.monotonic()
 for epoch in range(1,settings['epochs_limit']+1):
  model.train();order=torch.randperm(len(x),generator=gen);loss_sum=0.;n=0
  for start in range(0,len(x),CONFIG['batch_size']):
   ids=order[start:start+CONFIG['batch_size']];loss=ranking_loss(model(x[ids]),g[ids],m[ids])
   assert torch.isfinite(loss)
   optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
   loss_sum+=float(loss.detach())*len(ids);n+=len(ids)
  model.eval();grid=[]
  for index,margin in enumerate(CONFIG['margins']):
   result=report if margin is None else rescore(replay(runtime,val_records,Policy(model,margin)),c)
   s=result['summary'];key=(s['timely_boundary']['micro_f1'],-s['mean_frame_delay_ms'],-s['pcm_bytes'],index)
   grid.append((key,margin,result))
  choices={mode:max((v for v in grid if mode=='unconstrained' or feasible(v[2]['summary'])),key=lambda z:z[0]) for mode in modes}
  row={'epoch':epoch,'loss':loss_sum/n,'ranking':ranking_metrics(model,vb),
   'grid':[{'margin':v,'summary':r['summary']} for _,v,r in grid],'choices':{}}
  saved={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,
   'config':settings,'torch_rng':torch.get_rng_state(),'shuffle_rng':gen.get_state()}
  torch.save(saved,folder/'last.pt')
  for mode,(key,margin,result) in choices.items():
   selected=key>best[mode]
   row['choices'][mode]={'margin':margin,'selected':selected,'summary':result['summary']}
   if selected:
    best[mode]=key;torch.save({**saved,'margin':margin,'selection_mode':mode},folder/f'best_{mode}.pt')
    write_json(folder/f'best_{mode}_validation.json',result)
    write_json(folder/f'selected_{mode}_ranking.json',{'train':ranking_metrics(model,tb),'validation':row['ranking']})
  history.append(row)
  with (folder/'training.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
  primary=choices['constrained'][0][0]
  if primary>best_primary:best_primary=primary;stale=0
  else:stale+=1
  log(f'c={c:g} seed={seed} epoch={epoch} loss={row["loss"]:.4f} constrained F1={primary:.5f} unconstrained F1={choices["unconstrained"][0][0]:.5f} stale={stale}')
  if stale>=CONFIG['patience']:break
 result={'epochs':len(history),'seconds':time.monotonic()-started,'best_keys':{k:list(v) for k,v in best.items()},
  'checkpoint_sha256':{k:sha(folder/f'best_{k}.pt') for k in modes}}
 write_json(folder/'complete.json',result);return result

def load_policy(folder,mode):
 saved=torch.load(folder/f'best_{mode}.pt',map_location='cpu',weights_only=False)
 model=network();model.load_state_dict(saved['model'])
 return Policy(model,saved['margin']),saved
