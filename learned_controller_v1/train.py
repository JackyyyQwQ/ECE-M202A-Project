"""Offline masked Double DQN, with validation rollout checkpoint selection."""
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from .data import CONFIG, OUT, write_json, sha
from .evaluate import learned


def network():
    return nn.Sequential(nn.Linear(61,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,3))


def masked_argmax(q,mask):
    return q.masked_fill(~mask,-torch.inf).argmax(dim=-1)


@torch.no_grad()
def targets(online,target,next_state,next_mask,reward,done):
    result=reward.clone()
    keep=~done
    if keep.any():
        assert next_mask[keep].any(dim=1).all()
        action=masked_argmax(online(next_state[keep]),next_mask[keep])
        result[keep]+=CONFIG['gamma']*target(next_state[keep]).gather(1,action[:,None]).squeeze(1)
    return result


class Policy:
    def __init__(self,model):self.model=model.eval()

    @torch.no_grad()
    def __call__(self,state,mask):
        q=self.model(torch.from_numpy(state))
        if not torch.isfinite(q).all():raise FloatingPointError('Nonfinite Q')
        return int(masked_argmax(q,torch.from_numpy(mask)))


def load_policy(path):
    saved=torch.load(path,map_location='cpu',weights_only=False)
    model=network();model.load_state_dict(saved['online']);model.eval()
    return Policy(model),saved


def load_buffer(folder,records):
    fields=['state','action','reward','next_state','done','mask','next_mask']
    pieces={k:[] for k in fields}
    for record in records:
        with np.load(Path(folder)/(record['filename']+'.npz')) as data:
            for key in fields:pieces[key].append(data[key])
    arrays={k:np.concatenate(v) for k,v in pieces.items()}
    assert arrays['mask'][np.arange(len(arrays['action'])),arrays['action']].all()
    arrays['action']=arrays['action'].astype(np.int64)
    return {k:torch.from_numpy(v) for k,v in arrays.items()}


def train(runtime,train_records,validation_records,deadline,rho,buffer_folder,folder,epochs=None,progress=print):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return json.loads((folder/'complete.json').read_text())
    config={**CONFIG,'deadline':deadline,'rho':rho,'train_recordings':len(train_records),
            'validation_recordings':len(validation_records),'epochs_limit':epochs or CONFIG['max_epochs'],
            'split_sha256':sha(OUT/'splits.json'),'provenance_sha256':sha(OUT/'provenance.json')}
    write_json(folder/'config.json',config)
    torch.manual_seed(CONFIG['seed']);np.random.seed(CONFIG['seed'])
    torch.set_num_threads(1)
    online=network();target=copy.deepcopy(online).eval()
    optimizer=torch.optim.Adam(online.parameters(),lr=CONFIG['lr'])
    buffer=load_buffer(buffer_folder,train_records)
    n=len(buffer['action'])
    generator=torch.Generator().manual_seed(CONFIG['seed'])
    best_key=(-float('inf'),-float('inf'),-float('inf'))
    best_primary=-float('inf');bad=0;steps=0;history=[]
    started=time.monotonic()
    for epoch in range(1,config['epochs_limit']+1):
        online.train();total_loss=0.;q_abs=0.;target_abs=0.
        permutation=torch.randperm(n,generator=generator)
        epoch_start=time.monotonic()
        for start in range(0,n,CONFIG['batch_size']):
            ids=permutation[start:start+CONFIG['batch_size']]
            b={k:v[ids] for k,v in buffer.items()}
            y=targets(online,target,b['next_state'],b['next_mask'],b['reward'],b['done'])
            q=online(b['state']).gather(1,b['action'][:,None]).squeeze(1)
            loss=nn.functional.smooth_l1_loss(q,y,beta=1.)
            if not torch.isfinite(loss) or not torch.isfinite(q).all() or not torch.isfinite(y).all():
                raise FloatingPointError('Nonfinite offline value learning')
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
            with torch.no_grad():
                for dst,src in zip(target.parameters(),online.parameters()):dst.lerp_(src,CONFIG['tau'])
            total_loss+=float(loss.detach())*len(ids)
            q_abs=max(q_abs,float(q.detach().abs().max()));target_abs=max(target_abs,float(y.abs().max()))
            steps+=1
        validation=learned(runtime,validation_records,deadline,Policy(online))
        summary=validation['summary'];primary=summary['timely_boundary']['micro_f1'] or 0.
        key=(primary,-summary['mean_frame_delay_ms'],-summary['pcm_bytes'])
        improved=key>best_key
        row={'epoch':epoch,'steps':steps,'loss':total_loss/n,'max_abs_q':q_abs,'max_abs_target':target_abs,
             'validation':summary,'selected':improved,'seconds':time.monotonic()-epoch_start}
        history.append(row)
        with (folder/'training.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        saved={'online':online.state_dict(),'target':target.state_dict(),'optimizer':optimizer.state_dict(),
               'config':config,'epoch':epoch,'steps':steps,'validation':summary,
               'torch_rng':torch.get_rng_state(),'shuffle_rng':generator.get_state()}
        torch.save(saved,folder/'last.pt')
        if improved:
            best_key=key;torch.save(saved,folder/'best.pt')
            write_json(folder/'best_validation.json',validation)
        if primary>best_primary:
            best_primary=primary;bad=0
        else:bad+=1
        progress(f'train {deadline} {folder.name}: epoch {epoch}, loss={row["loss"]:.5f}, val timely F1={primary:.5f}, selected={improved}, stale={bad}')
        if bad>=CONFIG['patience']:break
    result={'epochs':len(history),'steps':steps,'transitions':n,'seconds':time.monotonic()-started,
            'best_key':list(best_key),'best_checkpoint_sha256':sha(folder/'best.pt'),
            'early_stopped':bad>=CONFIG['patience'],'history':history}
    write_json(folder/'complete.json',result)
    return result
