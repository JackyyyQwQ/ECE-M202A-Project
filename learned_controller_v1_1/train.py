"""Exact V1 update/selection order, with reward and optimizer-seed controls."""
import copy
import time

import numpy as np
import torch
from torch import nn

from learned_controller_v1.train import network, targets, masked_argmax, Policy
from learned_controller_v1.evaluate import learned
from .common import *


def load_buffer(coefficient, recordings=None):
    n = read(OUT/'buffer_manifest.json')[(recordings or 639)-1]['stop']
    arrays = {k:np.load(OUT/'buffer'/(k+'.npy'),mmap_mode='c')[:n]
              for k in ('state','action','reward','next_state','done','mask','next_mask')}
    if coefficient != .02:
        arrays['reward']=np.load(OUT/'buffer/reduced_reward.npy',mmap_mode='c')[:n]
    return {k:torch.from_numpy(v) for k,v in arrays.items()}


def quantiles(values):
    x=np.asarray(values)
    return {'n':len(x),'mean':float(x.mean()),'std':float(x.std()),
            'quantiles':dict(zip(['min','p01','p05','p50','p95','p99','max'],
                                np.quantile(x,[0,.01,.05,.5,.95,.99,1]).tolist()))} if len(x) else {'n':0}


@torch.no_grad()
def diagnostics(online,target,buffer):
    # Fixed deterministic indices do not consume initialization/shuffle RNG.
    n=len(buffer['action']); ids=torch.from_numpy(np.linspace(0,n-1,min(n,32768),dtype=np.int64))
    b={k:v[ids] for k,v in buffer.items()};q=online(b['state'])
    y=targets(online,target,b['next_state'],b['next_mask'],b['reward'],b['done'])
    actual=q.gather(1,b['action'][:,None]).squeeze(1);td=(y-actual).numpy()
    chosen=masked_argmax(q,b['mask']).numpy()
    supported=np.load(OUT/'buffer/supported.npy',mmap_mode='r')[ids.numpy()]
    result={'sample':'fixed equally spaced buffer rows; behavior duplicates retained','rows':len(ids),
            'legal_q':quantiles(q[b['mask']].numpy()),'target':quantiles(y.numpy()),
            'td_error':quantiles(td),'greedy_actions':np.bincount(chosen,minlength=3).tolist(),
            'by_action':{}}
    for action in range(3):
        selected=b['action'].numpy()==action;legal=b['mask'][:,action].numpy()
        result['by_action'][str(action)]={'legal_q':quantiles(q[:,action].numpy()[legal]),
            'td':quantiles(td[selected]),'supported_td':quantiles(td[selected&supported]),
            'unsupported_td':quantiles(td[selected&~supported&~b['done'].numpy()])}
    return result


def train(runtime,coefficient,seed,pilot=False):
    folder=run_folder(coefficient,seed,pilot);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return read(folder/'complete.json')
    assert not (folder/'training.jsonl').exists(), 'Archive interrupted run before restarting; never silently mix histories'
    records=partitions();tr=records['train'][:12] if pilot else records['train'];va=records['validation'][:4] if pilot else records['validation']
    config={**read(ORIGINAL/'training/config.json'),'seed':seed,'delay_weight':coefficient,
            'train_recordings':len(tr),'validation_recordings':len(va),'epochs_limit':2 if pilot else 30,
            'buffer_manifest_sha256':sha(OUT/'buffer_manifest.json'),'protocol_sha256':sha(OUT/'protocol.json')}
    write(folder/'config.json',config)
    torch.manual_seed(seed);np.random.seed(seed);torch.set_num_threads(1)
    online=network();target=copy.deepcopy(online).eval()
    optimizer=torch.optim.Adam(online.parameters(),lr=config['lr'])
    buffer=load_buffer(coefficient,len(tr));n=len(buffer['action'])
    generator=torch.Generator().manual_seed(seed)
    best_key=(-float('inf'),)*3;constrained_key=best_key
    best_primary=-float('inf');bad=0;steps=0;history=[];start_run=time.monotonic()
    for epoch in range(1,config['epochs_limit']+1):
        online.train();total_loss=0.;q_abs=0.;target_abs=0.;grad_max=0.
        permutation=torch.randperm(n,generator=generator);epoch_start=time.monotonic()
        for start in range(0,n,config['batch_size']):
            ids=permutation[start:start+config['batch_size']]
            b={k:v[ids] for k,v in buffer.items()}
            y=targets(online,target,b['next_state'],b['next_mask'],b['reward'],b['done'])
            q=online(b['state']).gather(1,b['action'][:,None]).squeeze(1)
            loss=nn.functional.smooth_l1_loss(q,y,beta=1.)
            if not torch.isfinite(loss) or not torch.isfinite(q).all() or not torch.isfinite(y).all():
                raise FloatingPointError('Nonfinite offline value learning')
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
            with torch.no_grad():
                for dst,src in zip(target.parameters(),online.parameters()):dst.lerp_(src,config['tau'])
                if steps%100==0:
                    grad_max=max(grad_max,float(torch.sqrt(sum(p.grad.square().sum() for p in online.parameters()))))
            total_loss+=float(loss.detach())*len(ids)
            q_abs=max(q_abs,float(q.detach().abs().max()));target_abs=max(target_abs,float(y.abs().max()));steps+=1
        validation=learned(runtime,va,2000,Policy(online));summary=validation['summary']
        primary=summary['timely_boundary']['micro_f1'] or 0.;k=key(summary)
        improved=k>best_key;constrained=feasible(summary) and k>constrained_key
        row={'epoch':epoch,'steps':steps,'loss':total_loss/n,'max_abs_q':q_abs,'max_abs_target':target_abs,
             'validation':summary,'selected':improved,'constrained_selected':constrained,
             'gradient_norm_max_sampled':grad_max,'diagnostics':diagnostics(online,target,buffer),
             'seconds':time.monotonic()-epoch_start}
        history.append(row)
        with (folder/'training.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        saved={'online':online.state_dict(),'target':target.state_dict(),'optimizer':optimizer.state_dict(),
               'config':config,'epoch':epoch,'steps':steps,'validation':summary,
               'torch_rng':torch.get_rng_state(),'shuffle_rng':generator.get_state()}
        torch.save(saved,folder/f'epoch_{epoch:02d}.pt');torch.save(saved,folder/'last.pt')
        if improved:
            best_key=k;torch.save(saved,folder/'best.pt');write(folder/'best_validation.json',validation)
        if constrained:
            constrained_key=k;torch.save(saved,folder/'best_constrained.pt');write(folder/'best_constrained_validation.json',validation)
        if primary>best_primary:best_primary=primary;bad=0
        else:bad+=1
        print(f'c={coefficient} seed={seed} pilot={pilot} epoch={epoch} loss={row["loss"]:.8f} val={primary:.8f} mean={summary["mean_frame_delay_ms"]:.1f} p95={summary["p95_frame_delay_ms"]:.1f} actions={summary["actions"]} selected={improved} stale={bad}',flush=True)
        if bad>=config['patience']:break
    result={'epochs':len(history),'steps':steps,'transitions':n,'seconds':time.monotonic()-start_run,
            'best_key':list(best_key),'constrained_key':list(constrained_key) if constrained_key[0]>-float('inf') else None,
            'best_checkpoint_sha256':sha(folder/'best.pt'),'early_stopped':bad>=config['patience'],'history':history}
    write(folder/'complete.json',result);return result


def compare_original(new_folder,old_folder,label):
    old=read(old_folder/'complete.json');new=read(new_folder/'complete.json')
    assert old['epochs']==new['epochs'] and old['steps']==new['steps']
    errors={}
    for name in ('loss','max_abs_q','max_abs_target'):
        errors[name]=max(abs(a[name]-b[name]) for a,b in zip(old['history'],new['history']))
        assert errors[name]<=1e-7,(name,errors[name])
    for a,b in zip(old['history'],new['history']):
        for name in a['validation']:
            if name.startswith('controller_'):continue
            assert a['validation'][name]==b['validation'][name], (a['epoch'],name)
        assert a['selected']==b['selected']
    weights={}
    for filename in ('best.pt','last.pt'):
        a=torch.load(old_folder/filename,map_location='cpu',weights_only=False)
        b=torch.load(new_folder/filename,map_location='cpu',weights_only=False)
        assert a['epoch']==b['epoch']
        weights[filename]={k:max(float((a[k][p]-b[k][p]).abs().max()) for p in a[k]) for k in ('online','target')}
        assert all(v<=1e-7 for v in weights[filename].values())
        assert torch.equal(a['shuffle_rng'],b['shuffle_rng'])
    result={'status':'pass','epochs':old['epochs'],'max_training_metric_errors':errors,'max_weight_errors':weights,
            'validation_metrics_actions_delays_bytes':'exactly equal; exclude wall-clock controller timings'}
    write(OUT/(label+'.json'),result);return result
