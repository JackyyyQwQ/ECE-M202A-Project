"""Supervised relative-return regression with frozen-policy KL preservation."""
import time
from .common import *
from .generate import load_buffer


def loss_terms(q,anchor,advantage,mask,base):
    delta=q-q.gather(1,base[:,None]);keep=mask.clone();keep.scatter_(1,base[:,None],False)
    raw=nn.functional.smooth_l1_loss(delta,advantage,reduction='none',beta=CONFIG['huber_beta'])
    supervised=((raw*keep).sum(1)/keep.sum(1).clamp_min(1)).mean()
    temperature=CONFIG['temperature']
    # Finite floor avoids 0 * -inf in the masked KL expression.
    p=nn.functional.softmax((anchor/temperature).masked_fill(~mask,-1e9),dim=1)
    logp=nn.functional.log_softmax((anchor/temperature).masked_fill(~mask,-1e9),dim=1)
    logq=nn.functional.log_softmax((q/temperature).masked_fill(~mask,-1e9),dim=1)
    kl=(p*(logp-logq)).sum(1).mean()
    return supervised+CONFIG['regularization_weight']*kl,supervised,kl


def evaluate(runtime,records,model,allow_refine=True):
    policy=Policy(model,allow_refine);clips=[final.replay_one(runtime,r,policy) for r in records]
    return {'summary':final.summarize(clips),'clips':clips}


def fit(runtime,folder,target_folder,records,checkpoint,seed,pilot=False):
    if (folder/'complete.json').exists():return read(folder/'complete.json')
    folder.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1);torch.manual_seed(seed);np.random.seed(seed)
    model=model_at(checkpoint);anchor=copy.deepcopy(model).requires_grad_(False)
    optimizer=torch.optim.Adam(model.parameters(),lr=CONFIG['lr'],weight_decay=CONFIG['weight_decay'])
    buffer=load_buffer(target_folder,records);n=len(buffer['state'])
    x=torch.from_numpy(buffer['state']);m=torch.from_numpy(buffer['mask']);a=torch.from_numpy(buffer['base_action']);y=torch.from_numpy(buffer['advantage'].astype(np.float32))
    with torch.inference_mode():oldq=torch.cat([anchor(b) for b in x.split(4096)])
    assert torch.equal(oldq.masked_fill(~m,-torch.inf).argmax(1),a),'Base actions do not match continuation'
    gen=torch.Generator().manual_seed(seed);retained=np.flatnonzero(buffer['retained']);fresh=np.flatnonzero(~buffer['retained'])
    val_records=partitions()['validation'];initial=evaluate(runtime,val_records,model)
    write(folder/'initial_validation.json',initial)
    config={**CONFIG,'seed':seed,'pilot':pilot,'training_recordings':len(records),'states':n,
            'initial_checkpoint':str(checkpoint.relative_to(ROOT)),'initial_sha256':sha(checkpoint),
            'targets':str(target_folder.relative_to(ROOT))}
    write(folder/'config.json',config)
    best={};bestkeys={};history=[];stale=0;bestf=-np.inf
    limit=CONFIG['pilot_epochs'] if pilot else CONFIG['full_epochs']
    for epoch in range(1,limit+1):
        start=time.monotonic();totals=np.zeros(3);samples=0;maxgrad=0.;model.train()
        if len(retained) and len(fresh):
            # Fixed 75/25 replay mixture; all labels use this round's continuation.
            order=torch.randperm(len(fresh),generator=gen);batches=[]
            for j in range(0,len(order),192):
                f=torch.from_numpy(fresh)[order[j:j+192]];r=torch.from_numpy(retained)[torch.randint(len(retained),(max(1,len(f)//3),),generator=gen)]
                batches.append(torch.cat((f,r)))
        else:batches=torch.randperm(n,generator=gen).split(CONFIG['batch_size'])
        for ids in batches:
            q=model(x[ids]);terms=loss_terms(q,oldq[ids],y[ids],m[ids],a[ids]);loss=terms[0]
            assert torch.isfinite(loss) and torch.isfinite(q).all()
            optimizer.zero_grad(set_to_none=True);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),CONFIG['gradient_clip_norm']);assert torch.isfinite(norm)
            maxgrad=max(maxgrad,float(norm));optimizer.step()
            totals+=np.array([float(v.detach()) for v in terms])*len(ids);samples+=len(ids)
        validation=evaluate(runtime,val_records,model);summary=validation['summary']
        with torch.inference_mode():
            q=torch.cat([model(b) for b in x.split(4096)]);chosen=q.masked_fill(~m,-torch.inf).argmax(1)
            gain=y.gather(1,chosen[:,None]).squeeze();changes=chosen!=a
            diag={'state_change_fraction':float(changes.float().mean()),'mean_target_advantage_of_choice':float(gain.mean()),
                  'improving_changes':int((changes&(gain>1e-8)).sum()),'harmful_changes':int((changes&(gain<-1e-8)).sum()),
                  'neutral_changes':int((changes&(gain.abs()<=1e-8)).sum()),'max_abs_score':float(q.abs().max()),
                  'weight_L2_from_round_start':float(torch.sqrt(sum(((p-v)**2).sum() for p,v in zip(model.parameters(),anchor.parameters()))))}
        row={'epoch':epoch,'loss':float(totals[0]/samples),'supervised_loss':float(totals[1]/samples),'KL':float(totals[2]/samples),
             'max_gradient_norm_before_clip':maxgrad,'seconds':time.monotonic()-start,'validation':summary,'training_diagnostics':diag}
        history.append(row);write(folder/'training.json',history);write(folder/f'epoch_{epoch}_validation.json',validation)
        checkpoint_data={'online':model.state_dict(),'optimizer':optimizer.state_dict(),'epoch':epoch,'seed':seed,'config':config,'validation':summary}
        torch.save(checkpoint_data,folder/f'epoch_{epoch}.pt')
        for selector in ('constrained','unconstrained'):
            if selector=='constrained' and not feasible(summary):continue
            key=selection_key(summary)
            if selector not in bestkeys or key>bestkeys[selector]:
                bestkeys[selector]=key;best[selector]={'epoch':epoch,'summary':summary,'checkpoint':str((folder/f'best_{selector}.pt').relative_to(ROOT))}
                torch.save(checkpoint_data,ROOT/best[selector]['checkpoint'])
        f=summary['timely_boundary']['micro_f1'] if feasible(summary) else -np.inf
        if f>bestf:bestf=f;stale=0
        else:stale+=1
        print('fit',str(folder.relative_to(OUT)),epoch,'loss',row['loss'],'F1',summary['timely_boundary']['micro_f1'],
              'delay',summary['mean_frame_delay_ms'],summary['p95_frame_delay_ms'],'requests',summary['requests'],flush=True)
        if stale>=CONFIG['patience']:break
    selected=best.get('constrained',best['unconstrained'])
    diagnostic_result=evaluate(runtime,diagnostic(),model_at(ROOT/selected['checkpoint']))
    write(folder/'selected_diagnostic_train.json',diagnostic_result)
    result={'selectors':best,'selected_updated':selected,'epochs':len(history),'initial_summary':initial['summary'],
        'diagnostic_summary':diagnostic_result['summary'],'checkpoint_sha256':sha(ROOT/selected['checkpoint'])}
    write(folder/'complete.json',result);return result
