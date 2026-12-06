"""Predeclared 190-input representation ablation; primary V2 labels remain fixed."""
from pathlib import Path
import sys
import json
import time
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from learned_controller_v2.config import OUT, CONFIG, DEADLINE, RHO, read, write_json, sha, log, partitions, preservation_audit
from learned_controller_v2.policy import Backbone, predictions
from learned_controller_v2.tables import load_tables, evaluate_lookup, finish_result
from learned_controller_v2.training import regression_metrics, choice_diagnostics
from learned_controller_v2.checks import same_outcome
from learned_controller_v1.core import Environment
from learned_controller_v1.data import FrozenRuntime
from learned_controller_v1.evaluate import aggregate, paired_bootstrap
from replay_controller_eval import FIRST,STRIDE,RATE

ABL=OUT/'ablations/input190'


def model_for(kind):
    return nn.Sequential(nn.Linear(190,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,1 if kind=='A' else 2))


def extra_features(compact,frames,scaler):
    standardized=(compact-scaler['mean'])/scaler['std']
    elapsed=((FIRST+np.asarray(frames)*STRIDE)/RATE/10).astype(np.float32)
    return np.column_stack((standardized,elapsed)).astype(np.float32)


def prepare_features(runtime,tables):
    raw={}
    for part,items in tables.items():
        raw[part]=[]
        for arrays,table in items:
            with runtime.clip(table['record']) as clip:
                assert (arrays['frame']<arrays['prefix'][:,0]*5).all()
                compact=torch.cat(clip.batches).numpy()[arrays['frame']].copy()
            raw[part].append(compact)
    fit=np.concatenate([x[a['candidate_frame']] for x,(a,_) in zip(raw['train'],tables['train'])])
    mean=fit.mean(0,dtype=np.float64).astype(np.float32)
    std=np.maximum(fit.std(0,dtype=np.float64),1e-6).astype(np.float32)
    scaler={'mean':mean,'std':std}
    np.savez(ABL/'scaler.npz',**scaler)
    write_json(ABL/'scaler_provenance.json',{'partition':'train','rows':len(fit),'dimension':128,'epsilon':1e-6,
               'fit_weighting':'each legal training candidate once','original_61_features':'unchanged',
               'elapsed_time':'(FIRST + frame*STRIDE)/RATE / fixed 10 seconds; no recording duration',
               'scaler_sha256':sha(ABL/'scaler.npz')})
    for part,items in tables.items():
        folder=ABL/'features'/part;folder.mkdir(parents=True,exist_ok=True)
        for compact,(arrays,table) in zip(raw[part],items):
            extra=extra_features(compact,arrays['frame'],scaler)
            arrays['gate_state']=np.column_stack((arrays['state'],extra)).astype(np.float32)
            assert arrays['gate_state'].shape[1]==190
            assert np.array_equal(arrays['gate_state'][:,:61],arrays['state'])
            np.savez_compressed(folder/(table['record']['filename']+'.npz'),appended=extra,frame=arrays['frame'])
    return scaler


def scores_for(model,items,kind):
    outputs=[];scores=[]
    for arrays,_ in items:
        y,g=predictions(model,arrays['gate_state'][arrays['candidate_frame']],kind)
        outputs.append(y);scores.append(g)
    return outputs,scores


def targets_for(items,part,kind):
    if kind=='A':return [a['g'][:,None].astype(np.float32) for a,_ in items]
    targets=[]
    for _,table in items:
        with np.load(OUT/'targets_B'/part/(table['record']['filename']+'.npz')) as z:
            targets.append(z['targets'].copy())
    return targets


def fit(kind,seed,tables):
    folder=ABL/kind/str(seed);folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return
    torch.manual_seed(seed);np.random.seed(seed);torch.set_num_threads(1)
    model=model_for(kind);optimizer=torch.optim.Adam(model.parameters(),lr=CONFIG['lr'])
    x=torch.from_numpy(np.concatenate([a['gate_state'][a['candidate_frame']] for a,_ in tables['train']]))
    y=torch.from_numpy(np.concatenate(targets_for(tables['train'],'train',kind)))
    vy=np.concatenate(targets_for(tables['validation'],'validation',kind))
    config={**CONFIG,'inputs':190,'kind':kind,'seed':seed,'scaler_sha256':sha(ABL/'scaler.npz'),
            'target_identity':'same as primary 61-input A/B, including the frozen primary A continuation for B',
            'ablation_protocol_sha256':sha(ABL/'protocol.json')}
    write_json(folder/'config.json',config)
    generator=torch.Generator().manual_seed(seed);best=(-float('inf'),)*4;primary=-float('inf');stale=0;history=[]
    start=time.monotonic()
    for epoch in range(1,CONFIG['max_epochs']+1):
        model.train();total=0.;order=torch.randperm(len(x),generator=generator)
        for offset in range(0,len(x),CONFIG['batch_size']):
            ids=order[offset:offset+CONFIG['batch_size']]
            loss=nn.functional.mse_loss(model(x[ids]),y[ids]);assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
            total+=float(loss.detach())*len(ids)
        model.eval();outputs,scores=scores_for(model,tables['validation'],kind);grid=[]
        for i,threshold in enumerate(CONFIG['thresholds']):
            result=evaluate_lookup(tables['validation'],scores,threshold);s=result['summary']
            key=(s['timely_boundary']['micro_f1'],-s['mean_frame_delay_ms'],-s['pcm_bytes'],i)
            grid.append((key,threshold,result))
        key,threshold,result=max(grid,key=lambda r:r[0])
        row={'epoch':epoch,'train_mse':total/len(x),'validation_regression':regression_metrics(vy,np.concatenate(outputs)),
             'validation':result['summary'],'threshold':threshold,'selected':key>best,
             'grid':[{'threshold':t,'summary':r['summary']} for _,t,r in grid]}
        history.append(row)
        with (folder/'training.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        checkpoint={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'kind':kind,'seed':seed,'epoch':epoch,
                    'threshold':threshold,'config':config,'torch_rng':torch.get_rng_state(),'shuffle_rng':generator.get_state()}
        torch.save(checkpoint,folder/'last.pt')
        if key>best:
            best=key;torch.save(checkpoint,folder/'best.pt');write_json(folder/'best_validation.json',result)
            write_json(folder/'selected_diagnostics.json',{'regression':row['validation_regression'],
                         'decisions':choice_diagnostics(result,tables['validation'])})
        if key[0]>primary:primary=key[0];stale=0
        else:stale+=1
        log(f'190-{kind} seed{seed} epoch{epoch}: MSE {row["train_mse"]:.5f}, val {key[0]:.5f}, threshold {threshold}, selected {row["selected"]}, stale {stale}')
        if stale>=CONFIG['patience']:break
    write_json(folder/'complete.json',{'epochs':len(history),'seconds':time.monotonic()-start,'best_key':list(best),
               'history':history,'best_checkpoint_sha256':sha(folder/'best.pt')})


def load_model(kind,seed):
    saved=torch.load(ABL/kind/str(seed)/'best.pt',map_location='cpu',weights_only=False)
    model=model_for(kind);model.load_state_dict(saved['model']);model.eval()
    return model,saved


def direct(runtime,records,backbone,model,kind,threshold,scaler,overhead=0.):
    clips=[]
    for record in records:
        with runtime.clip(record) as clip:
            env=Environment(clip,runtime.labels[record['filename']],runtime.timing,DEADLINE,RHO)
            actions=[];durations=[]
            while not env.done:
                tick=time.perf_counter_ns();state,mask=env.observation(),env.mask()
                refine=False
                if mask[2] and threshold is not None:
                    assert env.frame<env.arrived*5 and env.refined==-1
                    block,index=divmod(env.frame,5)
                    compact=clip.batches[block][index].numpy()[None]
                    extra=extra_features(compact,np.array([env.frame]),scaler)
                    inputs=np.column_stack((state[None],extra)).astype(np.float32)
                    _,g=predictions(model,inputs,kind);refine=bool(g[0]>threshold)
                action=2 if refine else backbone(state,mask)
                durations.append((time.perf_counter_ns()-tick)/1e6)
                env.step(action,overhead_ms=overhead);actions.append(action)
            clips.append(finish_result(env,record,actions,durations))
    return {'summary':aggregate(clips,DEADLINE),'clips':clips,'charged_observation_selection_ms':overhead}


def main():
    ABL.mkdir(parents=True,exist_ok=True)
    protocol={'reason':'primary 61-input A/B do not improve validation F1 despite full-training oracle headroom; weak sign/rank prediction motivates the design-approved representation test',
              'inputs':190,'fixed_primary_comparison_sha256':sha(OUT/'validation_comparison.json'),
              'new_inputs':'128 current dequantized compact features standardized on training eligible candidates; elapsed current frame start / fixed 10 seconds',
              'unchanged':'same A/B labels, primary A continuation, splits, reward, backbone, hidden sizes, optimizer, epochs, thresholds and selection',
              'seeds':'2026 primary; 2027/2028 only under original promising rule',
              'source_sha256':sha(__file__)}
    if (ABL/'protocol.json').exists():assert read(ABL/'protocol.json')==protocol
    else:write_json(ABL/'protocol.json',protocol)
    parts=partitions();tables={p:load_tables(p,r) for p,r in parts.items()}
    runtime=FrozenRuntime();backbone=Backbone();scaler=prepare_features(runtime,tables)
    references={'backbone':read(OUT/'validation_backbone_direct.json'),
                'report':read(OUT/'validation_legacy_baselines.json')['report'],
                'guarded-no-pcm':read(OUT/'validation_legacy_baselines.json')['guarded-no-pcm'],
                'matched-guarded':read(OUT/'validation_matched_guarded-no-pcm.json')}
    comparison={};selected={};repeat={}
    for kind in ('A','B'):
        fit(kind,2026,tables)
        result=read(ABL/kind/'2026/best_validation.json')['summary']
        gain=result['timely_boundary']['micro_f1']-references['backbone']['summary']['timely_boundary']['micro_f1']
        promising=gain>=.001 and result['actions'].get('REFINE',0)>0
        repeat[kind]={'repeat':promising,'gain':gain,'rule':CONFIG['promising_repeat_rule']}
        seeds=[2026]+(CONFIG['repeat_seeds'] if promising else [])
        for seed in seeds:
            fit(kind,seed,tables);folder=ABL/kind/str(seed);model,saved=load_model(kind,seed)
            nominal=direct(runtime,parts['validation'],backbone,model,kind,saved['threshold'],scaler)
            for a,b in zip(nominal['clips'],read(folder/'best_validation.json')['clips']):same_outcome(a,b)
            overhead=nominal['summary']['controller_p95_ms']
            timed=direct(runtime,parts['validation'],backbone,model,kind,saved['threshold'],scaler,overhead)
            write_json(folder/'validation_direct.json',nominal);write_json(folder/'validation_overhead.json',timed)
            tr_outputs,tr_scores=scores_for(model,tables['train'],kind)
            tr_result=evaluate_lookup(tables['train'],tr_scores,saved['threshold'])
            write_json(folder/'training_diagnostics.json',{'regression':regression_metrics(np.concatenate(targets_for(tables['train'],'train',kind)),np.concatenate(tr_outputs)),
                         'decisions':choice_diagnostics(tr_result,tables['train']),'summary':tr_result['summary']})
            name=f'V2-{kind}-190-seed{seed}'
            for suffix,results in [('',nominal),('-overhead',timed)]:
                comparison[name+suffix]={**results['summary'],**{'paired_vs_'+key:paired_bootstrap(ref,results) for key,ref in references.items()}}
            selected[name]={'epoch':saved['epoch'],'threshold':saved['threshold'],'checkpoint_sha256':sha(folder/'best.pt'),
                            'observation_selection_p95_ms':overhead,'lookup_equals_replay':True,'primary':seed==2026}
    write_json(ABL/'comparison.json',comparison);write_json(ABL/'selected_settings.json',selected)
    write_json(ABL/'repeat_seed_decisions.json',repeat)
    # Audit scaler and unchanged original features from saved per-recording appended arrays.
    validation_sources={r['source_id'] for r in parts['validation']}
    assert not validation_sources & {r['source_id'] for r in parts['train']}
    assert all(np.array_equal(a['state'],a['gate_state'][:,:61]) and np.isfinite(a['gate_state']).all() for items in tables.values() for a,_ in items)
    assert read(OUT/'targets_B/train/metadata.json')['continuation_checkpoint_sha256']==sha(OUT/'A/2026/best.pt')
    preservation_audit()
    write_json(ABL/'complete.json',{'status':'pass','labels_unchanged':True,'primary_61_inputs_unchanged':True,
               'compact_scaler_training_only':True,'elapsed_divisor_seconds':10,'causal_current_feature_visibility_asserted':True,
               'all_selected_lookup_matches_direct_validation':True,'internal_test_evaluated':False,
               'train_candidates':sum(len(a['g']) for a,_ in tables['train']),
               'validation_candidates':sum(len(a['g']) for a,_ in tables['validation'])})
    log('190-input ablation complete; original targets and primary results preserved')


if __name__=='__main__':main()
