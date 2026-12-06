"""One-step counterfactual branches along diverse complete recording histories."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from .core import Environment, baseline_action, utility
from .data import CONFIG, OUT, write_json
from .evaluate import clip_result, aggregate
from score_usb_traces import score


def behavior_action(env,name,rng):
    mask=env.mask()
    if name=='report':return 0
    if name=='random':return int(rng.choice(np.flatnonzero(mask)))
    if name.startswith('refine'):
        target=int(name[6:])
        return 2 if env.frame>=target and mask[2] else 0
    action=baseline_action(env,'adaptive',200 if name=='guarded' else 0)
    return action if mask[action] else 0


def generate(runtime,records,deadline,rho,folder,progress=print):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    totals=Counter(); coverage=Counter()
    expected_meta={'deadline':deadline,'rho':rho,'config':CONFIG,
                   'split_sha256':hashlib.sha256((OUT/'splits.json').read_bytes()).hexdigest(),
                   'provenance_sha256':hashlib.sha256((OUT/'provenance.json').read_bytes()).hexdigest(),
                   'partition':'train','recordings':records,
                   'format':'npz per recording; row arrays; behavior IDs index config.behaviors; histories uint64',
                   'counts_order':['tp','fp','fn'],'terminal_next_state':'zeros; empty next mask'}
    if (folder/'metadata.json').exists():
        assert json.loads((folder/'metadata.json').read_text())==expected_meta
    else:write_json(folder/'metadata.json',expected_meta)
    for ri,record in enumerate(records):
        path=folder/(record['filename']+'.npz')
        stats_path=path.with_suffix('.json')
        if path.exists() and stats_path.exists():
            saved=json.loads(stats_path.read_text());totals.update(saved['actions']);coverage.update(saved['coverage']);continue
        rows=[];counts=Counter();cov=Counter();episodes=[]
        stable=int.from_bytes(hashlib.sha256(record['filename'].encode()).digest()[:4],'little')
        with runtime.clip(record) as clip:
            for bi,name in enumerate(CONFIG['behaviors']):
                seed=CONFIG['seed']+deadline+stable+bi
                rng=np.random.default_rng(seed)
                env=Environment(clip,runtime.labels[record['filename']],runtime.timing,deadline,rho)
                while not env.done:
                    state,mask=env.observation(),env.mask()
                    snapshot=env.snapshot();history=env.history_id()
                    follow=behavior_action(env,name,rng)
                    prefix=[env.arrived,env.refined]
                    before_budget=env.budget-env.bytes
                    first,available,lifetime=env.interval()
                    for action in np.flatnonzero(mask):
                        env.restore(snapshot)
                        ns,reward,done,nm,info=env.step(int(action))
                        row={'state':state,'mask':mask,'action':int(action),'reward':reward,
                             'next_state':ns,'next_mask':nm,'done':done,'behavior':bi,'seed':seed,
                             'history':history,'next_history':env.history_id(),'prefix':prefix,
                             'next_prefix':[env.arrived,env.refined],'budget_before':before_budget,
                             'budget_after':env.budget-env.bytes,'pcm_first':first,'pcm_available':available,
                             'pcm_lifetime_ms':lifetime,**info}
                        rows.append(row);counts[str(action)]+=1
                        cov[f'action{action}/post_refine{prefix[1]>=0}/queue_gt_batch{state[55]>1}']+=1
                    env.restore(snapshot)
                    env.step(follow)
                final_counts=score(env.trace(),env.labels,deadline)['timely_boundary'][0]
                assert env.counts==final_counts
                assert np.isclose(env.boundary_sum,utility(final_counts,rho)-env.initial_utility,atol=1e-8)
                episodes.append({'behavior':name,'reward':env.reward_sum,'boundary_reward':env.boundary_sum,
                                 'counts':dict(final_counts),'bytes':env.bytes,'requests':env.requests})
        arrays={}
        for key in rows[0]:
            dtype=(np.float32 if key in ('state','next_state','reward','boundary_reward','delay_cost','bytes_cost')
                   else np.bool_ if key in ('mask','next_mask','done','pcm_available')
                   else np.uint64 if key in ('history','next_history','seed')
                   else np.float64 if key in ('before_ms','finalization_ms','duration_ms','extra_delay_ms','pcm_lifetime_ms')
                   else np.int32)
            arrays[key]=np.array([r[key] for r in rows],dtype=dtype)
        assert np.isfinite(arrays['state']).all() and np.isfinite(arrays['reward']).all()
        assert arrays['mask'][np.arange(len(rows)),arrays['action']].all()
        assert not arrays['next_mask'][arrays['done']].any()
        assert not arrays['next_state'][arrays['done']].any()
        assert arrays['next_mask'][~arrays['done']].any(1).all()
        visited=set(arrays['history'].tolist())
        for action in (0,1,2):
            selected=(arrays['action']==action)&~arrays['done']
            supported=sum(int(h) in visited for h in arrays['next_history'][selected])
            cov[f'successor_action{action}_supported']+=supported
            cov[f'successor_action{action}_total']+=int(selected.sum())
        np.savez_compressed(path,**arrays)
        write_json(stats_path,{'record':record,'rows':len(rows),'actions':dict(counts),'coverage':dict(cov),'episodes':episodes})
        totals.update(counts);coverage.update(cov)
        if (ri+1)%10==0 or ri==len(records)-1:
            progress(f'experiences {deadline}: {ri+1}/{len(records)}, {sum(totals.values())} transitions')
    summary={'recordings':len(records),'transitions':sum(totals.values()),'actions':dict(totals),'coverage':dict(coverage)}
    write_json(folder/'summary.json',summary)
    return summary


def headroom(runtime,records,deadline,rho):
    """Best of REPORT and ONE legal optional action at every tenth REPORT-path frame.

    Continuation is immediate REPORT. Full delays, contention, budget, and
    original scorer are included. Per-clip outcome labels choose the candidate.
    This is a privileged restricted search, NOT an optimal control solution.
    """
    baseline=[];oracle=[];search=[]
    for record in records:
        with runtime.clip(record) as clip:
            env=Environment(clip,runtime.labels[record['filename']],runtime.timing,deadline,rho,rewards=False)
            snapshots=[]
            while not env.done:
                if env.frame % CONFIG['oracle_frame_stride']==0:
                    snapshots.append(env.snapshot())
                env.step(0)
            base=clip_result(record,env.trace(),env.delays,env.actions,env.bytes,env.labels,deadline)
            baseline.append(base);best=base;chosen=None;tested=0
            def rank(r):
                m=r['metrics']['timely_boundary']
                return (m['micro_f1'] or 0.,-np.mean(r['delays_ms']),-r['pcm_bytes'])
            for snapshot in snapshots:
                for action in (1,2):
                    env.restore(snapshot)
                    if not env.mask()[action]:continue
                    env.step(action)
                    while not env.done:env.step(0)
                    tested+=1
                    result=clip_result(record,env.trace(),env.delays,env.actions,env.bytes,env.labels,deadline)
                    if rank(result)>rank(best):best=result;chosen=[snapshot['frame'],action]
            oracle.append(best);search.append({'filename':record['filename'],'candidates':tested,'chosen':chosen})
    return {'search':'one optional action on every tenth REPORT-path frame; then REPORT; includes no-action candidate',
            'partition':'train','baseline':aggregate(baseline,deadline),'oracle':aggregate(oracle,deadline),
            'choices':search,'baseline_clips':baseline,'oracle_clips':oracle}
