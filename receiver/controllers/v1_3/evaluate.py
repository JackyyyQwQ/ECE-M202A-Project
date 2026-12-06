"""Complete deterministic policy evaluation and bounded fresh decision diagnostics."""
from .common import *
from .train import evaluate
from .generate import branch,snap
from learned_controller_v1_1.analyze import summary_row


def useful(on,off):
    totals=np.array([on['summary']['timely_boundary'][k] for k in ('tp','fp','fn')]);rows=[]
    for a,b in zip(on['clips'],off['clips']):
        assert a['filename']==b['filename']
        if not a['requests']:continue
        delta=np.array([a['metrics']['timely_boundary'][k]-b['metrics']['timely_boundary'][k] for k in ('tp','fp','fn')])
        gain=final.f1(totals)-final.f1(totals-delta)
        rows.append({'filename':a['filename'],'request':a['requests'][0],'delta_counts':delta.tolist(),
            'pooled_validation_f1_gain':gain,'return_gain':components(a,read(data.OUT/'provenance.json')['timing'])['return']-components(b,read(data.OUT/'provenance.json')['timing'])['return']})
    return {'requests':len(rows),'useful':sum(r['pooled_validation_f1_gain']>1e-12 for r in rows),
        'harmful':sum(r['pooled_validation_f1_gain']<-1e-12 for r in rows),
        'neutral':sum(abs(r['pooled_validation_f1_gain'])<=1e-12 for r in rows),
        'precision':sum(r['pooled_validation_f1_gain']>1e-12 for r in rows)/len(rows) if rows else None,'rows':rows}


def decision_diagnostic(runtime,checkpoint,parent,folder):
    path=folder/'decision_diagnostic.json'
    if path.exists():return read(path)
    policy=Policy(model_at(checkpoint),cache=True);old=Policy(model_at(parent),cache=True);rows=[]
    records=partitions()['validation'][:16]
    for record in records:
        policy.cache.clear();old.cache.clear()
        with runtime.clip(record) as clip:
            env=Environment(clip,runtime.labels[record['filename']],runtime.timing,2000,rewards=False)
            actions=[];states=[]
            while not env.done:
                a=policy(env)
                if env.frame%10==0 or a==2:states.append((snap(env,actions),a,old(env),env.mask().copy()))
                env.step(a);actions.append(a)
            original_outcome=finish(env,record,actions)
            for s,chosen,parent_action,mask in states:
                outcomes=[None]*3
                for a in np.flatnonzero(mask):outcomes[a]=original_outcome if a==chosen else branch(env,record,s,int(a),policy)
                returns=[None if o is None else o['components']['return'] for o in outcomes]
                best=max(v for v in returns if v is not None)
                rw=max(v for a,v in enumerate(returns[:2]) if v is not None)
                rows.append({'filename':record['filename'],'frame':s['snapshot']['frame'],'fingerprint':s['fingerprint'],
                    'refined':s['snapshot']['refined'],'mask':mask.tolist(),'action':chosen,'parent_action':parent_action,
                    'returns':returns,'advantage_over_parent_action':returns[chosen]-returns[parent_action],
                    'regret':best-returns[chosen],'beneficial_request':chosen==2 and returns[2]>rw+1e-10,
                    'missed_refinement':chosen!=2 and returns[2] is not None and returns[2]>rw+1e-10})
    changed=[r for r in rows if r['action']!=r['parent_action']];requests=[r for r in rows if r['action']==2]
    result={'records':records,'sampling':'first16 validation recordings; every tenth visited frame plus every actual REFINE; diagnostic only',
        'continuation_sha256':sha(checkpoint),'parent_sha256':sha(parent),'rows':rows,
        'summary':{'states':len(rows),'post_refinement_states':sum(r['refined']>=0 for r in rows),'changed_actions':len(changed),
            'improved_changes':sum(r['advantage_over_parent_action']>1e-10 for r in changed),
            'harmful_changes':sum(r['advantage_over_parent_action']<-1e-10 for r in changed),
            'mean_complete_return_advantage':float(np.mean([r['advantage_over_parent_action'] for r in rows])),
            'mean_regret':float(np.mean([r['regret'] for r in rows])),
            'requests':len(requests),'beneficial_requests':sum(r['beneficial_request'] for r in requests),
            'beneficial_return_precision':sum(r['beneficial_request'] for r in requests)/len(requests) if requests else None,
            'sampled_missed_refinement':sum(r['missed_refinement'] for r in rows)}}
    write(path,result);return result


def main():
    completed=read(OUT/'complete.json');runtime=Runtime();manifest=[]
    for rnd in (1,2):
        results=completed[f'round{rnd}'];scope=completed[f'round{rnd}_scope']
        for seed,result in zip(SEEDS,results):
            parent=CHECKPOINT if rnd==1 else ROOT/completed['round1'][SEEDS.index(seed)]['selected_updated']['checkpoint']
            for selector,item in result['selectors'].items():
                checkpoint=ROOT/item['checkpoint'];folder=OUT/f'evaluation/round{rnd}/{seed}/{selector}'
                for allow in (True,False):
                    path=folder/('on.json' if allow else 'off.json')
                    if not path.exists():write(path,evaluate(runtime,partitions()['validation'],model_at(checkpoint),allow))
                on,off=read(folder/'on.json'),read(folder/'off.json');write(folder/'useful_requests.json',useful(on,off))
                if selector=='constrained' or 'constrained' not in result['selectors']:
                    decision_diagnostic(runtime,checkpoint,parent,folder)
                    records=partitions()['train'] if scope=='full' else diagnostic()
                    if not (folder/'train.json').exists():write(folder/'train.json',evaluate(runtime,records,model_at(checkpoint)))
                manifest.append({'round':rnd,'scope':scope,'seed':seed,'selector':selector,'epoch':item['epoch'],
                    'checkpoint':item['checkpoint'],'checkpoint_sha256':sha(checkpoint),'folder':str(folder.relative_to(ROOT)),
                    'parent':str(parent.relative_to(ROOT)),'parent_sha256':sha(parent)})
                print('evaluated',rnd,seed,selector,on['summary']['timely_boundary']['micro_f1'],flush=True)
    write(OUT/'evaluation_manifest.json',manifest)


if __name__=='__main__':main()
