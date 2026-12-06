"""Independent replay of refreshed visited, retrieved and retained-history targets."""
from .common import *


def main():
    runtime=Runtime();count=0;maxerror=0.;details=[]
    for seed in SEEDS:
        folder=OUT/f'targets/round2/{seed}'
        if not folder.exists():continue
        # Pick the first available diagnostic record, without target/benefit selection.
        record=next(r for r in diagnostic() if (folder/(r['filename']+'.npz')).exists())
        p=folder/(record['filename']+'.npz');info=read_gzip(p.with_suffix('.json.gz'))
        with np.load(p) as z:arrays={k:z[k] for k in z.files}
        model=model_at(ROOT/info['checkpoint']);policy=Policy(model)
        selected=[]
        for kind in ('visited','post_REFINE','retained'):
            i=next((i for i,r in enumerate(info['rows']) if r['kind']==kind),None)
            if i is not None:selected.append(i)
        with runtime.clip(record) as clip:
            for i in selected:
                row=info['rows'][i]
                for action in np.flatnonzero(arrays['mask'][i]):
                    env=Environment(clip,runtime.labels[record['filename']],runtime.timing,2000,RHO,rewards=True)
                    actions=[];total=0.
                    for a in row['prefix']:
                        _,old,_,_,step=env.step(a);actions.append(a);total+=old+.015*step['extra_delay_ms']/320
                    assert fingerprint(env,actions)==row['fingerprint']
                    assert np.array_equal(env.observation(),arrays['state'][i]) and np.array_equal(env.mask(),arrays['mask'][i])
                    assert policy(env)==arrays['base_action'][i]
                    a=int(action)
                    while not env.done:
                        _,old,_,_,step=env.step(a);actions.append(a);total+=old+.015*step['extra_delay_ms']/320
                        if not env.done:a=policy(env)
                    actual=finish(env,record,actions);expected=info['outcomes'][row['outcome_indices'][action]]
                    same(actual,expected);error=abs(total-arrays['returns'][i,action]);maxerror=max(error,maxerror);assert error<1e-8
                    count+=1;details.append({'seed':seed,'kind':row['kind'],'frame':len(row['prefix']),'action':int(action),'filename':record['filename']})
    write(OUT/'refresh_checks.json',{'status':'pass','complete_target_replays':count,'max_step_telescoping_error':maxerror,
        'checked_actual_updated_policy_continuations':True,'cases':details})
    print('Refresh checks passed',count,maxerror,flush=True)


if __name__=='__main__':main()
