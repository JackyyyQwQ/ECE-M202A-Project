"""Account for measured validation CPU variation without refitting/selecting."""
from .core import *
from .evaluate import load_model


def sensitivity():
    observed={mode:[] for mode in ('entropy','margin','classifier')}
    for mode in observed:
        for p in (OUT/'replays').glob(f'*/{mode}/*.json.gz'):
            info=load_gzip(p)['verification']
            if info:observed[mode].append(info['measured_verification_ms'])
    p95={m:float(np.quantile(t,.95)) for m,t in observed.items()}
    charge=max(p95.values());write(OUT/'observed_timing_sensitivity.json',{
        'mode_p95_ms':p95,'charge_ms':charge,'policy_weights_and_thresholds_changed':False,
        'reason':'Validation laptop verification runtime exceeded training-calibrated charge; timing sensitivity only, no refitting or configuration selection'})
    runtime=Runtime();backbone=Backbone();model=load_model();rows={s['id']:{m:[] for m in ('accept','reject','entropy','margin','classifier')} for s in specs()}
    maximum=0.;changes=0
    for i,record in enumerate(partitions()['validation']):
        source=load_gzip(OUT/'charged_pairs/validation'/(record['filename']+'.json.gz'))
        path=OUT/'timing_sensitivity'/ (record['filename']+'.json.gz')
        if path.exists():saved=load_gzip(path);pairs=saved['pairs']
        else:
            arrays,table=load_table('validation',record);pairs={}
            with runtime.clip(record) as clip:
                env,snapshots,actions=backbone_path(clip,record,runtime,backbone,arrays,table)
                for frame,old in source['pairs'].items():
                    pairs[frame]={}
                    for mode in ('accept','reject'):
                        row,info=full_branch(env,snapshots[int(frame)],record,backbone,actions,source['baseline'],clip,mode,charge)
                        assert np.array_equal(info['feature_vector'],old['post_retrieval']['feature_vector'])
                        assert row['pcm_bytes']==old[mode]['pcm_bytes']
                        pairs[frame][mode]=enrich(row,clip,env.labels,env.timing)
            save_gzip(path,{'charge_ms':charge,'pairs':pairs})
        for frame,pair in pairs.items():
            for mode in ('accept','reject'):
                old=source['pairs'][frame][mode];now=pair[mode]
                changes+=any(old['metrics']['timely_boundary'][k]!=now['metrics']['timely_boundary'][k] for k in ('tp','fp','fn'))
                maximum=max(maximum,float(np.max(np.abs(np.array(old['delays_ms'])-now['delays_ms']))))
        for spec in specs():
            frame=source['triggers'][spec['id']]
            for mode in rows[spec['id']]:
                if frame is None:row=source['baseline']
                else:
                    pair=source['pairs'][str(frame)]
                    accepted=choose(np.array(pair['post_retrieval']['feature_vector']),mode,model)
                    row=pairs[str(frame)]['accept' if accepted else 'reject']
                rows[spec['id']][mode].append(row)
        if (i+1)%50==0:print('timing sensitivity',i+1,flush=True)
    write(OUT/'timing_sensitivity_summary.json',{'charged_ms':charge,'changed_count_outcomes':changes,
      'max_delay_change_vs_primary_ms':maximum,'policies':{n:{m:summarize(v) for m,v in mm.items()} for n,mm in rows.items()}})


if __name__=='__main__':sensitivity()
