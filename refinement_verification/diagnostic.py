from .common import *
from learned_controller_v2.tables import load_table


def diagnostic():
    setup();selected={s['id']:{'accept':[],'reject':[]} for s in specs()};bases=[];matches=[]
    for record in diagnostic_records('train'):
        p=OLD/'recordings/train'/(record['filename']+'.json.gz');saved=load_gzip(p)
        arrays,table=load_table('train',record);base=saved['baseline'];equivalent(base,table['baseline']);bases.append(base)
        by_alpha={a:{r['candidate_frame']:r for r in saved['B'][a]} for a in ('0','1')}
        for spec in specs():
            original=saved['A'][spec['id']]['first'];request=original['outcome']['requests']
            if not request:
                reject=accept=base
            else:
                frame,first=request[0];plan=original['plan']
                assert plan['execution_history']==int(arrays['history'][frame])
                assert frame==plan['trigger_frame']==plan['selected_frame']
                assert first==int(arrays['pcm_first'][frame]) and arrays['mask'][frame,2]
                reject,accept=by_alpha['0'][frame],by_alpha['1'][frame]
                equivalent(accept,original['outcome'])
                for r in (reject,accept):
                    assert r['requests']==request and r['pcm_bytes']==accept['pcm_bytes']
                    assert r['action_sequence'][:frame]==base['action_sequence'][:frame]
                    assert r['action_sequence'][frame]==2
                    assert r['finalization_ms'][:frame]==base['finalization_ms'][:frame]
                    committed=[e for e in base['events'] if e['audio_sample']<4096+frame*1024]
                    assert r['events'][:len(committed)]==committed
                assert reject['finalization_ms'][frame]==accept['finalization_ms'][frame]
                matches.append({'filename':record['filename'],'trigger':spec['id'],'frame':frame,
                    'history':plan['execution_history'],'request':request[0],'pcm_bytes':accept['pcm_bytes'],
                    'retrieval_finalization_ms':accept['finalization_ms'][frame],'saved_sha256':sha(p)})
            selected[spec['id']]['accept'].append(accept);selected[spec['id']]['reject'].append(reject)
    output={'baseline':result(bases,bases),'triggers':{}}
    for name,pair in selected.items():
        accept,reject=pair['accept'],pair['reject'];opts=[[r,a] if a['requests'] else [a] for r,a in zip(reject,accept)]
        item={k:result(v,bases) for k,v in pair.items()};item['oracle']=oracle(opts,bases)
        for mode in ('accept','reject','oracle'):
            rr=item[mode];rr['paired_vs_accept']=paired_bootstrap({'clips':accept},rr)
            rr['paired_vs_reject']=paired_bootstrap({'clips':reject},rr)
            rr['paired_vs_no_request']=paired_bootstrap({'clips':bases},rr)
            rr['accepted_requests']=sum(bool(a['requests']) and r is a for r,a in zip(rr['clips'],accept))
        item['positive_accept']=sum(train_reference_gain(a,r)>1e-12 for a,r in zip(accept,reject) if a['requests'])
        item['negative_accept']=sum(train_reference_gain(a,r)<-1e-12 for a,r in zip(accept,reject) if a['requests'])
        item['neutral_accept']=sum(abs(train_reference_gain(a,r))<=1e-12 for a,r in zip(accept,reject) if a['requests'])
        item['headroom_vs_best_constant']=item['oracle']['summary']['timely_boundary']['micro_f1']-max(item[k]['summary']['timely_boundary']['micro_f1'] for k in ('accept','reject'))
        assert len({item[k]['summary']['pcm_bytes'] for k in ('accept','reject','oracle')})==1
        output['triggers'][name]=item
    decision=[]
    for family in ('uncertainty','v6'):
        names=[s['id'] for s in specs() if s['kind']==family]
        headroom=float(np.mean([output['triggers'][n]['headroom_vs_best_constant'] for n in names]))
        feasible=all(output['triggers'][n]['oracle']['summary']['latency_feasible'] for n in names)
        decision.append({'family':family,'mean_headroom_vs_best_constant':headroom,'feasible':feasible,'promising':headroom>=.001 and feasible})
    save_gzip(OUT/'stage1_outcomes.json.gz',output);write(OUT/'stage1_summary.json',strip(output))
    write(OUT/'stage1_matches.json',matches)
    write(OUT/'stage2_decision.json',{'proceed':any(d['promising'] for d in decision),'families':decision,'stage1_sha256':sha(OUT/'stage1_summary.json'),'validation_results_used':False})
    print(json.dumps({'decision':decision,'summary':{n:{k:round(v[k]['summary']['timely_boundary']['micro_f1']*100,4) for k in ('accept','reject','oracle')} for n,v in output['triggers'].items()}},indent=2))


if __name__=='__main__':diagnostic()
