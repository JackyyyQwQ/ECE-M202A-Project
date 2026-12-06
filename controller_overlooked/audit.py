"""Independent outcome, byte, temporal-order, score-causality and preservation audit."""
import pickle
from types import SimpleNamespace
import numpy as np
from .core import *
from score_usb_traces import score


def main():
    checked=alpha1=candidate_sets=0;totals={}
    for part in ('train','validation'):
        if not (OUT/f'{part}_generated.json').exists():continue
        counts={'recordings':0,'backbone_states':0,'actual_lookup_checks':0,'branches':0}
        for record in records(part):
            data=load_gzip(OUT/'recordings'/part/(record['filename']+'.json.gz'))
            assert data['protocol_sha256']==sha(OUT/'protocol.json')
            arrays,table=load_table(part,record);base=table['baseline']
            by_frame={r['candidate_frame']:r for r in table['outcomes']}
            equivalent(data['baseline'],base)
            with (original.CACHE/(record['filename']+'.pkl')).open('rb') as f:cached=pickle.load(f)
            rows=[]
            for name,rules in data['A'].items():
                for rule,item in rules.items():
                    plan=item['plan'];row=item['outcome'];rows.append(row)
                    if plan:
                        i=plan['trigger_frame'];arr=int(arrays['prefix'][i,0]);assert arr==plan['received_prefix']
                        env=SimpleNamespace(frame=i,arrived=arr,now=float(arrays['before_ms'][i]),bytes=0,budget=9000,
                            reporter=SimpleNamespace(active=arrays['state'][i,10:20].astype(bool)),
                            scores=cached['predictions'][(arr,-1)],clip=SimpleNamespace(pcm=cached['pcm'],predictions=cached['predictions']))
                        actual=candidate_scores(env)
                        for k,v in actual.items():assert v==plan[k],(record['filename'],name,rule,k)
                        choices=plan['candidates'];best=choices[0] if rule=='first' else max(choices,key=lambda r:(r[rule],-r['frame']))
                        assert best['frame']==plan['selected_frame']
                        target=best['frame'];assert plan['execution_history']==int(arrays['history'][target])
                        legal=bool(arrays['mask'][target,2]);assert plan['legal_at_execution']==legal
                        equivalent(row,by_frame[target] if legal else base);candidate_sets+=1
                    else:equivalent(row,base)
            for alpha,outcomes in data['B'].items():
                if part=='train':assert [r['candidate_frame'] for r in outcomes]==arrays['candidate_frame'].tolist()
                for row in outcomes:
                    frame=row['candidate_frame'];ref=by_frame[frame]
                    assert row['requests']==ref['requests'] and row['pcm_bytes']==ref['pcm_bytes']
                    assert row['finalization_ms'][:frame]==base['finalization_ms'][:frame]
                    assert row['action_sequence'][:frame]==base['action_sequence'][:frame]
                    committed=[e for e in base['events'] if e['audio_sample']<4096+frame*1024]
                    assert row['events'][:len(committed)]==committed
                    if alpha=='1':equivalent(row,ref);alpha1+=1
                rows.extend(outcomes)
            labels=original.annotations()[record['filename']]
            for row in rows:
                assert np.all(np.diff(row['finalization_ms'])>=0)
                assert len(row['requests'])<=1 and row['pcm_bytes']<=9000
                assert row['pcm_bytes']==sum(usb_bytes(*r) for r in row['requests'])
                assert row['invalid_requests']==0
                assert row['coverage_samples']==base['coverage_samples']
                rescored=score({'sample_rate_hz':16000,'coverage_samples':row['coverage_samples'],'events':row['events']},labels,2000)
                for m in ('boundary','timely_boundary'):
                    assert [rescored[m][0].get(k,0) for k in ('tp','fp','fn')]==[row['metrics'][m][k] for k in ('tp','fp','fn')]
                assert np.isclose(row['return_value'],row['boundary_return']-row['delay_cost']-row['byte_cost'])
                checked+=1
            counts['recordings']+=1;counts['backbone_states']+=data['checks']['backbone_histories']
            counts['actual_lookup_checks']+=data['checks']['lookup_equals_actual_A'];counts['branches']+=sum(len(v) for v in data['B'].values())
        totals[part]=counts
    preserve()
    write_json(OUT/'acceptance_audit.json',{'status':'pass','outcomes_recounted':checked,'alpha1_saved_equivalence':alpha1,
        'causal_candidate_sets_reconstructed':candidate_sets,'partitions':totals,'test_or_public_evaluated':False,
        'unit_tests':read(OUT/'unit_tests.json')})
    print('AUDIT PASS',checked,'outcomes',alpha1,'alpha=1 equivalents',candidate_sets,'causal sets')


if __name__=='__main__':main()
