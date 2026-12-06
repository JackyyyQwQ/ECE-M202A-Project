"""Independent recount of frozen complete-recording results and causal traces."""
import gzip
import json
import numpy as np

from .core import *
from .protocol import frozen
from final_evaluation.analyze import group_bootstrap
from replay_controller_eval import usb_bytes
from score_usb_traces import score


def audit(population):
    protocol=frozen();root=OUT/population
    access=read(root/'access.json')
    assert access['protocol_sha256']==sha(OUT/'protocol.json')
    assert read(OUT/'preflight.json')['completed_utc']<protocol['frozen_at_utc']<access['started_utc']
    records=read(root/'dataset_verified.json')['records']
    if population=='internal':
        labels=labels_for(records)
        for r in records:assert sha(data.RAW/'wav'/r['filename'])==r['sha256']
    else:
        from public_controller_evaluation import DATA
        from public_controller_evaluation.run import annotations
        labels=annotations(DATA/'public.tsv')
        for r in records:assert sha(DATA/'wav'/r['filename'])==r['sha256']
    names=[r['filename'] for r in records]
    base=read(root/'replays/REPORT/nominal/result.json')['clips']
    checked=decisions=0;paths=list((root/'replays').glob('*/*/result.json'));assert len(paths)==39
    for path in paths:
        result=read(path);assert [r['filename'] for r in result['clips']]==names
        model=None
        if result['policy']['kind']=='v13':
            model=V13Policy(result['policy'],result['allow_refine']).original.model
        for row,reference in zip(result['clips'],base):
            assert row['coverage_samples']==reference['coverage_samples']
            assert len(row['delays_ms'])==len(row['action_sequence'])
            assert row['compact_payload_bytes']==128*len(row['delays_ms'])
            assert len(row['requests'])<=1 and row['pcm_bytes']<=9000 and row['invalid_requests']==0
            assert row['pcm_bytes']==sum(usb_bytes(*r) for r in row['requests'])
            assert np.all(np.diff(row['finalization_ms'])>=0)
            expected=np.array(row['finalization_ms'])-(4096+(np.arange(len(row['delays_ms']))+1)*1024)/16
            assert np.allclose(row['delays_ms'],expected,rtol=0,atol=1e-9)
            trace={'sample_rate_hz':16000,'coverage_samples':row['coverage_samples'],'events':row['events']}
            rescored=score(trace,labels[row['filename']],2000)
            for metric in ('timely_boundary','boundary'):
                assert [rescored[metric][0].get(k,0) for k in ('tp','fp','fn')]==[row['metrics'][metric][k] for k in ('tp','fp','fn')]
            event,_,_=legacy.event_counts(row['events'],labels[row['filename']],row['coverage_samples'])
            assert event==row['metrics']['event']
            if 'decision_trace' in row:
                dp=ROOT/row['decision_trace'];assert sha(dp)==row['decision_trace_sha256']
                with gzip.open(dp,'rt') as f:ds=json.load(f)
                assert len(ds)==len(row['delays_ms'])
                for i,d in enumerate(ds):
                    assert d['frame']==i and d['mask'][d['selected_action']]
                    assert i<d['arrived']*5 and d['pcm_bytes_before']<=9000
                    if not result['allow_refine']:assert not d['mask'][2]
                    assert d['selected_action']==row['action_sequence'][i]
                    assert d['finalization_ms']==row['finalization_ms'][i]
                    if model is not None:
                        with torch.inference_mode():q=model(torch.tensor(d['observation61'],dtype=torch.float32)).numpy()
                        assert np.array_equal(q,np.array(d['scores'],np.float32))
                        assert np.where(d['mask'],q,-np.inf).argmax()==d['selected_action']
                    decisions+=1
            checked+=1
        assert legacy.summarize(result['clips'])==result['summary']
    split=read(ROOT/'output/controller_v1/splits.json')['partitions']
    ids={k:{r['source_id'] for r in v} for k,v in split.items()}
    assert ids['train'].isdisjoint(ids['validation']) and ids['train'].isdisjoint(ids['test']) and ids['validation'].isdisjoint(ids['test'])
    bootstrap_checks=0
    for folder in (root/'analysis').iterdir():
        view=read(folder/'comparison.json');excluded=set(protocol['public']['excluded_files']) if folder.name=='overlap_excluded688' else set()
        for name in ['REPORT','V1.3-R1-2026','V6-3-2026']:
            result=read(root/'replays'/name/'nominal/result.json')
            result['clips']=[r for r in result['clips'] if r['filename'] not in excluded]
            result['summary']=legacy.summarize(result['clips'])
            assert len(result['clips'])==view['recordings']
            groups=sorted({r['source_id'] for r in result['clips']})
            draws=np.random.default_rng(2026).integers(len(groups),size=(5,len(groups)))
            mult=np.array([np.bincount(d,minlength=len(groups)) for d in draws],float)
            samples=group_bootstrap(result,groups,mult)
            for i,draw in enumerate(draws):
                rows=[r for j in draw for r in result['clips'] if r['source_id']==groups[j]]
                s=legacy.summarize(rows)
                assert np.isclose(samples[i+1,0],s['timely_boundary']['micro_f1'])
                assert np.isclose(samples[i+1,3],s['mean_frame_delay_ms'])
                assert np.isclose(samples[i+1,4],s['p95_frame_delay_ms']);bootstrap_checks+=1
    write(root/'acceptance_audit.json',{'status':'pass','recording_policy_recounts':checked,
        'decisions_rechecked':decisions,'bootstrap_explicit_recounts':bootstrap_checks,
        'frozen_and_preflight_before_access':True,'same_coverage_every_policy':True,
        'source_partitions_disjoint':True,'audio_hashes_verified':True})
    print('AUDIT PASS',population,checked,'recording-policy runs,',decisions,'decisions',flush=True)
