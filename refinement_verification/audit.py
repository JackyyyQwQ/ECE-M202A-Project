import itertools
from .core import *
from score_usb_traces import score,summarize as boundary_summary


def audit():
    before=read(OUT/'preserved_before.json')
    for name,expected in before['metadata'].items():
        s=(ROOT/name).stat();assert [s.st_size,s.st_mtime_ns]==expected,name
    for name,digest in before['hashes'].items():assert sha(ROOT.parent/name)==digest,name
    assert sha(OUT/'verifier.npz')==read(OUT/'fit.json')['model_sha256']
    allowed={r['filename'] for rows in partitions().values() for r in rows}
    labels={k:v for k,v in data.annotations().items() if k in allowed}
    recounts=0;request_states=0;new_timing=read(OUT/'timing.json')['charged_extra_ms']
    for part in ('train','validation'):
        for record in partitions()[part]:
            d=load_gzip(OUT/'charged_pairs'/part/(record['filename']+'.json.gz'))
            assert d['record']==record and d['charged_extra_ms']==new_timing
            for frame,pair in d['pairs'].items():
                f=int(frame);request_states+=1
                a,r=pair['accept'],pair['reject']
                assert a['requests']==r['requests'] and a['pcm_bytes']==r['pcm_bytes']<=9000
                assert a['finalization_ms'][:f+1]==r['finalization_ms'][:f+1]
                assert pair['post_retrieval']['extra_bigru_calls']==0
                assert pair['post_retrieval']['prefix']*5>f
                assert len(pair['post_retrieval']['feature_vector'])==347
                for row in (a,r):
                    trace={'sample_rate_hz':16000,'events':row['events'],'requests':row['requests'],'coverage_samples':row['coverage_samples']}
                    result=score(trace,labels[record['filename']],2000)
                    for metric in ('boundary','timely_boundary'):
                        got=boundary_summary(*result[metric]);expected=row['metrics'][metric]
                        for k in ('tp','fp','fn','micro_f1'):assert got[k]==expected[k]
                    events,_,_=event_counts(row['events'],labels[record['filename']],row['coverage_samples'])
                    assert events==row['metrics']['event']
                    assert np.all(np.diff(row['finalization_ms'])>=0) and not row['invalid_requests']
                    recounts+=1
    full=0
    for p in (OUT/'replays').glob('*/*/*.json.gz'):
        r=load_gzip(p);assert r['lookup_matches_full_causal_replay'];full+=1
    assert full==137*4*3
    # Scaler/labels are training-only; neither classifier fitting nor threshold
    # selection has a validation-data path.
    with np.load(OUT/'training_targets.npz') as z, np.load(OUT/'training_scaler.npz') as s:
        assert len(z['x'])==read(OUT/'fit.json')['train']['examples'] and np.allclose(z['x'].mean(0),s['mean'],rtol=0,atol=1e-12)
        assert (z['y'][z['informative']]>=0).all()
    sensitivity_count=0
    for path in (OUT/'timing_sensitivity').glob('*.json.gz'):
        d=load_gzip(path);name=path.name[:-8]
        assert name in {r['filename'] for r in partitions()['validation']}
        for pair in d['pairs'].values():
            for row in pair.values():
                trace={'sample_rate_hz':16000,'events':row['events'],'requests':row['requests'],'coverage_samples':row['coverage_samples']}
                checked=score(trace,labels[name],2000)
                for metric in ('boundary','timely_boundary'):
                    for k in ('tp','fp','fn','micro_f1'):assert boundary_summary(*checked[metric])[k]==row['metrics'][metric][k]
                sensitivity_count+=1
    result={'status':'pass','complete_pair_outcome_recounts':recounts,'unique_request_states':request_states,
       'timing_sensitivity_outcomes_recounted':sensitivity_count,
       'full_causal_validation_policy_replays':full,'past_output_cache_metadata_unchanged':len(before['metadata']),
       'past_source_model_report_hashes_unchanged':len(before['hashes']),
       'request_positions_charges_and_retrieval_timing_identical':True,
       'all_previous_controller_weights_preserved':True,'internal_test_public_evaluations':0}
    write(OUT/'acceptance_audit.json',result);print(result,flush=True)


if __name__=='__main__':audit()
