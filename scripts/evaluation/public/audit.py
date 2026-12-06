"""Recount public traces using the sealed scorers; no policy fitting."""
import numpy as np

from . import ROOT,OUT
from .run import read,write,sha,annotations,preserve,DATA
from final_evaluation.core import summarize,event_counts
from final_evaluation.analyze import group_bootstrap
from score_usb_traces import score
from replay_controller_eval import usb_bytes


def main():
    protocol=read(OUT/'protocol.json');access=read(OUT/'public_access.json')
    assert sha(OUT/'protocol.json')==access['protocol_sha256']
    names=[r['filename'] for r in read(OUT/'dataset_verified.json')['records']]
    assert names==[r['filename'] for r in access['records']]
    labels=annotations(DATA/'public.tsv');checked=0
    base=read(OUT/'public692/REPORT/nominal/result.json')['clips']
    paths=list((OUT/'public692').glob('*/*/result.json'));assert len(paths)==30
    for path in paths:
        result=read(path);assert [r['filename'] for r in result['clips']]==names
        for row,reference in zip(result['clips'],base):
            assert row['coverage_samples']==reference['coverage_samples']
            assert len(row['delays_ms'])==len(row['action_sequence'])
            assert row['compact_payload_bytes']==128*len(row['delays_ms'])
            assert len(row['requests'])<=1 and row['pcm_bytes']<=9000 and row['invalid_requests']==0
            assert row['pcm_bytes']==sum(usb_bytes(*r) for r in row['requests'])
            assert np.all(np.diff(row['finalization_ms'])>=0)
            assert np.allclose(row['delays_ms'],np.array(row['finalization_ms'])-(4096+(np.arange(len(row['delays_ms']))+1)*1024)/16,rtol=0,atol=1e-9)
            trace={'sample_rate_hz':16000,'coverage_samples':row['coverage_samples'],'events':row['events']}
            rescored=score(trace,labels[row['filename']],2000)
            for metric in ('timely_boundary','boundary'):
                assert [rescored[metric][0].get(k,0) for k in ('tp','fp','fn')]==[row['metrics'][metric][k] for k in ('tp','fp','fn')]
            event,_,_=event_counts(row['events'],labels[row['filename']],row['coverage_samples'])
            assert event==row['metrics']['event'];checked+=1
        assert summarize(result['clips'])==result['summary']
    bootstrap_checks=0
    for population,n in [('all692',692),('overlap_excluded688',688)]:
        dest=OUT/population;comparison=read(dest/'comparison.json');assert comparison['recordings']==n
        retained=set(names)-(set(protocol['excluded_files']) if n==688 else set())
        for name in ['REPORT','V6-3-2026','V5-2028']:
            result=read(dest/'test'/name/'nominal/result.json')
            assert {r['filename'] for r in result['clips']}==retained
            groups=sorted({r['source_id'] for r in result['clips']})
            draws=np.random.default_rng(2026).integers(len(groups),size=(5,len(groups)))
            multiplicity=np.array([np.bincount(d,minlength=len(groups)) for d in draws],float)
            samples=group_bootstrap(result,groups,multiplicity)
            for i,draw in enumerate(draws):
                rows=[r for j in draw for r in result['clips'] if r['source_id']==groups[j]]
                s=summarize(rows)
                assert np.isclose(samples[i+1,0],s['timely_boundary']['micro_f1'])
                assert np.isclose(samples[i+1,3],s['mean_frame_delay_ms'])
                assert np.isclose(samples[i+1,4],s['p95_frame_delay_ms']);bootstrap_checks+=1
    preserve()
    write(OUT/'acceptance_audit.json',{'status':'pass','recording_policy_recounts':checked,
          'bootstrap_explicit_recounts':bootstrap_checks,'primary_recordings':692,'sensitivity_recordings':688,
          'unchanged_protocol':True,'audio_integrity':'dataset_verified.json'})
    print('PUBLIC AUDIT PASS',checked,'recording-policy recounts',flush=True)


if __name__=='__main__':main()
