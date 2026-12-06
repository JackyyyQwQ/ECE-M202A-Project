"""Audit saved V2 data and target provenance without accessing internal-test audio."""
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from learned_controller_v2.config import OUT, CONFIG, RHO, read, write_json, sha, partitions, preservation_audit
from learned_controller_v2.tables import load_table
from learned_controller_v2.policy import Backbone, load_gate, predictions
from learned_controller_v2.training import defer_targets


def main():
    parts=partitions()
    manifest=read(ROOT/'output/controller_v1/splits.json')['partitions']
    ids={p:{r['source_id'] for r in rows} for p,rows in manifest.items()}
    assert not(ids['train']&ids['validation'] or ids['train']&ids['test'] or ids['validation']&ids['test'])
    assert not (OUT/'tables/test').exists() and not (OUT/'targets_B/test').exists()
    continuation,_=load_gate(OUT/'A/2026',Backbone())
    audit={'status':'pass','partitions':{},'source_group_overlap':False,'test_tables_or_rollouts':False}
    for part,records in parts.items():
        rows=0; max_error=0.; changed=0
        assert len(list((OUT/'tables'/part).glob('*.npz')))==len(records)
        for record in records:
            arrays,table=load_table(part,record)
            assert arrays['state'].shape==(len(arrays['frame']),61)
            assert np.isfinite(arrays['state']).all()
            assert np.array_equal(arrays['candidate_frame'],np.flatnonzero(arrays['mask'][:,2]))
            assert arrays['mask'][np.arange(len(arrays['frame'])),arrays['base_action']].all()
            assert np.isin(arrays['base_action'],[0,1]).all()
            assert (arrays['budget_before']==9000).all()
            b=table['baseline']
            assert not b['requests'] and b['pcm_bytes']==0
            assert table['candidates']==len(arrays['g'])==len(table['outcomes'])
            for i,outcome in enumerate(table['outcomes']):
                frame=int(arrays['candidate_frame'][i])
                assert outcome['candidate_frame']==frame
                assert outcome['requests'][0][0]==frame and len(outcome['requests'])==1
                assert 8192<=outcome['pcm_bytes']<=9000
                assert outcome['action_sequence'][:frame]==b['action_sequence'][:frame]
                assert outcome['action_sequence'][frame]==2
                assert 2 not in outcome['action_sequence'][frame+1:]
                assert outcome['finalization_ms'][:frame]==b['finalization_ms'][:frame]
                assert (np.diff(outcome['finalization_ms'])>=0).all()
                count=outcome['metrics']['timely_boundary']
                utility=2*count['tp']-RHO*(2*count['tp']+count['fp']+count['fn'])
                value=utility-outcome['initial_utility']-.02*outcome['extra_delay_sum_ms']/320-.05*outcome['pcm_bytes']/9000
                error=abs(value-outcome['return_value'])
                max_error=max(max_error,error)
                assert error<1e-8
                assert abs(arrays['g'][i]-(value-b['return_value']))<1e-8
            _,score=predictions(continuation.model,arrays['state'][arrays['candidate_frame']],'A')
            expected,nxt,chosen=defer_targets(arrays,score,continuation.threshold)
            with np.load(OUT/'targets_B'/part/(record['filename']+'.npz')) as saved:
                assert np.array_equal(saved['targets'],expected)
                assert np.array_equal(saved['next_candidate_row'],nxt)
                assert np.array_equal(saved['continuation_selected'],chosen)
                for i,j in enumerate(nxt):
                    future=np.flatnonzero(chosen[i+1:])+i+1
                    assert j==(future[0] if len(future) else -1)
            rows+=len(arrays['g']); changed+=table['branches_changing_later_backbone_actions']
        audit['partitions'][part]={'recordings':len(records),'candidates':rows,
            'max_return_reconstruction_error':max_error,'branches_changing_later_actions':changed,
            'strict_later_causal_continuation_targets_verified':True}
        print(part,audit['partitions'][part],flush=True)
    frozen=read(OUT/'selected_settings.json')
    for name,settings in frozen['models'].items():
        kind=name.split('-')[1]; seed=name.split('seed')[1]
        folder=OUT/kind/seed
        assert sha(folder/'best.pt')==settings['checkpoint_sha256']
        configuration=read(folder/'config.json')
        assert configuration['train_recordings']==[r['filename'] for r in parts['train']]
        assert configuration['validation_recordings']==[r['filename'] for r in parts['validation']]
        assert all(configuration[k]==v for k,v in CONFIG.items())
    for file,digest in read(OUT/'implementation_hashes.json').items():
        assert sha(ROOT/file)==digest
    preservation_audit()
    write_json(OUT/'final_artifact_audit.json',audit)
    print('V2 final audit passed')


if __name__=='__main__':main()
