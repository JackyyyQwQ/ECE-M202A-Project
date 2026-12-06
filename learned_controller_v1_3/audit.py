from collections import Counter
from .common import *


def audit():
    setup();previous=read(OUT/'preserved_before.json')
    for p,st in previous['metadata'].items():
        s=(ROOT/p).stat();assert [s.st_size,s.st_mtime_ns]==st,p
    for p,h in previous['hashes'].items():assert sha(ROOT.parent/p)==h,p
    protocol=read(OUT/'protocol.json');assert sha(CHECKPOINT)==protocol['original_sha256']
    assert sha(data.OUT/'splits.json')==protocol['split_sha256']
    allowed={r['filename']:r for r in partitions()['train']};coverage={};source_fingerprints={};legacy={}
    folders=[OUT/'targets/round1',*sorted((OUT/'targets/round2').glob('*'))]
    timing=read(data.OUT/'provenance.json')['timing'];total_outcomes=0;total_legal=0;maxerror=0.
    for folder in folders:
        count=Counter();files=sorted(folder.glob('*.npz'));stats=[]
        for p in files:
            record=allowed[p.stem];info=read_gzip(p.with_suffix('.json.gz'));assert info['record']==record
            assert sha(p)==info['npz_sha256'] and sha(ROOT/info['checkpoint'])==info['checkpoint_sha256']
            assert sha(OUT/'protocol.json')==info['protocol_sha256']
            with np.load(p) as z:arrays={k:z[k] for k in z.files}
            if record['filename'] not in legacy:
                old=ROOT/'output/controller_deadline_sweep/2000/experiences'/(record['filename']+'.npz')
                with np.load(old) as z:legacy[record['filename']]=set(map(int,z['history']))
            fingerprints={row['fingerprint'] for row in info['rows']}
            assert len(fingerprints)==len(info['rows'])==len(arrays['state'])
            if info['round']==1:source_fingerprints[record['filename']]=fingerprints
            else:
                assert not info['source'] and not arrays['reuse'].any(),'Stale V1 continuation reuse in round2'
                previous_keys=source_fingerprints[record['filename']]
                count['new_complete_histories_vs_round1']+=len(fingerprints-previous_keys)
                count['visited_states_new_vs_round1']+=sum(r['kind']=='visited' and r['fingerprint'] not in previous_keys for r in info['rows'])
            count['legacy_history_ID_new']+=sum(int(h) not in legacy[record['filename']] for h in arrays['history'])
            for row in info['outcomes']:
                expected=components(row,timing)
                for k,v in expected.items():
                    error=abs(v-row['components'][k]);maxerror=max(error,maxerror);assert error<1e-8
                assert row['pcm_bytes']<=9000 and len(row['requests'])<=1 and row['invalid_requests']==0
                assert np.all(np.diff(row['finalization_ms'])>=0)
                total_outcomes+=1
            for i,row in enumerate(info['rows']):
                for a in range(3):
                    index=row['outcome_indices'][a]
                    assert (index>=0)==bool(arrays['mask'][i,a])
                    if index>=0:
                        outcome=info['outcomes'][index]
                        assert outcome['action_sequence'][:len(row['prefix'])]==row['prefix']
                        assert outcome['action_sequence'][len(row['prefix'])]==a
                        assert abs(arrays['returns'][i,a]-outcome['components']['return'])<1e-8
                        assert abs(arrays['advantage'][i,a]-(arrays['returns'][i,a]-arrays['returns'][i,arrays['base_action'][i]]))<1e-8
                        count['beneficial_'+str(a)]+=int(arrays['advantage'][i,a]>1e-10);total_legal+=1
            count.update(info['stats']);count['recordings']+=1
        coverage[str(folder.relative_to(OUT))]=dict(count)
    for row in read(OUT/'evaluation_manifest.json'):
        assert sha(ROOT/row['checkpoint'])==row['checkpoint_sha256']
        for mode in ('on','off'):
            r=read(ROOT/row['folder']/f'{mode}.json')
            assert [x['filename'] for x in r['clips']]==[x['filename'] for x in partitions()['validation']]
            assert r['summary']['invalid_requests']==0
    result={'status':'pass','previous_metadata':len(previous['metadata']),'previous_source_model_report_hashes':len(previous['hashes']),
        'unique_outcome_entries_checked':total_outcomes,'legal_complete_return_targets':total_legal,'max_component_error':maxerror,
        'coverage':coverage,'original_checkpoint_preserved':True,'no_held_out_rollout':True,
        'source_hashes':{str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'learned_controller_v1_3').glob('*.py')}}
    write(OUT/'audit.json',result);print('Audit passed',total_outcomes,total_legal,flush=True)


if __name__=='__main__':audit()
