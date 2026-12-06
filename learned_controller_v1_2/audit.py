"""Check complete replay invariants and preservation without opening held-out outcomes."""
from collections import Counter
from .common import *
from .run import equivalent,best


def audit():
    protocol=read(OUT/'protocol.json');assert sha(OUT/'grids.json')==protocol['grids_sha256']
    assert sha(data.OUT/'splits.json')==protocol['split_sha256']
    for s in specs():assert sha(ROOT/s['checkpoint'])==s['checkpoint_sha256']
    previous=read(OUT/'preserved_before.json')
    for name,value in previous['metadata'].items():
        p=ROOT/name;st=p.stat();assert [st.st_size,st.st_mtime_ns]==value,name
    for name,digest in previous['hashes'].items():assert sha(ROOT.parent/name)==digest,name
    records=partitions()['validation'];names=[r['filename'] for r in records]
    allresults={};frames=0;late=0;requests=0
    for p in sorted((OUT/'validation').glob('*/*/result.json')):
        r=read(p);c=r['configuration'];s=c['model'];assert c==config(s,c['wait_label'],c['refine_label'])
        assert r['partition']=='validation' and [x['filename'] for x in r['clips']]==names
        for x in r['clips']:
            a=np.array(x['action_sequence']);n=len(a);assert n==len(x['delays_ms'])==len(x['finalization_ms'])
            assert set(a)<=set([0,1,2]) and np.all(np.diff(x['finalization_ms'])>=0)
            assert len(x['requests'])==int((a==2).sum())<=1 and 0<=x['pcm_bytes']<=9000
            if c['wait_margin'] is None:assert not (a==1).any()
            if c['refine_margin'] is None:assert not (a==2).any()
            counts=Counter(a)
            for i,k in enumerate(('REPORT','LOOKAHEAD','REFINE')):assert x['actions'].get(k,0)==counts[i]
            assert x['total_wire_bytes_estimate']==x['compact_stream_wire_bytes_estimate']+x['pcm_bytes']
            frames+=n;requests+=len(x['requests'])
        assert r['summary']['recordings']==137 and r['summary']['frames']==19580
        assert r['summary']['invalid_requests']==0
        late+=r['summary']['late_frames']
        allresults[(s['id'],c['wait_label'],c['refine_label'])]=r
    for s in specs():
        for refine,mode in [('zero','on'),('off','off')]:
            old=read(PREVIOUS/'evaluation/validation'/s['id']/mode/'result.json')
            for a,b in zip(allresults[(s['id'],'zero',refine)]['clips'],old['clips']):equivalent(a,b)
        candidates=[allresults[(s['id'],w,'off')] for w in LABELS]
        for k in ('constrained','unconstrained'):
            assert best(candidates,k=='constrained')==read(OUT/'stage_A_selections.json')[s['id']][k]
        candidates=[allresults[(s['id'],c['wait_label'],c['refine_label'])] for c in read(OUT/'stage_B_plan.json')['configurations'] if c['model']['id']==s['id']]
        for k in ('constrained','unconstrained'):
            assert best(candidates,k=='constrained')==read(OUT/'stage_B_selections.json')[s['id']][k]
    result={'status':'pass','grid_configurations':len(allresults),'complete_recording_rollouts':len(allresults)*137,
        'complete_frame_decisions':frames,'late_frames_across_grid':late,'requests_across_grid':requests,
        'zero_control_recordings':12*137,'training_histories_per_checkpoint':protocol['training_histories'],
        'previous_artifact_metadata_verified':len(previous['metadata']),'previous_source_report_model_hashes_verified':len(previous['hashes']),
        'checkpoint_hashes_verified':6,'allowed_populations':['train','validation'],
        'note':'Original shared annotation TSV and split/provenance metadata parsed; only allowlisted train/validation labels used. No held-out audio, inference-cache shard or result loaded.',
        'new_source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'learned_controller_v1_2').glob('*.py')}}
    write(OUT/'audit.json',result);print(result,flush=True)


if __name__=='__main__':audit()
