"""Derive and seal a small grid from training Q distributions only."""
from .common import *


def describe(x):
    return {'n':len(x),'mean':float(np.mean(x)) if len(x) else None,
        'quantiles':{str(p):float(np.quantile(x,p)) for p in [0,.01,.1,.25,.5,.75,.9,.99,1]} if len(x) else {}}


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():
        p=read(OUT/'protocol.json');assert p['grids_sha256']==sha(OUT/'grids.json')
        for spec in p['models']:assert sha(ROOT/spec['checkpoint'])==spec['checkpoint_sha256']
        return p
    if not (OUT/'preserved_before.json').exists():
        metadata={}
        for root in [ROOT/'output',ROOT/'cache/controller_v1']:
            for p in root.rglob('*'):
                if p.is_file() and OUT not in p.parents:
                    s=p.stat();metadata[str(p.relative_to(ROOT))]=[s.st_size,s.st_mtime_ns]
        sources=list(ROOT.glob('learned_controller*/*.py'))+list(ROOT.glob('refinement_verification/*.py'))+list(ROOT.glob('controller_overlooked/*.py'))
        sources+=list((ROOT/'receiver').glob('*.py'))+list(ROOT.parent.glob('Controller_*.md'))
        sources += [ROOT/p for p in read(data.OUT/'provenance.json')['frozen_files']]
        write(OUT/'preserved_before.json',{'metadata':metadata,'hashes':{str(p.relative_to(ROOT.parent)):sha(p) for p in set(sources)}})
    states=[];masks=[];manifest=[]
    expected={r['filename']:r for r in partitions()['train']}
    for source in read(PREVIOUS/'buffer_manifest.json'):
        record=source['record'];assert expected[record['filename']]==record
        p=ROOT/'output/controller_deadline_sweep/2000/experiences'/(record['filename']+'.npz')
        assert sha(p)==source['npz_sha256']
        with np.load(p) as z:
            # Counterfactual actions and repeated behavior visits must not
            # multiply an identical recording/history in the grid statistics.
            _,indices=np.unique(z['history'],return_index=True);indices.sort()
            states.append(z['state'][indices]);masks.append(z['mask'][indices])
            manifest.append({'record':record,'source_sha256':source['npz_sha256'],'unique_histories':len(indices),'transitions':len(z['history'])})
    x=np.concatenate(states);legal=np.concatenate(masks);torch.set_num_threads(1)
    all_gaps={};statistics={}
    for spec in specs():
        policy,_=load_policy(ROOT/spec['checkpoint']);qs=[]
        with torch.inference_mode():
            for start in range(0,len(x),8192):qs.append(policy.model(torch.from_numpy(x[start:start+8192])).numpy())
        q=np.concatenate(qs);assert np.isfinite(q).all()
        gaps=q.astype(np.float64)[:,1:]-q.astype(np.float64)[:,:1]
        assert all(select(a,m,0.,0.)==int(np.where(m,a,-np.inf).argmax()) for a,m in zip(q,legal))
        all_gaps[spec['id']]={};statistics[spec['id']]={}
        for i,name in enumerate(['WAIT','REFINE']):
            g=gaps[legal[:,i+1],i];positive=g[g>0]
            all_gaps[spec['id']][name]=positive
            statistics[spec['id']][name]={'legal':describe(g),'positive':describe(positive),'positive_fraction':float((g>0).mean())}
        np.savez_compressed(OUT/(spec['id']+'_training_q.npz'),q=q,mask=legal)
        print('training Q',spec['id'],len(x),{a:len(g) for a,g in all_gaps[spec['id']].items()},flush=True)
    pooled={a:np.concatenate([v[a] for v in all_gaps.values()]) for a in ('WAIT','REFINE')}
    grids={}
    for spec in specs():
        grids[spec['id']]={}
        for action in ('WAIT','REFINE'):
            values=all_gaps[spec['id']][action]
            if len(values):source='own checkpoint positive legal training advantages'
            elif len(pooled[action]):values=pooled[action];source='pooled positive advantages from the six frozen training models; own count is zero'
            else:values=np.array([0.]);source='no positive training advantages; only zero/off distinct'
            thresholds=np.quantile(values,QUANTILES)
            grids[spec['id']][action]=dict(zip(LABELS,[0.,*map(float,thresholds),None]))
            statistics[spec['id']][action]['grid_source']=source
    write(OUT/'grids.json',grids);write(OUT/'training_q_statistics.json',statistics);write(OUT/'training_state_manifest.json',manifest)
    protocol={'models':specs(),'grid_definition':'zero, positive legal advantage q10/q25/q50/q75/q90, off; fixed separately per checkpoint/action',
        'grid_quantiles':QUANTILES,'grid_labels':LABELS,'grids_sha256':sha(OUT/'grids.json'),
        'training_histories':len(x),'training_records':len(manifest),'state_sampling':'all unique (recording, history) states; no behavior/counterfactual row duplication',
        'action_rule':'original legal mask AND Q_action-Q_REPORT>=its margin; choose maximum original Q among survivors; REPORT/WAIT/REFINE tie order unchanged',
        'stage_A':'all seven WAIT settings, REFINE off, complete validation replay',
        'stage_B':'all seven REFINE settings at two fixed WAIT anchors: zero and Stage-A constrained optimum; do not re-search WAIT during B',
        'selection':'pooled timely F1 among mean<=850 and p95<=1400; ties lower mean delay, lower PCM, larger WAIT margin, larger REFINE margin; unconstrained selection also reported',
        'phase_A_before_B':True,'latency_monotonicity':'never assumed; measure every configuration and report violations',
        'population':partitions(),'deadline_ms':2000,'pcm_budget_bytes':9000,'rho':RHO,
        'reward':'unchanged checkpoint-native delay coefficient (0.02 or 0.005), bytes 0.05; also report the common original 0.02 anchor without selecting by reward',
        'zero_control':'WAIT=REFINE=0 matches prior full policy; WAIT=0, REFINE=off matches prior masked policy',
        'checkpoint_selection':'reuse V1.1 primary best checkpoints; no epoch/model changes or training',
        'split_sha256':sha(data.OUT/'splits.json'),'prior_report_sha256':sha(ROOT.parent/'Controller_V1_1_Results.md'),
        'frozen_audio_and_replay':read(data.OUT/'provenance.json'),'held_out_evaluation':False,
        'bootstrap':{'samples':2000,'seed':2026,'unit':'source-video group','interpretation':'descriptive validation intervals after selection'}}
    write(OUT/'protocol.json',protocol);return protocol


if __name__=='__main__':prepare()
