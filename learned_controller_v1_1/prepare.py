"""Independently reconstruct rewards and complete behavior trajectories."""
import platform
import sys
from collections import Counter

import numpy as np
import torch
from numpy.lib.format import open_memmap

from .common import *
from controller import choose_action


def utility(counts):
    c = np.asarray(counts, dtype=np.float64)
    return 2*c[..., 0] - RHO*(2*c[..., 0]+c[..., 1]+c[..., 2])


def components(d):
    du = utility(d['counts_after']) - utility(d['counts_before'])
    delay = d['extra_delay_ms'] / 320.
    wire = .05*d['pcm_charge']/9000.
    return du, delay, wire


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'protocol.json'
    config = {**read(ORIGINAL/'training/config.json'),
              'experiment': 'V1.1 controlled DDQN', 'seeds': SEEDS,
              'delay_coefficients': COEFFICIENTS, 'behavior_data_seed': 2026,
              'partitions': partitions(), 'comparators': [p for p in final.policy_specs()
                  if p['kind'] in ('report', 'guarded', 'v1', 'v5', 'v6')],
              'primary_selector': 'original validation timely F1, lower mean delay, lower PCM; five epochs without strict primary F1 improvement',
              'secondary_selector': 'same visited epochs, same key, mean<=850 and p95<=1400; none if no feasible checkpoint',
              'reward_precision': 'A: byte-identical saved float32 rewards after reconstruction; B: float64 integer-count utility and saved delay/wire, cast once to float32',
              'buffer_order': 'unchanged split order, unchanged per-record row order',
              'observation_normalization': 'unchanged original 61D scaling; no fitted scaler',
              'test_and_public_access': False,
              'environment': {'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,
                              'platform':platform.platform()},
              'frozen_inputs': {str(p.relative_to(ROOT)):sha(p) for p in [
                  data.OUT/'splits.json',data.OUT/'provenance.json',ORIGINAL/'rho.json',
                  ORIGINAL/'training/best.pt',ORIGINAL/'training/last.pt',BUFFER/'metadata.json']}}
    if path.exists():
        assert read(path) == config
        return
    write(path, config)
    # Metadata preservation covers prior outputs without reading held-out outcomes.
    old = {}
    for base in [ROOT/'output', ROOT/'cache/controller_v1']:
        for p in base.rglob('*'):
            if p.is_file() and OUT not in p.parents:
                st = p.stat(); old[str(p.relative_to(ROOT))] = [st.st_size, st.st_mtime_ns]
    sources = list(ROOT.glob('learned_controller_v[1-6]/*.py'))
    sources += list((ROOT/'receiver').rglob('*.py'))
    sources += [ROOT/p for p in read(data.OUT/'provenance.json')['frozen_files']]
    sources += list(ROOT.parent.glob('Controller_*.md'))
    write(OUT/'preserved_before.json', {'metadata':old,
        'sha256':{str(p.relative_to(ROOT.parent)):sha(p) for p in sorted(set(sources))}})


def prepare():
    freeze()
    if (OUT/'reconstruction_audit.json').exists():
        return read(OUT/'reconstruction_audit.json')
    records = partitions()['train']; n = read(BUFFER/'summary.json')['transitions']
    folder=OUT/'buffer'; folder.mkdir(exist_ok=True)
    fields = ['state','action','reward','next_state','done','mask','next_mask']
    arrays={}; offset=0; maxerr=Counter(); support=Counter(); episode_rows=[]; manifest=[]
    for ri, record in enumerate(records):
        source=BUFFER/(record['filename']+'.npz'); side=BUFFER/(record['filename']+'.json')
        with np.load(source) as f:
            d={k:f[k] for k in f.files}
        m=len(d['action']); du,delay,wire=components(d)
        recomputed=du-.02*delay-wire
        for name,a,b in [('boundary',du,d['boundary_reward']),('delay',.02*delay,d['delay_cost']),
                          ('wire',wire,d['bytes_cost']),('reward',recomputed,d['reward'])]:
            err=float(np.max(np.abs(a-b))); maxerr[name]=max(maxerr[name],err)
            assert np.allclose(a,b,rtol=1e-6,atol=1e-6), (name,record,err)
        assert np.array_equal(recomputed.astype(np.float32),d['reward']), 'Original reward rounding mismatch'
        assert np.array_equal(d['budget_before']-d['budget_after'],d['pcm_charge'])
        assert d['mask'][np.arange(m),d['action']].all()
        assert d['next_mask'][~d['done']].any(axis=1).all()
        assert not d['next_mask'][d['done']].any()
        visited=set(d['history'].tolist())
        supported=np.array([int(h) in visited for h in d['next_history']]) & ~d['done']
        for action in range(3):
            chosen=d['action']==action
            support[f'{action}_supported']+=int((chosen&supported).sum())
            support[f'{action}_nonterminal']+=int((chosen&~d['done']).sum())
        # Recover the actually followed chain, not the sum of counterfactual rows.
        saved=read(side); paths=[]
        for bi, episode in enumerate(saved['episodes']):
            ids=np.flatnonzero(d['behavior']==bi)
            rng=np.random.default_rng(int(d['seed'][ids[0]]))
            frames=np.unique(d['frame'][ids]); chain=[]; accumulated=0.
            for fi, frame in enumerate(frames):
                candidates=ids[d['frame'][ids]==frame]
                assert len(set(d['history'][candidates].tolist())) == 1
                first=candidates[0];mask=d['mask'][first];name=episode['behavior']
                if name=='report':follow=0
                elif name=='random':follow=int(rng.choice(np.flatnonzero(mask)))
                elif name.startswith('refine'):follow=2 if frame>=int(name[6:]) and mask[2] else 0
                else:
                    state=d['state'][first]
                    margin=np.abs(state[:10]-np.where(state[10:20].astype(bool),.3,.5)).min()
                    slack=(4096+(int(frame)+1)*1024)/16+2000-d['before_ms'][first]
                    action,_=choose_action(margin,slack-(200 if name=='guarded' else 0),
                        bool(d['pcm_available'][first]),int(d['budget_before'][first]),False)
                    follow=['REPORT','LOOKAHEAD','REFINE'].index(action)
                    if not mask[follow]:follow=0
                followed=candidates[d['action'][candidates]==follow]
                assert len(followed)==1
                if fi+1<len(frames):
                    next_ids=ids[d['frame'][ids]==frames[fi+1]]
                    matches=followed[d['next_history'][followed]==d['history'][next_ids[0]]]
                    # State identity includes time, reports, received prefix and replacement.
                    for k in ('next_state','next_mask'):
                        expected=d['state' if k=='next_state' else 'mask'][next_ids[0]]
                        for idx in matches: assert np.array_equal(d[k][idx], expected)
                else:
                    final_counts=np.array([episode['counts'].get(k,0) for k in ('tp','fp','fn')])
                    matches=np.array([idx for idx in followed if d['done'][idx]
                        and np.array_equal(d['counts_after'][idx],final_counts)
                        and 9000-d['budget_after'][idx]==episode['bytes']
                        and abs(accumulated+recomputed[idx]-episode['reward'])<1e-9],dtype=int)
                assert len(matches)==1, (record['filename'],bi,int(frame),matches)
                idx=int(matches[0]); chain.append(idx); accumulated+=recomputed[idx]
            ix=np.array(chain); paths.extend(chain)
            assert np.array_equal(d['counts_after'][ix[:-1]],d['counts_before'][ix[1:]])
            telescope=float(utility(d['counts_after'][ix[-1]])-utility(d['counts_before'][ix[0]]))
            assert abs(float(du[ix].sum())-telescope)<1e-10
            assert abs(telescope-episode['boundary_reward'])<1e-10
            assert abs(accumulated-episode['reward'])<1e-9
            assert int(d['pcm_charge'][ix].sum())==episode['bytes']
            new=float((du-.005*delay-wire)[ix].sum())
            assert abs(new-(telescope-.005*delay[ix].sum()-wire[ix].sum()))<1e-10
            episode_rows.append({'filename':record['filename'],'behavior':episode['behavior'],
                'frames':len(ix),'utility_change':telescope,'delay_units':float(delay[ix].sum()),
                'pcm_bytes':episode['bytes'],'original_return':accumulated,'reduced_return':new})
        (OUT/'behavior_paths').mkdir(exist_ok=True)
        np.save(OUT/'behavior_paths'/(record['filename']+'.npy'),np.array(paths,dtype=np.int32))
        values={k:d[k] for k in fields}
        values.update(reduced_reward=(du-.005*delay-wire).astype(np.float32),supported=supported)
        values['action']=values['action'].astype(np.int64)
        for k,v in values.items():
            if k not in arrays:arrays[k]=open_memmap(folder/(k+'.npy'),mode='w+',dtype=v.dtype,shape=(n,*v.shape[1:]))
            arrays[k][offset:offset+m]=v
        manifest.append({'record':record,'start':offset,'stop':offset+m,'npz_sha256':sha(source),'sidecar_sha256':sha(side)})
        offset+=m
        if (ri+1)%100==0:print('reward audit',ri+1,'/',len(records),flush=True)
    assert offset==n
    for v in arrays.values():v.flush()
    write(OUT/'buffer_manifest.json',manifest);write(OUT/'behavior_returns.json',episode_rows)
    result={'status':'pass','records':len(records),'transitions':n,'complete_trajectories':len(episode_rows),
            'max_component_float32_error':dict(maxerr),'original_reward_bitwise_reconstruction':True,
            'successor_coverage':dict(support),'regenerated_experiences':0,
            'complete_trajectory_telescope_tolerance':1e-9,
            'buffer_sha256':{p.name:sha(p) for p in folder.glob('*.npy')}}
    write(OUT/'reconstruction_audit.json',result);print(result,flush=True)
    return result


if __name__=='__main__':prepare()
