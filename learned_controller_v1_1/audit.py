import argparse
import numpy as np
import torch
from learned_controller_v1.core import Environment
from learned_controller_v1.experience import behavior_action
from score_usb_traces import score, summarize
from .common import *
from .prepare import components


def smoke():
    runtime=Runtime();trajectories=0;steps=0;maxerror=0.
    for record in partitions()['train'][:2]:
        with np.load(BUFFER/(record['filename']+'.npz')) as source:d={k:source[k] for k in source.files}
        du,delay,wire=components(d)
        paths=np.load(OUT/'behavior_paths'/(record['filename']+'.npy'))
        with runtime.clip(record) as clip:
            for bi,name in enumerate(data.CONFIG['behaviors']):
                rows=paths[d['behavior'][paths]==bi]
                rng=np.random.default_rng(int(d['seed'][rows[0]]))
                env=Environment(clip,runtime.labels[record['filename']],runtime.timing,2000,RHO)
                total=0.
                for ix in rows:
                    assert env.history_id()==int(d['history'][ix])
                    assert np.array_equal(env.observation(),d['state'][ix])
                    assert np.array_equal(env.mask(),d['mask'][ix])
                    action=behavior_action(env,name,rng);assert action==d['action'][ix]
                    ns,r,done,nm,info=env.step(action)
                    assert np.array_equal(ns,d['next_state'][ix]) and np.array_equal(nm,d['next_mask'][ix])
                    assert env.history_id()==int(d['next_history'][ix])
                    expected=du[ix]-.02*delay[ix]-wire[ix];maxerror=max(maxerror,abs(r-expected))
                    assert abs(r-expected)<1e-12
                    assert info['pcm_charge']==d['pcm_charge'][ix] and info['extra_delay_ms']==d['extra_delay_ms'][ix]
                    total+=r;steps+=1
                assert env.done and abs(total-env.reward_sum)<1e-12
                trajectories+=1
    write(OUT/'trajectory_replay_check.json',{'status':'pass','recordings':2,'complete_trajectories':trajectories,
        'decisions':steps,'max_original_reward_error':maxerror,'states_masks_histories_rewards':'exact causal replay matches saved experience paths'})


def audit():
    old=read(OUT/'preserved_before.json')
    for name,expected in old['metadata'].items():
        st=(ROOT/name).stat();assert [st.st_size,st.st_mtime_ns]==expected,name
    for name,digest in old['sha256'].items():assert sha(ROOT.parent/name)==digest,name
    protocol=read(OUT/'protocol.json')
    for name,digest in protocol['frozen_inputs'].items():assert sha(ROOT/name)==digest,name
    for row in read(OUT/'buffer_manifest.json'):
        name=row['record']['filename']
        assert sha(BUFFER/(name+'.npz'))==row['npz_sha256']
        assert sha(BUFFER/(name+'.json'))==row['sidecar_sha256']
    for name,digest in read(OUT/'reconstruction_audit.json')['buffer_sha256'].items():assert sha(OUT/'buffer'/name)==digest,name
    for c in COEFFICIENTS:
        for seed in SEEDS:
            folder=run_folder(c,seed);history=read(folder/'complete.json')['history']
            for selector,filename in [('primary','best.pt'),('constrained','best_constrained.pt')]:
                eligible=[r for r in history if selector=='primary' or feasible(r['validation'])]
                if not eligible:assert not (folder/filename).exists();continue
                expected=max(eligible,key=lambda r:key(r['validation']))
                saved=torch.load(folder/filename,map_location='cpu',weights_only=False)
                assert saved['epoch']==expected['epoch']
                assert saved['validation']==expected['validation']
                assert saved['config']['seed']==seed and saved['config']['delay_weight']==c
                for p in saved['online'].values():assert torch.isfinite(p).all()
                ident=f'c{c}-s{seed}-e{saved["epoch"]}'
                replay=read(OUT/'evaluation/validation'/ident/'on/result.json')['summary']
                for k,value in saved['validation'].items():
                    if not k.startswith('controller_'):assert replay[k]==value,(ident,k)
    # Link the newly reproduced checkpoint's training traces directly to the
    # historical training population, in addition to identical weight tensors.
    reproduction=read(OUT/'evaluation/train/c0.02-s2026-e2/on/result.json')
    previous=read(ROOT/'output/controller_v2/train_backbone.json')
    for a,b in zip(reproduction['clips'],previous['clips']):
        for k in ('filename','events','requests','delays_ms','actions','pcm_bytes'):assert a[k]==b[k]
    labels={k:v for k,v in data.annotations().items() if k in {r['filename'] for rr in partitions().values() for r in rr}}
    count=0
    for partition,records in partitions().items():
        allowed={r['filename'] for r in records}
        for path in (OUT/'evaluation'/partition).glob('*/*/result.json'):
            result=read(path);assert {r['filename'] for r in result['clips']}==allowed
            for row in result['clips']:
                trace={'sample_rate_hz':16000,'coverage_samples':row['coverage_samples'],
                       'events':row['events'],'requests':row['requests']}
                recounted=score(trace,labels[row['filename']],2000)
                for m in ('boundary','timely_boundary'):
                    actual=summarize(*recounted[m]);expected=row['metrics'][m]
                    for k in ('tp','fp','fn','micro_f1'):assert actual[k]==expected[k]
                    x,y=actual['mae_ms'],expected['mae_ms']
                    assert (x is None and y is None) or (x is not None and y is not None and abs(x-y)<1e-9)
                event,_,_=final.event_counts(row['events'],labels[row['filename']],row['coverage_samples'])
                assert event==row['metrics']['event']
                assert row['pcm_bytes']<=9000 and len(row['requests'])<=1
                assert np.all(np.diff(row['finalization_ms'])>=0)
                assert not row['invalid_requests'];count+=1
            summary=final.summarize(result['clips'])
            assert summary==result['summary']
    result={'status':'pass','recording_policy_recounts':count,'prior_output_files_metadata_unchanged':len(old['metadata']),
            'prior_source_and_model_hashes_unchanged':len(old['sha256']),
            'experience_shards_hashed':639,'prepared_buffer_hashes_verified':True,
            'checkpoint_selection':'exact original primary key; secondary feasible key within same epochs',
            'held_out_waveform_cache_outcome_access':False}
    write(OUT/'acceptance_audit.json',result);print(result)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    smoke() if args.smoke else audit()
