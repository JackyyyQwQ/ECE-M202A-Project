"""Run: ./.conda/bin/python -u -m learned_controller_v2.run --stage all"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

from .config import *
from .policy import Backbone, Gate, UncertaintyGate, load_gate, predictions
from .tables import generate, load_tables, replay, evaluate_lookup, table_paths
from .training import fit, save_defer_targets, table_scores, defer_targets, choice_diagnostics
from .diagnostics import headroom
from .checks import run as checks, same_outcome
from learned_controller_v1.data import FrozenRuntime
from learned_controller_v1.evaluate import paired_bootstrap, aggregate, baselines
from learned_controller_v1.train import load_policy


def cached(path, function):
    if path.exists():
        return read(path)
    result = function(); write_json(path, result); return result


def pilot(runtime, backbone, parts):
    result = {}
    for part, n in [('train',12), ('validation',4)]:
        result[part] = generate(runtime, parts[part][:n], backbone, part)
    write_json(OUT / 'pilot_generation.json', result)
    train = load_tables('train', parts['train'][:12]); val = load_tables('validation', parts['validation'][:4])
    checks(runtime, parts['train'][:3], backbone, train[:3])
    cached(OUT / 'pilot_headroom.json', lambda: headroom(train))
    fit('A',2026,train,val,OUT/'smoke/A',epochs=2)
    a,_ = load_gate(OUT/'smoke/A',backbone)
    def targets(tables):
        return [defer_targets(arr,predictions(a.model,arr['state'][arr['candidate_frame']],'A')[1],a.threshold)[0] for arr,_ in tables]
    fit('B',2026,train,val,OUT/'smoke/B',targets(train),targets(val),epochs=2)
    for name in ['A','B']:
        policy,_ = load_gate(OUT/'smoke'/name,backbone)
        actual = replay(runtime,parts['validation'][:4],policy)
        expected = read(OUT/'smoke'/name/'best_validation.json')
        for x,y in zip(actual['clips'],expected['clips']):
            same_outcome(x,y)
    write_json(OUT/'smoke/complete.json', {'status':'pass','train':12,'validation':4,'epochs_each':2,
               'A_B_lookup_equals_replay':True,
               'precision_adjustment':'MAE-only comparison tolerance 1e-9 ms for scorer set-order summation; counts/F1/events/actions exact'})
    log('correctness and smoke A/B replay checks passed')


def ordered_jobs(parts):
    diagnostic = read(SWEEP/'headroom_subset.json')['records']
    selected = {r['filename'] for r in diagnostic}
    train = diagnostic + [r for r in parts['train'] if r['filename'] not in selected]
    return [('train',r) for r in train] + [('validation',r) for r in parts['validation']]


def shard(worker, workers):
    runtime = FrozenRuntime(); backbone = Backbone(); parts = partitions()
    jobs = ordered_jobs(parts)[worker::workers]
    result = {}
    for part in ('train','validation'):
        records = [r for p,r in jobs if p == part]
        result[part] = generate(runtime,records,backbone,part)
    write_json(OUT/f'generation/worker{worker}_complete.json',result)


def generate_parallel(parts, workers=4):
    folder = OUT/'generation'; folder.mkdir(exist_ok=True)
    jobs = ordered_jobs(parts)
    if all(all(p.exists() for p in table_paths(part,r)) for part,r in jobs):
        log('all train/validation tables already present'); return
    processes = []; handles = []
    for i in range(workers):
        handle = (folder/f'worker{i}.log').open('a'); handles.append(handle)
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1')
        cmd = [sys.executable,'-u','-m','learned_controller_v2.run','--stage','shard',
               '--worker',str(i),'--workers',str(workers)]
        processes.append(subprocess.Popen(cmd,stdout=handle,stderr=subprocess.STDOUT,cwd=ROOT,env=env))
    diagnostic = read(SWEEP/'headroom_subset.json')['records']
    last = 0
    while any(p.poll() is None for p in processes):
        if time.monotonic()-last >= 30:
            n = {part:sum(table_paths(part,r)[1].exists() for r in parts[part]) for part in parts}
            log(f'parallel generation complete shards: {n}')
            last = time.monotonic()
        if not (OUT/'training_headroom_96.json').exists() and all(table_paths('train',r)[1].exists() for r in diagnostic):
            result = headroom(load_tables('train',diagnostic))
            write_json(OUT/'training_headroom_96.json', result)
            log(f'96 training headroom: B {result["baseline"]["timely_boundary"]["micro_f1"]:.5f}, net oracle {result["net_oracle"]["timely_boundary"]["micro_f1"]:.5f}, positive clips {result["fraction_clips_with_positive_net_option"]:.3f}')
        time.sleep(2)
    for handle in handles:
        handle.close()
    assert all(p.returncode == 0 for p in processes), 'generation worker failed; inspect generation/worker*.log, completed shards are reusable'


def compare_results(results):
    rows = {}
    for name,result in results.items():
        summary = dict(result['summary'])
        clips = result['clips']
        requests = sum(len(c['requests']) for c in clips)
        summary.update(requests_per_clip=requests/len(clips),
                       fraction_clips_requesting=sum(bool(c['requests']) for c in clips)/len(clips),
                       mean_episode_return=float(np.mean([c.get('return_value',0) for c in clips])) if all('return_value' in c for c in clips) else None)
        for reference in ('backbone','report','guarded-no-pcm'):
            summary['paired_vs_'+reference] = paired_bootstrap(results[reference],result)
        rows[name] = summary
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('pilot','all','shard'),default='all')
    parser.add_argument('--worker',type=int,default=0); parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if args.stage == 'shard':
        shard(args.worker,args.workers); return
    setup()
    sources = {str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'learned_controller_v2').glob('*.py')}
    path=OUT/'implementation_hashes.json'
    if path.exists():
        assert read(path)==sources
    else:
        write_json(path,sources)
    parts=partitions(); runtime=FrozenRuntime(); backbone=Backbone()
    if not (OUT/'smoke/complete.json').exists():
        pilot(runtime,backbone,parts)
    if args.stage == 'pilot':
        return
    generate_parallel(parts,args.workers)
    train=load_tables('train',parts['train']); val=load_tables('validation',parts['validation'])
    cached(OUT/'training_headroom_96.json',lambda:headroom(load_tables('train',read(SWEEP/'headroom_subset.json')['records'])))
    cached(OUT/'training_headroom_full.json',lambda:headroom(train))
    for part,tables in [('train',train),('validation',val)]:
        cached(OUT/f'{part}_backbone.json',lambda tables=tables:evaluate_lookup(tables))
        original,_=load_policy(CHECKPOINT)
        cached(OUT/f'{part}_original_v1.json',lambda part=part:replay(runtime,parts[part],original))
    legacy=cached(OUT/'validation_legacy_baselines.json',lambda:baselines(runtime,parts['validation'],DEADLINE,progress=log))
    results=dict(legacy)
    results['backbone']=read(OUT/'validation_backbone.json')
    results['original-v1']=read(OUT/'validation_original_v1.json')
    results['backbone-uncertainty']=cached(OUT/'validation_backbone_uncertainty.json',lambda:replay(runtime,parts['validation'],UncertaintyGate(backbone)))
    fit('A',2026,train,val,OUT/'A/2026')
    continuation,_=load_gate(OUT/'A/2026',backbone)
    ty=save_defer_targets(train,'train',continuation,OUT/'A/2026/best.pt')
    vy=save_defer_targets(val,'validation',continuation,OUT/'A/2026/best.pt')
    fit('B',2026,train,val,OUT/'B/2026',ty,vy)
    selected={}; repeat_decisions={}
    for kind in ('A','B'):
        result=read(OUT/kind/'2026/best_validation.json')
        gain=result['summary']['timely_boundary']['micro_f1']-results['backbone']['summary']['timely_boundary']['micro_f1']
        promising=gain>=.001 and result['summary']['actions'].get('REFINE',0)>0
        repeat_decisions[kind]={'validation_gain':gain,'repeat':promising,'rule':CONFIG['promising_repeat_rule']}
        seeds=[2026]+(CONFIG['repeat_seeds'] if promising else [])
        for seed in seeds:
            if seed!=2026:
                fit(kind,seed,train,val,OUT/kind/str(seed),ty if kind=='B' else None,vy if kind=='B' else None)
            folder=OUT/kind/str(seed)
            gate,saved=load_gate(folder,backbone)
            lookup=read(folder/'best_validation.json')
            nominal=cached(folder/'validation_direct.json',lambda gate=gate:replay(runtime,parts['validation'],gate))
            for x,y in zip(nominal['clips'],lookup['clips']):
                same_outcome(x,y)
            overhead=nominal['summary']['controller_p95_ms']
            overhead_result=cached(folder/'validation_overhead.json',lambda gate=gate,overhead=overhead:replay(runtime,parts['validation'],gate,overhead))
            name=f'V2-{kind}-seed{seed}'
            results[name]=nominal; results[name+'-overhead']=overhead_result
            selected[name]={'checkpoint_sha256':sha(folder/'best.pt'),'epoch':saved['epoch'],
                            'threshold':saved['threshold'],'observation_selection_p95_ms':overhead,
                            'lookup_equals_full_replay':True,'primary':seed==2026}
            # Preserve training regression and realized decision diagnostics at selected checkpoint.
            tr_outputs,tr_scores=table_scores(gate.model,train,kind)
            train_result=evaluate_lookup(train,tr_scores,gate.threshold)
            from .training import regression_metrics
            targets=ty if kind=='B' else [a['g'][:,None] for a,_ in train]
            write_json(folder/'training_diagnostics.json',{'regression':regression_metrics(np.concatenate(targets),np.concatenate(tr_outputs)),
                        'decisions':choice_diagnostics(train_result,train),'summary':train_result['summary']})
    write_json(OUT/'repeat_seed_decisions.json',repeat_decisions)
    # Backbone overhead uses the same observation+selection convention as gates.
    base_direct=cached(OUT/'validation_backbone_direct.json',lambda:replay(runtime,parts['validation'],backbone))
    for x,y in zip(base_direct['clips'],results['backbone']['clips']):
        same_outcome(x,y)
    results['backbone']=base_direct
    results['backbone-overhead']=cached(OUT/'validation_backbone_overhead.json',lambda:replay(runtime,parts['validation'],backbone,base_direct['summary']['controller_p95_ms']))
    write_json(OUT/'selected_settings.json',{'protocol_sha256':sha(OUT/'protocol.json'),'continuation_A_sha256':sha(OUT/'A/2026/best.pt'),
                'models':selected,'evaluation_partition':'validation only','optional_ablations':'not performed; decision documented in report'})
    write_json(OUT/'validation_comparison.json',compare_results(results))
    preservation_audit()
    write_json(OUT/'complete.json',{'status':'pass','train_recordings':len(train),'validation_recordings':len(val),
                'train_candidates':sum(len(a['g']) for a,_ in train),'validation_candidates':sum(len(a['g']) for a,_ in val),
                'internal_test_evaluated':False,'full_selected_validation_lookup_equivalence':True})
    log('V2 complete; validation only; all original artifacts preserved')


if __name__=='__main__':
    main()
