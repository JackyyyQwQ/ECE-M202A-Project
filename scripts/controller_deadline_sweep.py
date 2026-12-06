"""Deadline-only extension of the frozen V1 experiment; previous artifacts are read-only.

Run: ./.conda/bin/python -u scripts/controller_deadline_sweep.py --stage all
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from learned_controller_v1.data import CONFIG, OUT as V1, FrozenRuntime, sha, write_json, annotations
from learned_controller_v1.core import Environment, utility
from learned_controller_v1.experience import generate, headroom
from learned_controller_v1.evaluate import baselines, learned, aggregate, clip_result, paired_bootstrap
from learned_controller_v1.train import train, load_policy
from score_usb_traces import score

OUT = ROOT / 'output/controller_deadline_sweep'
DEADLINES = (1000,1200,1500,2000)
NEW = (1500,2000)
PROTOCOL = {
    'deadlines_ms':list(DEADLINES),'new_training_deadlines_ms':list(NEW),'seed':2026,
    'headroom_groups':96,'headroom_sampling':'proportional event-count strata (0-1, 2-3, 4-6, 7+) by source group; largest-remainder allocation',
    'headroom_search':'unchanged V1: one legal optional action every tenth REPORT-path frame, then REPORT; includes no action',
    'meaningful_headroom_gate':{'pooled_timely_f1_gain_min':.01,'paired_ci95_low_must_exceed':0.,
                              'reference':'immediate REPORT on same training subset'},
    'comparison_partition':'validation; no test-driven changes',
    'test_protocol':'freeze both new experiments after validation, then one final test evaluation per new deadline; reuse old test results',
    'unchanged_v1_configuration':CONFIG,
    'reward_rho':'pooled immediate-REPORT training timely F1, recomputed by original scorer for each deadline',
    'old_policy_rescoring':'validation traces only; fixed decisions/report times, change scoring deadline only',
}


def log(message):print(time.strftime('%H:%M:%S'),message,flush=True)


def cached(path,fn):
    if path.exists():return json.loads(path.read_text())
    value=fn();write_json(path,value);return value


def preserve():
    manifest=OUT/'previous_artifacts_before.json'
    if not manifest.exists():
        paths=[p for p in V1.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
        paths += [ROOT.parent/'Controller_V1_Results.md']
        values={str(p.relative_to(ROOT.parent)):sha(p) for p in paths}
        write_json(manifest,values)
    for file,digest in json.loads((V1/'implementation_hashes.json').read_text()).items():
        assert sha(ROOT/file)==digest,('V1 implementation changed',file)
    for file,digest in json.loads((V1/'provenance.json').read_text())['frozen_files'].items():
        assert sha(ROOT/file)==digest,('Frozen model/legacy file changed',file)
    assert CONFIG==json.loads((V1/'config.json').read_text())


def subset_manifest(records,labels):
    groups=defaultdict(list)
    for r in records:groups[r['source_id']].append(r)
    buckets=defaultdict(list)
    for sid,items in sorted(groups.items()):
        n=sum(len(labels[r['filename']]) for r in items)
        bucket=0 if n<=1 else 1 if n<=3 else 2 if n<=6 else 3
        buckets[bucket].append(sid)
    keys=sorted(buckets)
    raw={k:len(buckets[k])*96/len(groups) for k in keys}
    allocation={k:int(raw[k]) for k in keys}
    for k in sorted(keys,key=lambda k:(-(raw[k]-allocation[k]),k))[:96-sum(allocation.values())]:
        allocation[k]+=1
    rng=np.random.default_rng(2026);selected=[]
    for k in keys:
        ids=rng.choice(buckets[k],allocation[k],replace=False)
        selected.extend(r for sid in ids for r in groups[sid])
    selected=sorted(selected,key=lambda r:r['filename'])
    durations={r['filename']:r['duration_s'] for r in json.loads((ROOT/'output/preparation/resource_setup/dataset_manifest.json').read_text())['datasets']['dcase2019_validation_youtube']['files']}
    def characterize(items):
        presence=Counter();events=Counter()
        for r in items:
            ev=labels[r['filename']];presence.update({x[0] for x in ev});events.update(x[0] for x in ev)
        return {'recordings':len(items),'sources':len({r['source_id'] for r in items}),
                'events':sum(events.values()),'class_recordings':dict(presence),'class_events':dict(events),
                'mean_duration_s':float(np.mean([durations[r['filename']] for r in items]))}
    return {'seed':2026,'partition':'train','records':selected,
            'strata':{k:{'population_groups':len(buckets[k]),'sample_groups':allocation[k]} for k in keys},
            'population':characterize(records),'sample':characterize(selected),
            'split_sha256':sha(V1/'splits.json')}


def rescore(result,deadline,labels):
    """Pure deadline rescoring: preserve decisions, reports, latency and bytes."""
    clips=[]
    for r in result['clips']:
        trace={'sample_rate_hz':16000,'coverage_samples':r['coverage_samples'],
               'events':r['events'],'requests':r['requests']}
        clips.append(clip_result(r,trace,r['delays_ms'],r['actions'],r['pcm_wire_bytes'],
                    labels[r['filename']],deadline,r['controller_ms'],r['invalid_requests']))
    return {'summary':aggregate(clips,deadline),'clips':clips,
            'method':'fixed-trajectory rescoring only; action decisions were not rerun'}


def new_deadline_checks(runtime,records):
    checks=[]
    for d in NEW:
        for r in records[:3]:
            with runtime.clip(r) as clip:
                env=Environment(clip,runtime.labels[r['filename']],runtime.timing,d,.35)
                rng=np.random.default_rng(2026+d);max_queue=0
                while not env.done:
                    obs,mask=env.observation(),env.mask()
                    assert obs.shape==(61,) and np.isfinite(obs).all() and mask[0]
                    max_queue=max(max_queue,float(obs[55]))
                    snap=env.snapshot()
                    for a in np.flatnonzero(mask):
                        env.step(int(a));env.restore(snap)
                        assert np.array_equal(env.observation(),obs)
                    env.step(int(rng.choice(np.flatnonzero(mask))))
                counts=score(env.trace(),env.labels,d)['timely_boundary'][0]
                assert counts==env.counts
                assert np.isclose(env.boundary_sum,utility(counts,.35)-env.initial_utility)
                assert env.bytes<=9000 and env.invalid_requests==0
                checks.append({'deadline':d,'recording':r['filename'],'max_queue_batches':max_queue,'status':'pass'})
    return {'status':'pass','checks':checks}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('assess','all'),default='all')
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    preserve()
    frozen={**PROTOCOL,'v1_split_sha256':sha(V1/'splits.json'),
            'v1_provenance_sha256':sha(V1/'provenance.json'),
            'runner_sha256':sha(__file__)}
    if (OUT/'protocol.json').exists():assert json.loads((OUT/'protocol.json').read_text())==frozen
    else:write_json(OUT/'protocol.json',frozen)
    parts=json.loads((V1/'splits.json').read_text())['partitions']
    labels=annotations()
    sample=cached(OUT/'headroom_subset.json',lambda:subset_manifest(parts['train'],labels))
    records=sample['records']
    log(f'headroom subset: {len(records)} training recordings; classes {sorted(sample["sample"]["class_recordings"])}')
    runtime=FrozenRuntime()
    cached(OUT/'new_deadline_checks.json',lambda:new_deadline_checks(runtime,records))
    validation={}
    # Baselines at both new deadlines are computed BEFORE any new experience generation/training.
    for d in (*NEW,1000,1200):
        folder=OUT/str(d);folder.mkdir(exist_ok=True)
        validation[d]=cached(folder/'validation_baselines.json',lambda d=d:baselines(runtime,parts['validation'],d,progress=log))
        log(f'{d} validation baselines: REPORT={validation[d]["report"]["summary"]["timely_boundary"]["micro_f1"]:.5f}, fixed WAIT={validation[d]["lookahead-one-batch"]["summary"]["timely_boundary"]["micro_f1"]:.5f}')
    source_report=json.loads((V1/'1200/train_report.json').read_text())['report']
    assert [r['filename'] for r in source_report['clips']]==[r['filename'] for r in parts['train']]
    gates={};rhos={}
    for d in DEADLINES:
        folder=OUT/str(d)
        report=cached(folder/'train_report.json',lambda d=d:rescore(source_report,d,labels))
        rhos[d]=report['summary']['timely_boundary']['micro_f1']
        write_json(folder/'rho.json',{'deadline':d,'rho':rhos[d],'partition':'train',
                                     'method':'original scorer on saved immediate-REPORT training trajectories',
                                     'counts':report['summary']['timely_boundary']})
        subset_baselines=cached(folder/'headroom_subset_baselines.json',lambda d=d:baselines(runtime,records,d,progress=log))
        diag=cached(folder/'headroom_expanded.json',lambda d=d:headroom(runtime,records,d,rhos[d]))
        ci=paired_bootstrap({'clips':diag['baseline_clips']},{'clips':diag['oracle_clips']})
        gain=ci['timely_boundary']['point']
        gates[d]={'gain':gain,'paired_ci':ci,'train_controller':d in NEW and gain>=.01 and ci['timely_boundary']['low']>0,
                  'criterion':PROTOCOL['meaningful_headroom_gate']}
        write_json(folder/'headroom_gate.json',gates[d])
        assert diag['baseline']['timely_boundary']==subset_baselines['report']['summary']['timely_boundary']
        log(f'{d} rho={rhos[d]:.6f}, headroom +{100*gain:.2f} pp, CI low {100*ci["timely_boundary"]["low"]:.2f} pp, train={gates[d]["train_controller"]}')
    fixed={}
    for label,path in [('REPORT',OUT/'1200/validation_baselines.json'),
                       ('learned1000',V1/'1000/training/best_validation.json'),
                       ('learned1200',V1/'1200/training/best_validation.json')]:
        saved=json.loads(path.read_text());saved=saved['report'] if label=='REPORT' else saved
        fixed[label]={d:rescore(saved,d,labels)['summary'] for d in DEADLINES}
    write_json(OUT/'validation_fixed_trajectory_rescoring.json',fixed)
    if args.stage=='assess':log('assessment completed');return
    for d in (1000,1200):
        validation[d]['learned']=json.loads((V1/str(d)/'training/best_validation.json').read_text())
    for d in NEW:
        if not gates[d]['train_controller']:
            log(f'{d}: training omitted by prespecified training-only headroom gate');continue
        folder=OUT/str(d)
        generate(runtime,parts['train'][:12],d,rhos[d],folder/'smoke_experiences',log)
        train(runtime,parts['train'][:12],parts['validation'][:4],d,rhos[d],folder/'smoke_experiences',folder/'smoke_training',epochs=2,progress=log)
        generate(runtime,parts['train'],d,rhos[d],folder/'experiences',log)
        train(runtime,parts['train'],parts['validation'],d,rhos[d],folder/'experiences',folder/'training',progress=log)
        validation[d]['learned']=json.loads((folder/'training/best_validation.json').read_text())
    ranking=[]
    freeze={'protocol_sha256':sha(OUT/'protocol.json'),'headroom_gates':gates,'deadlines':{}}
    for d in DEADLINES:
        comparisons={p:{**v['summary'],'paired_vs_report':paired_bootstrap(validation[d]['report'],v),
                       'paired_vs_guarded':paired_bootstrap(validation[d]['guarded-no-pcm'],v)} for p,v in validation[d].items()}
        write_json(OUT/str(d)/'validation_comparison.json',comparisons)
        if 'learned' in comparisons:
            r=comparisons['learned'];ranking.append({'deadline':d,**r})
        if d not in NEW:continue
        freeze['deadlines'][d]={'trained':gates[d]['train_controller']}
        if gates[d]['train_controller']:
            policy,saved=load_policy(OUT/str(d)/'training/best.pt')
            freeze['deadlines'][d].update(checkpoint_sha256=sha(OUT/str(d)/'training/best.pt'),
                selected_epoch=saved['epoch'],overhead_ms=saved['validation']['controller_p95_ms'])
        best_baseline=max(validation[d],key=lambda p:(validation[d][p]['summary']['timely_boundary']['micro_f1'],
                         -validation[d][p]['summary']['mean_frame_delay_ms'],-validation[d][p]['summary']['pcm_bytes']) if p!='learned' else (-1,0,0))
        freeze['deadlines'][d]['best_validation_baseline']=best_baseline
    ranking.sort(key=lambda r:(-r['timely_boundary']['micro_f1'],r['mean_frame_delay_ms'],r['pcm_bytes']))
    write_json(OUT/'validation_deadline_ranking.json',ranking)
    freeze['validation_ranked_deadlines']=[r['deadline'] for r in ranking]
    freeze_path=OUT/'pre_test_freeze.json'
    # JSON round-trip normalizes integer dictionary keys on resume.
    freeze=json.loads(json.dumps(freeze))
    if freeze_path.exists():assert json.loads(freeze_path.read_text())==freeze
    else:write_json(freeze_path,freeze)
    log('both new experiments frozen after validation; starting final test evaluations')
    all_test={}
    for d in (1000,1200):all_test[d]=json.loads((V1/str(d)/'comparison.json').read_text())
    for d in NEW:
        folder=OUT/str(d);settings=freeze['deadlines'][str(d)]
        tests=cached(folder/'test_baselines.json',lambda d=d:baselines(runtime,parts['test'],d,progress=log))
        if settings['trained']:
            policy,_=load_policy(folder/'training/best.pt')
            assert sha(folder/'training/best.pt')==settings['checkpoint_sha256']
            tests['learned']=cached(folder/'test_learned.json',lambda d=d:learned(runtime,parts['test'],d,policy))
            tests['learned-overhead']=cached(folder/'test_learned_overhead.json',lambda d=d:learned(runtime,parts['test'],d,policy,settings['overhead_ms']))
        comparisons={p:{**v['summary'],'paired_vs_report':paired_bootstrap(tests['report'],v),
                       'paired_vs_guarded':paired_bootstrap(tests['guarded-no-pcm'],v),
                       'paired_vs_validation_selected_baseline':paired_bootstrap(tests[settings['best_validation_baseline']],v)} for p,v in tests.items()}
        write_json(folder/'test_comparison.json',comparisons);all_test[d]=comparisons
        log(f'{d} final test: REPORT={comparisons["report"]["timely_boundary"]["micro_f1"]:.5f}, learned={comparisons.get("learned",{}).get("timely_boundary",{}).get("micro_f1")}')
    write_json(OUT/'all_deadlines_test_comparison.json',all_test)
    with (OUT/'all_deadlines_test_comparison.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['deadline_ms','policy','timely_F1','boundary_F1','mean_delay_ms','p95_delay_ms','pcm_bytes','REPORT','WAIT','REFINE'])
        for d,rows in all_test.items():
            for p,r in rows.items():w.writerow([d,p,r['timely_boundary']['micro_f1'],r['boundary']['micro_f1'],r['mean_frame_delay_ms'],r['p95_frame_delay_ms'],r['pcm_bytes'],r['actions'].get('REPORT',0),r['actions'].get('LOOKAHEAD',0),r['actions'].get('REFINE',0)])
    previous=json.loads((OUT/'previous_artifacts_before.json').read_text())
    for path,digest in previous.items():assert sha(ROOT.parent/path)==digest,('Previous artifact changed',path)
    write_json(OUT/'preservation_audit.json',{'status':'pass','previous_files_verified':len(previous),
                'split_sha256':sha(V1/'splits.json'),'frozen_v1_implementation_unchanged':True})
    log('deadline sweep complete; previous artifacts preserved')


if __name__=='__main__':main()
