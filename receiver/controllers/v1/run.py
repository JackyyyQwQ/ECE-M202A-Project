"""Reproducible execution: python -m learned_controller_v1.run --stage all."""
import argparse
import csv
import json
import time
from pathlib import Path

from .data import CONFIG,OUT,ROOT,setup,FrozenRuntime,write_json,sha
from .tests import run as acceptance
from .evaluate import baselines,learned,paired_bootstrap
from .experience import generate,headroom
from .train import train,load_policy


def progress(message):
    print(time.strftime('%H:%M:%S'),message,flush=True)


def cached_json(path,fn):
    if path.exists():return json.loads(path.read_text())
    result=fn();write_json(path,result);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('checks','smoke','all'),default='all')
    parser.add_argument('--deadlines',type=int,nargs='+',default=[1200,1000])
    args=parser.parse_args()
    split=setup();parts=split['partitions']
    progress(f'splits: { {k:len(v) for k,v in parts.items()} }')
    runtime=FrozenRuntime()
    if not (OUT/'acceptance_checks.json').exists():
        acceptance(runtime,parts['train']);progress('acceptance checks passed')
    sources={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'learned_controller_v1').glob('*.py'))}
    if (OUT/'implementation_hashes.json').exists():
        assert json.loads((OUT/'implementation_hashes.json').read_text())==sources,'Implementation changed after experiment freeze'
    else:write_json(OUT/'implementation_hashes.json',sources)
    if args.stage=='checks':return
    for deadline in args.deadlines:
        folder=OUT/str(deadline);folder.mkdir(exist_ok=True)
        report=cached_json(folder/'train_report.json',lambda:baselines(runtime,parts['train'],deadline,['report'],progress))
        rho=report['report']['summary']['timely_boundary']['micro_f1']
        write_json(folder/'rho.json',{'deadline':deadline,'rho':rho,'partition':'train',
                                    'pooled_counts':report['report']['summary']['timely_boundary']})
        progress(f'{deadline} training rho={rho:.6f}')
        diag=cached_json(folder/'headroom.json',lambda:headroom(runtime,parts['train'][:CONFIG['oracle_clips']],deadline,rho))
        progress(f'{deadline} headroom REPORT={diag["baseline"]["timely_boundary"]["micro_f1"]:.5f}, oracle={diag["oracle"]["timely_boundary"]["micro_f1"]:.5f}')
        smoke_train=parts['train'][:CONFIG['smoke_train_clips']]
        smoke_val=parts['validation'][:CONFIG['smoke_validation_clips']]
        generate(runtime,smoke_train,deadline,rho,folder/'smoke_experiences',progress)
        train(runtime,smoke_train,smoke_val,deadline,rho,folder/'smoke_experiences',folder/'smoke_training',CONFIG['smoke_epochs'],progress)
        progress(f'{deadline} smoke training passed')
        if args.stage=='smoke':continue
        generate(runtime,parts['train'],deadline,rho,folder/'experiences',progress)
        full=train(runtime,parts['train'],parts['validation'],deadline,rho,folder/'experiences',folder/'training',progress=progress)
        policy,checkpoint=load_policy(folder/'training/best.pt')
        # Freeze settings and checkpoint before opening test trajectories/labels.
        overhead=checkpoint['validation']['controller_p95_ms']
        frozen={'checkpoint_sha256':sha(folder/'training/best.pt'),'selected_epoch':checkpoint['epoch'],
                'config':checkpoint['config'],'overhead_ms':overhead,'overhead_source':'selected checkpoint validation p95 NN-selection time',
                'split_sha256':sha(OUT/'splits.json')}
        freeze_path=folder/'test_freeze.json'
        if freeze_path.exists():assert json.loads(freeze_path.read_text())==frozen
        else:write_json(freeze_path,frozen)
        test=cached_json(folder/'test_baselines.json',lambda:baselines(runtime,parts['test'],deadline,progress=progress))
        test['learned']=cached_json(folder/'test_learned.json',lambda:learned(runtime,parts['test'],deadline,policy))
        test['learned-overhead']=cached_json(folder/'test_learned_overhead.json',lambda:learned(runtime,parts['test'],deadline,policy,overhead))
        comparison={name:{**r['summary'],'paired_vs_report':paired_bootstrap(test['report'],r),
                          'paired_vs_guarded':paired_bootstrap(test['guarded-no-pcm'],r)} for name,r in test.items()}
        write_json(folder/'comparison.json',comparison)
        with (folder/'comparison.csv').open('w') as f:
            writer=csv.writer(f);writer.writerow(['policy','timely_F1','boundary_F1','mean_delay_ms','p95_delay_ms','bytes','late_frames'])
            for name,r in comparison.items():writer.writerow([name,r['timely_boundary']['micro_f1'],r['boundary']['micro_f1'],r['mean_frame_delay_ms'],r['p95_frame_delay_ms'],r['pcm_bytes'],r['late_frames']])
        progress(f'{deadline} held-out evaluation complete: REPORT={comparison["report"]["timely_boundary"]["micro_f1"]:.5f}, learned={comparison["learned"]["timely_boundary"]["micro_f1"]:.5f}')
    progress('requested stages complete')


if __name__=='__main__':main()
