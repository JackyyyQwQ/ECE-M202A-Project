"""Additional fixed validation comparators under identical V1 arrival-draining mechanics."""
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from learned_controller_v2.config import OUT, DEADLINE, RHO, read, write_json, partitions, sha
from learned_controller_v2.tables import finish_result
from learned_controller_v1.core import Environment, baseline_action
from learned_controller_v1.data import FrozenRuntime
from learned_controller_v1.evaluate import aggregate, paired_bootstrap


def main():
    protocol={'policies':['report','guarded-no-pcm'], 'partition':'validation',
              'definition':'existing V1 baseline_action with guard=200 for guarded adaptive-no-pcm; unchanged V1 Environment; assert legal actions, no fallback modifications',
              'purpose':'separate arrival-draining comparator from original legacy results; no training or selection change',
              'source_sha256':sha(__file__)}
    path=OUT/'matched_baseline_protocol.json'
    if path.exists():assert read(path)==protocol
    else:write_json(path,protocol)
    runtime=FrozenRuntime();records=partitions()['validation'];results={}
    for name in protocol['policies']:
        destination=OUT/f'validation_matched_{name}.json'
        if destination.exists():results[name]=read(destination);continue
        clips=[]
        for record in records:
            with runtime.clip(record) as clip:
                env=Environment(clip,runtime.labels[record['filename']],runtime.timing,DEADLINE,RHO)
                actions=[];durations=[]
                while not env.done:
                    start=time.perf_counter_ns()
                    action=baseline_action(env,'adaptive-no-pcm' if name=='guarded-no-pcm' else 'report',200 if name=='guarded-no-pcm' else 0)
                    durations.append((time.perf_counter_ns()-start)/1e6)
                    assert env.mask()[action]
                    actions.append(action);env.step(action)
                clips.append(finish_result(env,record,actions,durations))
        results[name]={'summary':aggregate(clips,DEADLINE),'clips':clips}
        write_json(destination,results[name])
    legacy=read(OUT/'validation_legacy_baselines.json')
    comparison={name:{**value['summary'],'paired_vs_legacy_same_policy':paired_bootstrap(legacy[name],value)} for name,value in results.items()}
    for name in read(OUT/'selected_settings.json')['models']:
        kind=name.split('-')[1];seed=name.split('seed')[1]
        learned=read(OUT/kind/seed/'validation_direct.json')
        comparison[name]={'paired_vs_matched_guarded':paired_bootstrap(results['guarded-no-pcm'],learned),
                          'paired_vs_matched_report':paired_bootstrap(results['report'],learned)}
    comparison['backbone']={'paired_vs_matched_guarded':paired_bootstrap(results['guarded-no-pcm'],read(OUT/'validation_backbone_direct.json'))}
    write_json(OUT/'validation_matched_comparison.json',comparison)
    print('Matched baseline validation complete')


if __name__=='__main__':main()
