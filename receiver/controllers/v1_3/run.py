from .common import *
from .checks import checks
from .generate import generate
from .train import fit


def screen(results):
    original=read(OUT/'original_validation.json')['summary'];train=read(OUT/'original_diagnostic.json')['summary']
    ss=[r['selected_updated']['summary'] for r in results]
    conditions={
        'three_seeds':len(results)==3,
        'family_F1_within_half_pp':np.mean([s['timely_boundary']['micro_f1'] for s in ss])>=original['timely_boundary']['micro_f1']-.005,
        'each_F1_within_one_pp':all(s['timely_boundary']['micro_f1']>=original['timely_boundary']['micro_f1']-.01 for s in ss),
        'each_mean_900_p95_1450':all(s['mean_frame_delay_ms']<=900 and s['p95_frame_delay_ms']<=1450 for s in ss),
        'diagnostic_F1_within_one_pp':all(r['diagnostic_summary']['timely_boundary']['micro_f1']>=train['timely_boundary']['micro_f1']-.01 for r in results)}
    return {'expand':bool(all(conditions.values())),'conditions':{k:bool(v) for k,v in conditions.items()},'summaries':ss}


def main():
    setup();torch.set_num_threads(1);runtime=Runtime();checks(runtime)
    stage1=OUT/'targets/round1';generate(runtime,diagnostic(),CHECKPOINT,stage1,1)
    pilots=[fit(runtime,OUT/f'round1/pilot/{seed}',stage1,diagnostic(),CHECKPOINT,seed,True) for seed in SEEDS]
    gate=screen(pilots);write(OUT/'round1_expansion.json',gate);print('Round1 expansion',gate['expand'],gate['conditions'],flush=True)
    if gate['expand']:
        generate(runtime,partitions()['train'],CHECKPOINT,stage1,1)
        first=[fit(runtime,OUT/f'round1/full/{seed}',stage1,partitions()['train'],CHECKPOINT,seed) for seed in SEEDS]
        first_scope='full'
    else:first=pilots;first_scope='pilot'
    original=read(OUT/'original_validation.json')['summary']
    catastrophic=any(r['selected_updated']['summary']['timely_boundary']['micro_f1']<original['timely_boundary']['micro_f1']-.02 or
                     r['selected_updated']['summary']['mean_frame_delay_ms']>1000 or r['selected_updated']['summary']['p95_frame_delay_ms']>1600 for r in first)
    if catastrophic:
        write(OUT/'round2_expansion.json',{'expand':False,'catastrophic_round1_stop':True})
        write(OUT/'complete.json',{'round1_scope':first_scope,'round1':first,'round2':[],'round2_scope':'not run: catastrophic safety stop'});return
    second_pilots=[]
    for seed,prior in zip(SEEDS,first):
        checkpoint=ROOT/prior['selected_updated']['checkpoint'];folder=OUT/f'targets/round2/{seed}'
        generate(runtime,diagnostic(),checkpoint,folder,2,stage1)
        second_pilots.append(fit(runtime,OUT/f'round2/pilot/{seed}',folder,diagnostic(),checkpoint,seed,True))
    gate2=screen(second_pilots);write(OUT/'round2_expansion.json',gate2);print('Round2 expansion',gate2['expand'],gate2['conditions'],flush=True)
    if gate2['expand']:
        # Earlier state retention for all records requires the matching Round-1
        # original-policy dataset even if Round 1 did not pass full fitting.
        generate(runtime,partitions()['train'],CHECKPOINT,stage1,1)
        second=[]
        for seed,prior in zip(SEEDS,first):
            checkpoint=ROOT/prior['selected_updated']['checkpoint'];folder=OUT/f'targets/round2/{seed}'
            generate(runtime,partitions()['train'],checkpoint,folder,2,stage1)
            second.append(fit(runtime,OUT/f'round2/full/{seed}',folder,partitions()['train'],checkpoint,seed))
        second_scope='full'
    else:second=second_pilots;second_scope='pilot'
    write(OUT/'complete.json',{'round1_scope':first_scope,'round1':first,'round2_scope':second_scope,'round2':second})


if __name__=='__main__':main()
