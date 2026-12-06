"""Descriptive validation comparisons; the frozen grid is never expanded."""
import csv
from .common import *
from learned_controller_v1_1.analyze import summary_row,rewards
from final_evaluation.analyze import group_bootstrap,intervals
from .run import best


def fetch(c):return read(location(c['model'],c['wait_label'],c['refine_label'])/'result.json')
def ident(c):return f"{c['model']['id']}/{c['wait_label']}/{c['refine_label']}"


def analyze():
    assert (OUT/'replays_complete.json').exists()
    a=read(OUT/'stage_A_selections.json');b=read(OUT/'stage_B_selections.json')
    rows=[];loaded={}
    for p in sorted((OUT/'validation').glob('*/*/result.json')):
        result=read(p);c=result['configuration'];s=c['model'];name=ident(c);loaded[name]=result
        rows.append(summary_row(result,id=name,model=s['id'],coefficient=s['coefficient'],seed=s['seed'],
            wait_label=c['wait_label'],refine_label=c['refine_label'],wait_margin=c['wait_margin'],refine_margin=c['refine_margin'],
            requests=result['summary']['requests'],mean_reward_native=rewards(result,s['coefficient']),
            mean_reward_002=rewards(result,.02),mean_reward_0005=rewards(result,.005)))
    with (OUT/'grid_results.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    byid={r['id']:r for r in rows}
    groups=sorted({r['source_id'] for r in partitions()['validation']})
    draws=np.random.default_rng(2026).integers(len(groups),size=(2000,len(groups)))
    weights=np.array([np.bincount(d,minlength=len(groups)) for d in draws])
    np.savez_compressed(OUT/'bootstrap_draws.npz',draws=draws,groups=groups)
    boot={}
    def stat(name):
        if name not in boot:boot[name]=group_bootstrap(loaded[name],groups,weights)
        return boot[name]
    for name in ('REPORT','Guarded-no-PCM','V1-2000'):
        loaded[name]=read(PREVIOUS/'evaluation/validation'/name/'on/result.json')
        byid[name]=summary_row(loaded[name],id=name,mean_reward_002=rewards(loaded[name],.02),mean_reward_0005=rewards(loaded[name],.005))
    categories={};comparisons={}
    for s in specs():
        name=s['id'];zero=ident(config(s,'zero','zero'))
        chosen={'zero_full':zero,'zero_no_refine':ident(config(s,'zero','off'))}
        for stage,selected in [('A',a),('B',b)]:
            for selector in ('constrained','unconstrained'):
                chosen[f'{stage}_{selector}']=ident(selected[name][selector]['configuration'])
        for selector in ('constrained','unconstrained'):
            selected=best([v for v in loaded.values() if v.get('configuration',{}).get('model',{}).get('id')==name],selector=='constrained')
            chosen['final_'+selector]=ident(selected['configuration'])
        categories[name]=chosen;comparisons[name]={}
        for category,target in chosen.items():
            comparisons[name][category]={ref:intervals(stat(target)-stat(ref))
                for ref in (zero,'REPORT','Guarded-no-PCM','V1-2000')}
        for selector in ('constrained','unconstrained'):
            c=b[name][selector]['configuration'];off=ident(config(s,c['wait_label'],'off'))
            comparisons[name]['B_'+selector]['same_WAIT_REFINE_off']=intervals(stat(ident(c))-stat(off))
    numeric=['timely_f1','boundary_f1','event_f1','mean_delay_ms','p95_delay_ms','REPORT','WAIT','REFINE',
        'report_fraction','wait_fraction','refine_fraction','pcm_bytes','pcm_bytes_per_recording','total_wire_bytes_estimate',
        'mean_reward_native','mean_reward_002','mean_reward_0005','requests']
    families={}
    for c in (.02,.005):
        ss=[s for s in specs() if s['coefficient']==c]
        for category in next(iter(categories.values())):
            ids=[categories[s['id']][category] for s in ss];rr=[byid[x] for x in ids]
            mean_stat=np.mean([stat(x) for x in ids],axis=0)
            zero_stat=np.mean([stat(categories[s['id']]['zero_full']) for s in ss],axis=0)
            families[f'{c}/{category}']={'ids':ids,'metrics':{k:{'mean':float(np.mean([r[k] for r in rr])),
                'sample_sd':float(np.std([r[k] for r in rr],ddof=1))} for k in numeric},
                'feasible_seeds':sum(r['latency_feasible'] for r in rr),'vs_zero':intervals(mean_stat-zero_stat),
                'vs_guarded':intervals(mean_stat-stat('Guarded-no-PCM')),
                'vs_original':intervals(mean_stat-stat('V1-2000')),'vs_REPORT':intervals(mean_stat-stat('REPORT'))}
    # Scan every neighboring margin pair, including per-recording reversals.
    monotonic=[]
    for s in specs():
        chains=[('WAIT','off',[config(s,w,'off') for w in LABELS])]
        anchors=list(dict.fromkeys(c['wait_label'] for c in read(OUT/'stage_B_plan.json')['configurations'] if c['model']['id']==s['id']))
        chains += [('REFINE',w,[config(s,w,r) for r in LABELS]) for w in anchors]
        for action,anchor,chain in chains:
            for x,y in zip(chain,chain[1:]):
                left,right=loaded[ident(x)],loaded[ident(y)];ls,rs=left['summary'],right['summary']
                pairs=list(zip(left['clips'],right['clips']))
                monotonic.append({'model':s['id'],'action':action,'other_action_setting':anchor,'from':ident(x),'to':ident(y),
                    'mean_delay_change_ms':rs['mean_frame_delay_ms']-ls['mean_frame_delay_ms'],
                    'p95_delay_change_ms':rs['p95_frame_delay_ms']-ls['p95_frame_delay_ms'],
                    'F1_change':rs['timely_boundary']['micro_f1']-ls['timely_boundary']['micro_f1'],
                    'requests_change':rs['requests']-ls['requests'],
                    'recordings_mean_delay_increased':int(sum(np.mean(yr['delays_ms'])>np.mean(xr['delays_ms'])+1e-8 for xr,yr in pairs)),
                    'recordings_p95_delay_increased':int(sum(np.percentile(yr['delays_ms'],95)>np.percentile(xr['delays_ms'],95)+1e-8 for xr,yr in pairs))})
    result={'grid_rows':rows,'comparators':{k:byid[k] for k in ('REPORT','Guarded-no-PCM','V1-2000')},
        'categories':categories,'selected_rows':{m:{k:byid[v] for k,v in cats.items()} for m,cats in categories.items()},
        'families':families,'comparisons':comparisons,'margin_successive_differences':monotonic,
        'bootstrap':{'samples':2000,'seed':2026,'source_groups':len(groups),'descriptive_after_validation_selection':True}}
    write(OUT/'analysis.json',result)
    np.savez_compressed(OUT/'bootstrap_statistics.npz',**boot)
    print('Analysis complete',len(rows),'grid configurations;',len(monotonic),'adjacent comparisons',flush=True)
    return result


if __name__=='__main__':analyze()
