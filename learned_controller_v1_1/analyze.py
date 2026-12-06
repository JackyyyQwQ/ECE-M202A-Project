"""Saved replay comparisons, paired group intervals and fixed-seed summaries."""
import csv
import numpy as np
from final_evaluation.analyze import group_bootstrap, intervals, METRICS
from .common import *


def load_result(partition,ident,mode='on'):
    return read(OUT/'evaluation'/partition/ident/mode/'result.json')


def summary_row(result,**extra):
    s=result['summary'];a=s['actions']
    return {**extra,'timely_f1':s['timely_boundary']['micro_f1'],'boundary_f1':s['boundary']['micro_f1'],
        'event_f1':s['event']['micro_f1'],'event_macro_f1':s['event']['macro_f1'],
        'mean_delay_ms':s['mean_frame_delay_ms'],'p95_delay_ms':s['p95_frame_delay_ms'],
        'REPORT':a.get('REPORT',0),'WAIT':a.get('LOOKAHEAD',0),'REFINE':a.get('REFINE',0),
        'report_fraction':a.get('REPORT',0)/s['frames'],'wait_fraction':a.get('LOOKAHEAD',0)/s['frames'],
        'refine_fraction':a.get('REFINE',0)/s['frames'],
        'pcm_bytes':s['pcm_bytes'],'pcm_bytes_per_recording':s['pcm_bytes']/s['recordings'],
        'compact_stream_wire_bytes_estimate':s['compact_stream_wire_bytes_estimate'],
        'total_wire_bytes_estimate':s['total_wire_bytes_estimate'],
        'total_wire_bytes_per_recording':s['total_wire_bytes_estimate']/s['recordings'],
        'late_frames':s['late_frames'],'deadline_lost_boundary_matches':s['boundary_matches_lost_to_deadline'],
        'invalid_requests':s['invalid_requests'],'latency_feasible':s['latency_feasible'],
        'recordings':s['recordings'],'frames':s['frames'],
        'controller_mean_ms':s['controller_mean_ms'],'controller_p95_ms':s['controller_p95_ms']}


def rewards(result,c):
    rows=[]
    for r in result['clips']:
        count=r['metrics']['timely_boundary'];tp,fp,fn=[count[k] for k in ('tp','fp','fn')]
        # Original empty-event FN count equals final timely TP+FN.
        delta=2*tp-RHO*(2*tp+fp+fn)+RHO*(tp+fn)
        f=np.arange(len(r['delays_ms']));immediate=1146+(f//5)*320+np.where(f//5==0,14,2)
        finalization=(4096+(f+1)*1024)/16+np.array(r['delays_ms'])
        delay=np.maximum(0,finalization-immediate).sum()/320
        rows.append(delta-c*delay-.05*r['pcm_bytes']/9000)
    return float(np.mean(rows))


def analyze():
    selected=read(OUT/'selections.json');comparators=read(OUT/'protocol.json')['comparators']
    rows=[];loaded={};stats={}
    groups=sorted(r['source_id'] for r in partitions()['validation'])
    assert len(set(groups))==len(groups)
    draws=np.random.default_rng(2026).integers(len(groups),size=(2000,len(groups)))
    weights=np.array([np.bincount(row,minlength=len(groups)) for row in draws])
    np.savez_compressed(OUT/'bootstrap_draws.npz',draws=draws,groups=groups)
    for partition in ('train','validation'):
        specs=[(s,mode) for s in selected for mode in ('on','off')]
        specs += [(s,'on') for s in comparators if partition=='validation' or s['kind'] in ('report','guarded','v1')]
        for s,mode in specs:
            cachekey=(partition,s['id'],mode)
            if cachekey not in loaded:loaded[cachekey]=load_result(*cachekey)
            result=loaded[cachekey]
            rows.append(summary_row(result,partition=partition,id=s['id'],mode=mode,
                coefficient=s.get('coefficient'),seed=s.get('seed'),selector=s.get('selector','frozen'),epoch=s.get('epoch'),
                mean_reward_002=rewards(result,.02),mean_reward_0005=rewards(result,.005)))
            if partition=='validation' and cachekey not in stats:
                stats[cachekey]=group_bootstrap(result,groups,weights)
    with (OUT/'comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    comparisons={}
    def stat(ident,mode='on'):return stats[('validation',ident,mode)]
    for s in selected:
        name=f'{s["coefficient"]}/{s["seed"]}/{s["selector"]}'
        comparisons[name]={ref:intervals(stat(s['id'])-stat(ref)) for ref in ('V1-2000','REPORT','Guarded-no-PCM')}
        comparisons[name]['refine_on_minus_off']=intervals(stat(s['id'])-stat(s['id'],'off'))
    family={};seed_differences={}
    metric_keys=[k for k,v in rows[0].items() if isinstance(v,(int,float)) and k not in ('seed','coefficient','epoch')]
    for selector in ('primary','constrained'):
        for mode in ('on','off'):
            for c in COEFFICIENTS:
                rr=[r for r in rows if r['partition']=='validation' and r['selector']==selector and r['coefficient']==c and r['mode']==mode]
                name=f'{c}/{selector}/{mode}'
                if not rr:
                    family[name]={'seeds':[],'metrics':{},'reason':'No visited checkpoint meets the latency limits'}
                    continue
                family[name]={'seeds':[r['seed'] for r in rr],
                    'metrics':{k:{'mean':float(np.mean([r[k] for r in rr])),
                                  'sample_sd':float(np.std([r[k] for r in rr],ddof=1)) if len(rr)>1 else None} for k in metric_keys}}
                if len(rr)==3:
                    mean_stat=np.mean([stat(r['id'],mode) for r in rr],axis=0)
                    family[name]['paired_vs_original']=intervals(mean_stat-stat('V1-2000'))
                    family[name]['paired_vs_guarded']=intervals(mean_stat-stat('Guarded-no-PCM'))
                    family[name]['paired_vs_report']=intervals(mean_stat-stat('REPORT'))
        for seed in SEEDS:
            pair=[next((s for s in selected if s['seed']==seed and s['selector']==selector and s['coefficient']==c),None) for c in COEFFICIENTS]
            if all(pair):seed_differences[f'{selector}/{seed}']=intervals(stat(pair[1]['id'])-stat(pair[0]['id']))
        pairs=[(next((s for s in selected if s['coefficient']==c and s['selector']==selector and s['seed']==seed),None)) for c in COEFFICIENTS for seed in SEEDS]
        if all(pairs):seed_differences[f'{selector}/mean']=intervals(np.mean([stat(s['id']) for s in pairs[3:]],axis=0)-np.mean([stat(s['id']) for s in pairs[:3]],axis=0))
    for prefix in ('V5-','V6-3-'):
        rr=[r for r in rows if r['partition']=='validation' and r['id'].startswith(prefix) and r['mode']=='on']
        family[prefix]={'seeds':[r['seed'] for r in rr], 'metrics':{
            k:{'mean':float(np.mean([r[k] for r in rr])), 'sample_sd':float(np.std([r[k] for r in rr],ddof=1))} for k in metric_keys}}
        baseline_stats=np.mean([stat(r['id']) for r in rr],axis=0)
        for c in COEFFICIENTS:
            rr_new=[s for s in selected if s['coefficient']==c and s['selector']=='primary']
            family[f'{c}/primary/on']['paired_vs_'+prefix]=intervals(
                np.mean([stat(s['id']) for s in rr_new],axis=0)-baseline_stats)
    result={'rows':rows,'families':family,'comparisons':comparisons,'paired_coefficient_differences':seed_differences,
            'bootstrap':{'samples':2000,'seed':2026,'unit':'source-video group','interpretation':'descriptive development intervals; seed mean uses common resampled recordings, not independent duplicated clips'}}
    write(OUT/'comparison.json',result)
    np.savez_compressed(OUT/'bootstrap_statistics.npz',**{f'{k[1]}__{k[2]}':v for k,v in stats.items()})
    return result


if __name__=='__main__':analyze()
