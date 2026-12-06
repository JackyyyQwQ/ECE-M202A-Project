import csv
from final_evaluation.analyze import group_bootstrap,intervals
from .common import *
from .evaluate import MODES


def analyze():
    allrows=[];datasets={}
    for part in ('train','validation'):
        d=load_gzip(OUT/f'{part}_results.json.gz');datasets[part]=d
        for trigger,items in [('V1-no-retrieval',{'baseline':d['baseline']})]+list(d['triggers'].items()):
            for mode,item in items.items():
                s=item['summary'];allrows.append({'partition':part,'trigger':trigger,'policy':mode,
                  'timely_f1':s['timely_boundary']['micro_f1'],'ordinary_f1':s['boundary']['micro_f1'],
                  'event_micro_f1':s['event']['micro_f1'],'event_macro_f1':s['event']['macro_f1'],
                  'mean_ms':s['mean_frame_delay_ms'],'p95_ms':s['p95_frame_delay_ms'],'requests':s['requests'],
                  'accepted':s.get('accepted_requests',0),'acceptance_fraction':s.get('acceptance_fraction'),
                  'beneficial_acceptance_precision':s.get('beneficial_acceptance_precision'),
                  'harmful_acceptances':s.get('harmful_acceptances',0),
                  'useful_request_precision':s.get('useful_request_precision'),
                  'pcm_bytes':s['pcm_bytes'],'total_wire_bytes_estimate':s['total_wire_bytes_estimate'],
                  'late_frames':s['late_frames'],'deadline_lost_tp':s['boundary_matches_lost_to_deadline'],
                  'invalid_requests':s['invalid_requests'],'latency_feasible':s['latency_feasible']})
    with (OUT/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
    d=datasets['validation'];groups=sorted({r['source_id'] for r in d['baseline']['clips']})
    draws=np.random.default_rng(2026).integers(len(groups),size=(2000,len(groups)))
    multiplicity=np.array([np.bincount(row,minlength=len(groups)) for row in draws])
    stats={'baseline':group_bootstrap(d['baseline'],groups,multiplicity)}
    for trigger,items in d['triggers'].items():
        for mode,item in items.items():stats[trigger+'/'+mode]=group_bootstrap(item,groups,multiplicity)
    comparisons={};family={}
    for trigger in d['triggers']:
        comparisons[trigger]={}
        for mode in MODES:
            comparisons[trigger][mode]={r:intervals(stats[trigger+'/'+mode]-(stats['baseline'] if r=='no_retrieval' else stats[trigger+'/'+r])) for r in ('accept','reject','no_retrieval')}
    for fam,kind in [('uncertainty','uncertainty'),('V6-3','v6')]:
        names=[s['id'] for s in specs() if s['kind']==kind];family[fam]={}
        for mode in MODES:
            rows=[r for r in allrows if r['partition']=='validation' and r['trigger'] in names and r['policy']==mode]
            mean_stats=np.mean([stats[n+'/'+mode] for n in names],axis=0)
            family[fam][mode]={'triggers':names,'metrics':{
                k:{'mean':float(np.mean([r[k] for r in rows])),
                   'sample_sd':float(np.std([r[k] for r in rows],ddof=1)) if len(rows)>1 else None}
                   for k in ('timely_f1','ordinary_f1','event_micro_f1','mean_ms','p95_ms','requests','accepted','pcm_bytes')},
                'paired':{r:intervals(mean_stats-(stats['baseline'] if r=='no_retrieval' else np.mean([stats[n+'/'+r] for n in names],axis=0))) for r in ('accept','reject','no_retrieval')}}
    # Guard against attributing the fixed timing perturbation to acceptance.
    timing_changes={}
    for part in ('train','validation'):
        changed=0;maxdelay=0.;reused0=0;requests=0;counts=0
        for record in partitions()[part]:
            zero=load_gzip(OUT/'zero_cost_pairs'/part/(record['filename']+'.json.gz'))
            charged=load_gzip(OUT/'charged_pairs'/part/(record['filename']+'.json.gz'))
            for frame,pair in zero['pairs'].items():
                reused0+=pair['reused_reject'];requests+=1
                for mode in ('accept','reject'):
                    a,b=pair[mode],charged['pairs'][frame][mode]
                    counts+=1;changed+=any(a['metrics']['timely_boundary'][k]!=b['metrics']['timely_boundary'][k] for k in ('tp','fp','fn'))
                    maxdelay=max(maxdelay,float(np.max(np.abs(np.array(a['delays_ms'])-b['delays_ms']))))
        timing_changes[part]={'unique_request_states':requests,'matched_accept_reuse':requests,'matched_reject_reuse':int(reused0),
            'retimed_branches':counts,'retimed_branches_with_changed_timely_counts':changed,'max_frame_delay_change_ms':maxdelay}
    write(OUT/'comparison.json',{'rows':allrows,'families':family,'paired_comparisons':comparisons,
          'timing_effect':timing_changes,'validation_prediction':d['prediction'],
          'validation_measured_verification':d['measured_verification'],
          'bootstrap':{'samples':2000,'seed':2026,'unit':'source-video group','V6_family':'mean of three per-trigger F1 values in each common recording resample; no independent seed triplication'}})
    np.savez_compressed(OUT/'bootstrap_statistics.npz',**stats)
    print(json.dumps({'prediction':d['prediction'],'family_classifier':{k:v['classifier'] for k,v in family.items()}},indent=2))


if __name__=='__main__':analyze()
