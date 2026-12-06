import csv
from collections import Counter
from .common import *
from final_evaluation.analyze import group_bootstrap,intervals
from learned_controller_v1_1.analyze import summary_row
from .evaluate import useful


def analyze():
    manifest=read(OUT/'evaluation_manifest.json');loaded={};metadata={};requests={};diagnostics={}
    for entry in manifest:
        name=f"R{entry['round']}-{entry['seed']}-{entry['selector']}";folder=ROOT/entry['folder']
        for mode in ('on','off'):
            loaded[name+'/'+mode]=read(folder/f'{mode}.json');metadata[name+'/'+mode]={**entry,'mode':mode}
        requests[name]=read(folder/'useful_requests.json')
        if (folder/'decision_diagnostic.json').exists():diagnostics[name]=read(folder/'decision_diagnostic.json')['summary']
    previous=ROOT/'output/controller_v1_1/evaluation/validation'
    for name in ('V1-2000','REPORT','Guarded-no-PCM',*[f'V5-{s}' for s in SEEDS],*[f'V6-3-{s}' for s in SEEDS]):
        loaded[name]=read(previous/name/'on/result.json');metadata[name]={'family':name}
        if name.startswith(('V5-','V6-3-')):requests[name]=useful(loaded[name],loaded['V1-2000'])
    for spec in read(ROOT/'output/controller_v1_1/selections.json'):
        if spec['selector']=='primary':
            name='V1.1/'+spec['id'];loaded[name]=read(previous/spec['id']/'on/result.json');metadata[name]=spec
            requests[name]=useful(loaded[name],read(previous/spec['id']/'off/result.json'))
    prior=read(ROOT/'output/controller_v1_2/analysis.json')
    for model,categories in prior['selected_rows'].items():
        r=categories['final_constrained'];name='V1.2/'+model
        loaded[name]=read(ROOT/'output/controller_v1_2/validation'/model/f"wait_{r['wait_label']}__refine_{r['refine_label']}"/'result.json')
        metadata[name]={'coefficient':r['coefficient'],'seed':r['seed']}
        requests[name]=useful(loaded[name],read(ROOT/'output/controller_v1_2/validation'/model/f"wait_{r['wait_label']}__refine_off"/'result.json'))
    groups=sorted({r['source_id'] for r in partitions()['validation']});draws=np.random.default_rng(2026).integers(len(groups),size=(2000,len(groups)))
    weights=np.array([np.bincount(d,minlength=len(groups)) for d in draws]);stats={};rows=[]
    timing=read(data.OUT/'provenance.json')['timing']
    for name,r in loaded.items():
        assert [x['filename'] for x in r['clips']]==[x['filename'] for x in partitions()['validation']]
        stats[name]=group_bootstrap(r,groups,weights)
        rows.append(summary_row(r,id=name,mean_return=float(np.mean([components(x,timing)['return'] for x in r['clips']])),
            requests=r['summary']['requests'],useful_request_precision=requests.get(name.removesuffix('/on'),{}).get('precision')))
    byid={r['id']:r for r in rows};families={};familyids={}
    for rnd in (1,2):
        for selector in ('constrained','unconstrained'):
            for mode in ('on','off'):
                ids=[f'R{rnd}-{seed}-{selector}/{mode}' for seed in SEEDS]
                if all(x in stats for x in ids):familyids[f'R{rnd}/{selector}/{mode}']=ids
    for prefix in ('V5-','V6-3-'):familyids[prefix+'mean']=[prefix+str(seed) for seed in SEEDS]
    for c in (.02,.005):
        for version in ('V1.1','V1.2'):
            familyids[f'{version}/c{c}']=[name for name,m in metadata.items() if name.startswith(version+'/') and m['coefficient']==c]
    keys=['timely_f1','boundary_f1','event_f1','mean_delay_ms','p95_delay_ms','pcm_bytes_per_recording',
          'total_wire_bytes_per_recording','REPORT','WAIT','REFINE','mean_return','requests']
    for name,ids in familyids.items():
        assert len(ids)==3
        stats[name]=np.mean([stats[x] for x in ids],axis=0)
        families[name]={'members':ids,'metrics':{k:{'mean':float(np.mean([byid[x][k] for x in ids])),
            'sample_sd':float(np.std([byid[x][k] for x in ids],ddof=1))} for k in keys},
            'feasible_seeds':sum(byid[x]['latency_feasible'] for x in ids)}
    refs=['V1-2000','REPORT','Guarded-no-PCM','V1.1/c0.02','V1.1/c0.005','V1.2/c0.02','V1.2/c0.005','V5-mean','V6-3-mean']
    comparisons={}
    for name in list(loaded)+list(families):
        if not name.startswith('R'):continue
        comparisons[name]={ref:intervals(stats[name]-stats[ref]) for ref in refs}
        if name.endswith('/on') and name[:-2]+'off' in stats:
            comparisons[name]['REFINE_on_minus_off']=intervals(stats[name]-stats[name[:-2]+'off'])
        if name.startswith('R2'):
            parent='R1'+name[2:]
            if parent in stats:comparisons[name]['R2_minus_R1']=intervals(stats[name]-stats[parent])
    convincing={}
    original=byid['V1-2000']
    for rnd in (1,2):
        name=f'R{rnd}/constrained/on'
        if name not in families:convincing[str(rnd)]={'pass':False,'reason':'Not all three seeds have a feasible updated checkpoint'};continue
        f=families[name];delta=comparisons[name]['V1-2000']['timely_f1']
        flags={'all_feasible':f['feasible_seeds']==3,'mean_gain_at_least_point1pp':delta['point']>=.001,
            'two_seeds_nonnegative':sum(byid[x]['timely_f1']>=original['timely_f1'] for x in f['members'])>=2,
            'paired_lower_above_zero':delta['low']>0}
        convincing[str(rnd)]={'pass':all(flags.values()),'conditions':flags,'difference':delta}
    result={'rows':rows,'metadata':metadata,'families':families,'comparisons':comparisons,
        'useful_requests':requests,'decision_diagnostics':diagnostics,'convincing':convincing,
        'recommendation':'Retain original V1 and conclude controller development.' if not any(x['pass'] for x in convincing.values()) else 'A round passes the declared validation evidence screen; report the communication trade-off and validation-selection limitations.',
        'bootstrap':{'samples':2000,'seed':2026,'unit':'source-video group','interpretation':'descriptive development intervals after checkpoint selection'}}
    write(OUT/'comparison.json',result)
    with (OUT/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    np.savez_compressed(OUT/'bootstrap_statistics.npz',**stats);np.savez_compressed(OUT/'bootstrap_draws.npz',draws=draws,groups=groups)
    print(result['recommendation'],flush=True)


if __name__=='__main__':analyze()
