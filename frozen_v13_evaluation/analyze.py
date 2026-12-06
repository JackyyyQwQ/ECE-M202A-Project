"""Reuse frozen paired source-group statistics; extend comparisons to V1.3."""
import csv
import numpy as np

from .core import *
from .protocol import frozen
from final_evaluation.analyze import group_bootstrap, intervals, useful_requests, METRICS


def analyze(population):
    protocol = frozen(); root = OUT/population
    assert (root/'replays_complete.json').exists()
    views = [('all138',set())] if population=='internal' else [
        ('all692',set()),('overlap_excluded688',set(protocol['public']['excluded_files']))]
    for view, excluded in views:
        destination=root/'analysis'/view;destination.mkdir(parents=True,exist_ok=True)
        results={};disabled={};overhead={}
        for spec in protocol['policies']:
            name=spec['id']
            for mode,allow,charge in modes(spec,protocol):
                value=read(root/'replays'/name/mode/'result.json')
                if excluded:
                    value['clips']=[r for r in value['clips'] if r['filename'] not in excluded]
                    value['summary']=legacy.summarize(value['clips'])
                (results if mode=='nominal' else overhead if mode=='nominal_overhead' else disabled)[name]=value
        names=[r['filename'] for r in results['REPORT']['clips']]
        assert len(names)==(138 if population=='internal' else 688 if excluded else 692)
        groups=sorted({r['source_id'] for r in results['REPORT']['clips']})
        draws=np.random.default_rng(2026).integers(len(groups),size=(2000,len(groups)))
        multiplicity=np.array([np.bincount(d,minlength=len(groups)) for d in draws],float)
        np.savez_compressed(destination/'bootstrap_draws.npz',groups=groups,draws=draws)
        samples={};summary={}
        for name,result in results.items():
            assert [r['filename'] for r in result['clips']]==names
            samples[name]=group_bootstrap(result,groups,multiplicity)
            entry={'summary':result['summary'],'confidence_intervals':intervals(samples[name]),
                   'maximum_delay_ms':max(d for r in result['clips'] for d in r['delays_ms']),
                   'overhead':overhead[name]['summary'],
                   'charged_controller_ms':protocol['validation_overhead_p95_ms'][name]}
            if name in disabled:
                off=disabled[name];off_samples=group_bootstrap(off,groups,multiplicity)
                samples[name+'-off']=off_samples
                entry.update(no_refine=off['summary'],no_refine_confidence_intervals=intervals(off_samples),
                             refine_on_minus_off=intervals(samples[name]-off_samples),
                             useful_requests=useful_requests(result,off))
                write(destination/'request_diagnostics'/f'{name}.json',entry['useful_requests'])
                if name.startswith(('V5-','V6-3-')) or name=='Uncertainty-REFINE':
                    for a,b in zip(off['clips'],disabled['V1-2000']['clips']):same(a,b)
            summary[name]=entry
            print('Analyzed',population,view,name,flush=True)
        samples['Backbone-no-REFINE']=samples['V1-2000-off']
        for family,ids in [('V5-mean',[f'V5-{s}' for s in SEEDS]),
                           ('V6-3-mean',[f'V6-3-{s}' for s in SEEDS]),
                           ('V1.3-R1-mean',[f'V1.3-R1-{s}' for s in SEEDS])]:
            samples[family]=np.mean([samples[n] for n in ids],axis=0)
            off_mean=np.mean([samples[n+'-off'] for n in ids],axis=0)
            summary[family]={'seeds':ids,'confidence_intervals':intervals(samples[family]),
                'no_refine_confidence_intervals':intervals(off_mean),
                'refine_on_minus_off':intervals(samples[family]-off_mean),
                'seed_sample_sd':{m:float(np.std([samples[n][0,j] for n in ids],ddof=1)) for j,m in enumerate(METRICS)},
                'definition':'equal-weight mean of per-seed metrics, not an ensemble'}
        bases=['REPORT','Fixed-WAIT','Guarded-no-PCM','Backbone-no-REFINE','V1-2000',
               'Uncertainty-REFINE','V5-mean','V6-3-mean']
        contrasts={name:{base:intervals(samples[name]-samples[base]) for base in bases}
                   for name in [*results,'V5-mean','V6-3-mean','V1.3-R1-mean']}
        primary={'versus_V1_no_refine':contrasts['V1.3-R1-2026']['Backbone-no-REFINE'],
                 'refine_on_minus_off':summary['V1.3-R1-2026']['refine_on_minus_off']}
        np.savez_compressed(destination/'bootstrap_statistics.npz',**samples)
        write(destination/'comparison.json',{'population':view,'recordings':len(names),'groups':len(groups),
              'samples':2000,'seed':2026,'policies':summary,'paired_contrasts':contrasts,'primary_contrasts':primary})
        rows=[]
        for name,result in results.items():
            for label,value in [('enabled',result)]+([('disabled',disabled[name])] if name in disabled else []):
                s=value['summary'];n=sum(s['actions'].get(k,0) for k in ['REPORT','LOOKAHEAD','REFINE'])
                row={'policy':name,'refine_mode':label,'timely_f1':s['timely_boundary']['micro_f1'],
                     'ordinary_f1':s['boundary']['micro_f1'],'event_micro_f1':s['event']['micro_f1'],
                     'event_macro_f1':s['event']['macro_f1'],'mean_ms':s['mean_frame_delay_ms'],
                     'p95_ms':s['p95_frame_delay_ms'],'max_ms':max(d for r in value['clips'] for d in r['delays_ms']),
                     'late_frames':s['late_frames'],'deadline_lost_tp':s['boundary_matches_lost_to_deadline'],
                     'invalid_requests':s['invalid_requests'],'requests':s['requests'],'request_fraction':s['request_fraction'],
                     'pcm_bytes':s['pcm_bytes'],'total_wire_bytes_estimate':s['total_wire_bytes_estimate'],
                     'compact_payload_bytes':s['compact_payload_bytes'],'latency_feasible':s['latency_feasible'],
                     'useful_request_precision':summary[name].get('useful_requests',{}).get('precision') if label=='enabled' else None,
                     'controller_mean_ms':s['controller_mean_ms'],'controller_p95_ms':s['controller_p95_ms']}
                for action in ['REPORT','LOOKAHEAD','REFINE']:
                    row[action]=s['actions'].get(action,0);row[action+'_fraction']=row[action]/n
                rows.append(row)
        with (destination/'comparison.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        print('Primary contrasts',view,primary,flush=True)
