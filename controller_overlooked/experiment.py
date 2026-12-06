"""Resumable training diagnostics followed only by predeclared validation screens."""
import argparse
import concurrent.futures
import copy
import multiprocessing
import time
import numpy as np

from .core import *
from learned_controller_v1.evaluate import paired_bootstrap

RUNTIME=None
BACKBONE=None
TRIGGERS=None


def initialize():
    global RUNTIME,BACKBONE,TRIGGERS
    RUNTIME=Runtime();BACKBONE=Backbone()
    TRIGGERS={s['id']:make_policy(s) for s in specs()}


def family(name):return 'V6-3' if name.startswith('V6-3') else 'V5' if name.startswith('V5') else 'Uncertainty-REFINE'


def check_scores_causal(env):
    before=candidate_scores(env);arrived=env.arrived
    labels=env.labels;env.labels=[('Speech',0.,999.)]
    held={k:v for k,v in env.clip.predictions.items() if k[0]>arrived}
    for k in held:env.clip.predictions[k]=np.full_like(held[k],.999)
    features=env.clip.batches[arrived:]
    env.clip.batches[arrived:]=[x+123 for x in features]
    try:assert before==candidate_scores(env)
    finally:
        env.labels=labels;env.clip.predictions.update(held);env.clip.batches[arrived:]=features
    assert all(env.frame<=x['frame']<min(env.frame+5,env.arrived*5) for x in before['candidates'])


def one(part,record,full_blend=True,selected=None):
    started=time.monotonic();folder=OUT/'recordings'/part;path=folder/(record['filename']+'.json.gz')
    if path.exists():
        value=load_gzip(path)
        assert value['protocol_sha256']==sha(OUT/'protocol.json')
        return {'filename':record['filename'],'seconds':value['seconds'],'reused':True}
    arrays,table=load_table(part,record);base=table['baseline']
    by_frame={r['candidate_frame']:r for r in table['outcomes']}
    selected=selected or {'A':{s['id']:list(RULES) for s in specs()},'B':{s['id']:list(ALPHAS) for s in specs()}}
    output={'record':record,'protocol_sha256':sha(OUT/'protocol.json'),'baseline':base,'A':{},'B':{},'checks':{}}
    with RUNTIME.clip(record) as clip:
        env,snapshots,actions=backbone_path(clip,record,RUNTIME,BACKBONE,arrays,table)
        alpha_one_checks=0;reuse_checks=0
        # All legal alpha=1 branches are reused. Re-execute endpoints independently.
        for frame in sorted(set(map(int,arrays['candidate_frame'][[0,-1]]))) if len(arrays['candidate_frame']) else []:
            actual=branch(env,snapshots[frame],record,BACKBONE,actions,base)
            equivalent(actual,by_frame[frame]);alpha_one_checks+=1
        env.restore(snapshots[0]);check_scores_causal(env)
        all_spec={s['id']:s for s in specs()}
        trigger_ids=set(selected['A'])|set(selected['B'])
        for name in sorted(trigger_ids):
            rules=sorted(set(selected['A'].get(name,[]))|{'first'})
            output['A'][name]={}
            for rule in rules:
                env.restore(snapshots[0]);gate=BatchGate(TRIGGERS[name],BACKBONE,rule);acts=[]
                while not env.done:
                    action=gate(env)
                    if env.refined==-1:
                        assert env.history_id()==arrays['history'][env.frame]
                        if gate.plan is not None and env.frame==gate.plan['selected_frame']:
                            assert env.frame>=gate.plan['trigger_frame']
                    env.step(action);acts.append(action)
                actual=finish(env,record,acts,base)
                expected=base if not actual['requests'] else by_frame[actual['requests'][0][0]]
                equivalent(actual,expected);reuse_checks+=1
                plan=gate.plan
                if plan:
                    plan['legal_when_reached']={str(c['frame']):bool(arrays['mask'][c['frame'],2]) for c in plan['candidates']}
                output['A'][name][rule]={'plan':plan,'outcome':expected}
        candidate_frames=list(map(int,arrays['candidate_frame'])) if full_blend else sorted({
            value['first']['outcome']['requests'][0][0] for name,value in output['A'].items()
            if name in selected['B'] and value['first']['outcome']['requests']})
        needed_alphas=list(ALPHAS) if full_blend else sorted({a for values in selected['B'].values() for a in values})
        for alpha in needed_alphas:
            alpha_frames=candidate_frames if full_blend else sorted({
                output['A'][name]['first']['outcome']['requests'][0][0]
                for name,values in selected['B'].items() if alpha in values
                and output['A'][name]['first']['outcome']['requests']})
            if alpha==1:
                output['B']['1']=[by_frame[f] for f in alpha_frames];continue
            blend=BlendClip(clip,alpha,part);env.clip=blend;rows=[]
            for frame in alpha_frames:
                row=branch(env,snapshots[frame],record,BACKBONE,actions,base)
                assert row['requests']==[(frame,int(arrays['pcm_first'][frame]))]
                assert row['pcm_bytes']==by_frame[frame]['pcm_bytes']
                rows.append(row)
            blend.flush();output['B'][f'{alpha:g}']=rows
        env.clip=clip
        output['checks']={'backbone_histories':len(snapshots),'lookup_equals_actual_A':reuse_checks,
                          'alpha1_direct_checks':alpha_one_checks,'causal_perturbation_checks':1,
                          'unchanged_pre_request_reports':True,'identical_positions_crops_wire_across_alphas':True}
    output['seconds']=time.monotonic()-started
    save_gzip(path,output)
    return {'filename':record['filename'],'seconds':output['seconds'],'blend_candidates':len(candidate_frames),'reused':False}


def job(args):return one(*args)


def generate(part,workers=4,pilot=False):
    setup();rows=records(part)[:2] if pilot else records(part)
    selected=None
    if part=='validation':
        selected=read(OUT/'validation_selection.json')['selected']
        assert selected['A'] or selected['B'],'No promising configuration qualifies for validation'
    args=[(part,r,part=='train',selected) for r in rows]
    if workers==1:
        initialize();iterator=map(job,args)
        for i,result_ in enumerate(iterator):print(time.strftime('%H:%M:%S'),part,i+1,len(rows),result_,flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as pool:
            futures=[pool.submit(job,a) for a in args]
            for i,future in enumerate(concurrent.futures.as_completed(futures)):
                print(time.strftime('%H:%M:%S'),part,i+1,len(rows),future.result(),flush=True)
    if not pilot:write_json(OUT/f'{part}_generated.json',{'status':'pass','recordings':len(rows)})


def summarize_part(part):
    data=[load_gzip(OUT/'recordings'/part/(r['filename']+'.json.gz')) for r in records(part)]
    bases=[d['baseline'] for d in data];out={'part':part,'baseline':result(bases,bases),'A':{},'B':{},'B_headroom':{}}
    names=sorted(set.intersection(*(set(d['A']) for d in data)))
    for name in names:
        out['A'][name]={}
        for rule in data[0]['A'][name]:
            rows=[d['A'][name][rule]['outcome'] for d in data]
            item=result(rows,bases);first=[d['A'][name]['first']['outcome'] for d in data]
            item['paired_vs_first']=paired_bootstrap({'clips':first},{'clips':rows})
            item['paired_vs_backbone']=paired_bootstrap({'clips':bases},{'clips':rows})
            item['relocated']=sum(d['A'][name][rule]['plan'] is not None and d['A'][name][rule]['plan']['selected_frame']!=d['A'][name][rule]['plan']['trigger_frame'] for d in data)
            item['canceled']=sum(d['A'][name][rule]['plan'] is not None and not d['A'][name][rule]['plan']['legal_at_execution'] for d in data)
            out['A'][name][rule]=item
        options=[]
        for d in data:
            plan=d['A'][name]['first']['plan'];by_frame={r['candidate_frame']:r for r in d['B'].get('1',[])}
            # Full V2 tables supply exact complete outcomes at each trigger-visible position.
            if plan:
                _,table=load_table(part,d['record']);by_frame={r['candidate_frame']:r for r in table['outcomes']}
                candidates=[by_frame[c['frame']] for c in plan['candidates'] if plan['legal_when_reached'][str(c['frame'])]]
            else:candidates=[]
            options.append(candidates or [d['baseline']])
        out['A'][name]['oracle_fixed_requests']=oracle(options,bases)
        out['A'][name]['oracle_optional']=oracle([[b]+o for b,o in zip(bases,options)],bases)
    alpha_keys=sorted(set.intersection(*(set(d['B']) for d in data)),key=float)
    for alpha in alpha_keys:
        all_options=[[d['baseline']]+d['B'][alpha] for d in data]
        positives=negative=neutral=utility_positive=clips_positive=0;gains=[]
        for d in data:
            this=[]
            for row in d['B'][alpha]:
                gain=train_reference_gain(row,d['baseline']);gains.append(gain);this.append(gain)
                positives+=gain>1e-12;negative+=gain< -1e-12;neutral+=abs(gain)<=1e-12
                utility_positive+=row['boundary_return']>d['baseline']['boundary_return']+1e-10
            clips_positive+=any(g>1e-12 for g in this)
        out['B_headroom'][alpha]={'candidates':len(gains),'positive':int(positives),'negative':int(negative),'neutral':int(neutral),
            'positive_utility':int(utility_positive),'clips_with_positive_option':int(clips_positive),
            'mean_training_reference_gain':float(np.mean(gains)) if gains else None,
            'oracle':oracle(all_options,bases),'scope':'all eligible V2 positions' if part=='train' else 'selected first-crossing positions only'}
    for name in names:
        out['B'][name]={}
        for alpha in alpha_keys:
            if part=='validation':
                selected=read(OUT/'validation_selection.json')['selected']['B']
                if name not in selected or float(alpha) not in selected[name]:continue
            rows=[];complete=True
            for d in data:
                request=d['A'][name]['first']['outcome']['requests']
                if not request:rows.append(d['baseline']);continue
                by_frame={r['candidate_frame']:r for r in d['B'][alpha]}
                if request[0][0] not in by_frame:complete=False;break
                rows.append(by_frame[request[0][0]])
            if not complete:continue
            reference=[d['A'][name]['first']['outcome'] for d in data]
            item=result(rows,bases)
            item['paired_vs_alpha1']=paired_bootstrap({'clips':reference},{'clips':rows})
            item['paired_vs_backbone']=paired_bootstrap({'clips':bases},{'clips':rows})
            out['B'][name][alpha]=item
    save_gzip(OUT/f'{part}_analysis.json.gz',out)
    compact=copy.deepcopy(out)
    def strip(value):
        if isinstance(value,dict):return {k:strip(v) for k,v in value.items() if k not in ('clips','request_diagnostics')}
        if isinstance(value,list):return [strip(v) for v in value]
        return value
    write_json(OUT/f'{part}_summary.json',strip(compact))
    print(part,'summary complete',flush=True)
    return out


def select_validation():
    train=read(OUT/'train_summary.json');selected={'A':{},'B':{}};decisions=[]
    names_by_family={f:[s['id'] for s in specs() if family(s['id'])==f] for f in ('Uncertainty-REFINE','V5','V6-3')}
    baseline=train['baseline']['summary']['timely_boundary']['micro_f1']
    for fam,names in names_by_family.items():
        for rule in RULES[1:]:
            rows=[train['A'][n][rule]['summary'] for n in names];ref=[train['A'][n]['first']['summary'] for n in names]
            gains=[a['timely_boundary']['micro_f1']-b['timely_boundary']['micro_f1'] for a,b in zip(rows,ref)]
            traffic=all(abs(a['requests']-b['requests'])<=max(1,.05*b['requests']) for a,b in zip(rows,ref))
            passed=np.mean(gains)>=.001 and sum(g>=-1e-12 for g in gains)>=(2 if len(names)==3 else 1) and all(r['latency_feasible'] for r in rows) and traffic
            decisions.append({'experiment':'A','family':fam,'rule':rule,'gains':gains,'similar_traffic':traffic,'expand':bool(passed)})
            if passed:
                for n in names:selected['A'].setdefault(n,['first']).append(rule)
        for alpha in ('.25','.5','.75'):
            key=f'{float(alpha):g}';rows=[train['B'][n][key]['summary'] for n in names];ref=[train['B'][n]['1']['summary'] for n in names]
            gains=[a['timely_boundary']['micro_f1']-b['timely_boundary']['micro_f1'] for a,b in zip(rows,ref)]
            passed=np.mean(gains)>=.001 and sum(g>=-1e-12 for g in gains)>=(2 if len(names)==3 else 1) and np.mean([r['timely_boundary']['micro_f1'] for r in rows])>=baseline-1e-12 and all(r['latency_feasible'] for r in rows)
            decisions.append({'experiment':'B','family':fam,'alpha':float(alpha),'gains':gains,'expand':bool(passed)})
            if passed:
                for n in names:selected['B'].setdefault(n,[0.,1.]).append(float(alpha))
    for n in selected['B']:selected['B'][n]=sorted(set(selected['B'][n]))
    write_json(OUT/'validation_selection.json',{'protocol_sha256':sha(OUT/'protocol.json'),'training_summary_sha256':sha(OUT/'train_summary.json'),
               'selected':selected,'decisions':decisions,'validation_metrics_used':False})
    print(json.dumps(selected,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['setup','pilot','train','analyze-train','select','validation','analyze-validation','preserve'],required=True)
    p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if a.stage=='setup':setup()
    elif a.stage=='pilot':generate('train',a.workers,pilot=True)
    elif a.stage=='train':generate('train',a.workers)
    elif a.stage=='validation':generate('validation',a.workers)
    elif a.stage=='analyze-train':summarize_part('train')
    elif a.stage=='analyze-validation':summarize_part('validation')
    elif a.stage=='select':select_validation()
    elif a.stage=='preserve':preserve()


if __name__=='__main__':main()
