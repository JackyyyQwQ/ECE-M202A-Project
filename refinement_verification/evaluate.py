import argparse
import copy
from .core import *
from controller_overlooked.core import finish
from .fit import examples,prediction_metrics

MODES=('accept','reject','entropy','margin','classifier','oracle')


def load_model():
    with np.load(OUT/'verifier.npz') as f:return {k:f[k] for k in f.files}


def replay_policy(runtime,record,spec,mode,model,source):
    path=OUT/'replays'/spec['id']/mode/(record['filename']+'.json.gz')
    if path.exists():return load_gzip(path)
    backbone=Backbone();gate=make_policy(spec);charge=read(OUT/'timing.json')['charged_extra_ms']
    with runtime.clip(record) as clip:
        env=Environment(clip,runtime.labels[record['filename']],runtime.timing,2000,RHO,rewards=False)
        wrapper=VerificationClip(clip,env,mode,charge,model);env.clip=wrapper;actions=[]
        while not env.done:
            action=gate(env) if env.refined<0 else backbone(env.observation(),env.mask())
            actions.append(action);env.step(action)
        row=finish(env,record,actions,source['baseline'])
        row=enrich(row,clip,env.labels,env.timing)
        frame=source['triggers'][spec['id']]
        if frame is None:
            expected=source['baseline'];assert wrapper.info is None
        else:
            pair=source['pairs'][str(frame)]
            assert np.array_equal(wrapper.info['feature_vector'],pair['post_retrieval']['feature_vector'])
            assert wrapper.info['frame']==frame
            expected=pair['accept' if choose(np.array(pair['post_retrieval']['feature_vector']),mode,model) else 'reject']
        equivalent(row,expected)
        out={'row':row,'verification':wrapper.info,'lookup_matches_full_causal_replay':True}
    save_gzip(path,out);return out


def summarize_policies(part,full_replay=False):
    assert (OUT/f'{part}_charged_complete.json').exists();model=load_model()
    data_rows=[load_gzip(OUT/'charged_pairs'/part/(r['filename']+'.json.gz')) for r in partitions()[part]]
    bases=[d['baseline'] for d in data_rows];runtime=Runtime() if full_replay else None
    out={'partition':part,'baseline':{'summary':summarize(bases),'clips':bases},'triggers':{}}
    overhead_samples=[]
    for spec in specs():
        name=spec['id'];item={};opts=[];choices={mode:[] for mode in MODES[:-1]};decisions={mode:[] for mode in MODES[:-1]}
        for d in data_rows:
            frame=d['triggers'][name];pair=d['pairs'].get(str(frame))
            opts.append([pair['reject'],pair['accept']] if pair else [d['baseline']])
            for mode in MODES[:-1]:
                accept=choose(np.array(pair['post_retrieval']['feature_vector']),mode,model) if pair else False
                row=pair['accept' if accept else 'reject'] if pair else d['baseline']
                if full_replay and mode in ('entropy','margin','classifier'):
                    actual=replay_policy(runtime,d['record'],spec,mode,model,d)
                    equivalent(actual['row'],row)
                    if actual['verification']:overhead_samples.append(actual['verification']['measured_verification_ms'])
                choices[mode].append(row)
                decisions[mode].append({'filename':d['record']['filename'],'frame':frame,'accepted':bool(accept)})
        oracle_result=oracle(opts,bases);choices['oracle']=oracle_result['clips']
        decisions['oracle']=[{'filename':d['record']['filename'],'frame':d['triggers'][name],
            'accepted':bool(d['triggers'][name] is not None and row is d['pairs'][str(d['triggers'][name])]['accept'])} for d,row in zip(data_rows,choices['oracle'])]
        for mode,rows in choices.items():
            r=result(rows,bases);r['summary'].update(summarize(rows));r['decisions']=decisions[mode]
            accepted=sum(x['accepted'] for x in decisions[mode]);r['summary']['accepted_requests']=accepted
            r['summary']['acceptance_fraction']=accepted/r['summary']['requests'] if r['summary']['requests'] else None
            gains=[]
            for d,decision in zip(data_rows,decisions[mode]):
                if decision['accepted']:
                    p=d['pairs'][str(decision['frame'])];gains.append(train_reference_gain(p['accept'],p['reject']))
            r['summary']['beneficial_acceptance_precision']=float(np.mean(np.array(gains)>1e-12)) if gains else None
            r['summary']['harmful_acceptances']=int((np.array(gains)<-1e-12).sum())
            for reference,rr in [('accept',choices['accept']),('reject',choices['reject']),('no_request',bases)]:
                r[f'paired_vs_{reference}']=paired_bootstrap({'clips':rr},{'clips':rows})
            item[mode]=r
        assert len({item[m]['summary']['pcm_bytes'] for m in MODES})==1
        out['triggers'][name]=item
        print('evaluated',part,name,{m:round(item[m]['summary']['timely_boundary']['micro_f1']*100,4) for m in MODES},flush=True)
    x,y,gain,meta=examples(part);out['prediction']=prediction_metrics(x,y,model)
    if overhead_samples:
        out['measured_verification']={'mean_ms':float(np.mean(overhead_samples)),'p95_ms':float(np.quantile(overhead_samples,.95)),
             'frozen_charged_ms':read(OUT/'timing.json')['charged_extra_ms'],'requests_measured':len(overhead_samples)}
    save_gzip(OUT/f'{part}_results.json.gz',out);write(OUT/f'{part}_summary.json',strip(out))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--partition',choices=['train','validation'],default='validation');a=p.parse_args()
    summarize_policies(a.partition,full_replay=a.partition=='validation')
