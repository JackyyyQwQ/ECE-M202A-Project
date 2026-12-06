"""Whole-recording evaluations through the unchanged boundary scorer."""
import time
from collections import Counter

import numpy as np
from .core import Environment
from .data import CONFIG
from replay_controller_eval import evaluate_clip
from score_usb_traces import score, summarize

BASELINES = ['report','lookahead-one-batch','uncertainty-refine','adaptive-no-pcm','adaptive','guarded-no-pcm']


def clip_result(record, trace, delays, actions, wire_bytes, labels, deadline,
                controller_times=(), invalid=0, reward=None):
    scored = score(trace,labels,deadline)
    result = {'filename':record['filename'],'source_id':record['source_id'],
              'coverage_samples':trace['coverage_samples'],
              'metrics':{k:summarize(*v) for k,v in scored.items()},
              'delays_ms':list(delays),'actions':dict(actions),'pcm_bytes':wire_bytes,
              'pcm_wire_bytes':wire_bytes,'invalid_requests':invalid,
              'controller_ms':list(controller_times),'reward':reward,
              'events':trace['events'],'requests':trace['requests']}
    result['boundary_matches_lost_to_deadline'] = result['metrics']['boundary']['tp']-result['metrics']['timely_boundary']['tp']
    return result


def aggregate(clips, deadline):
    delays = np.array([x for r in clips for x in r['delays_ms']])
    runtimes = np.array([x for r in clips for x in r['controller_ms']])
    actions = Counter()
    for r in clips:actions.update(r['actions'])
    metrics = {}
    for metric in ('boundary','timely_boundary'):
        c=Counter()
        for r in clips:c.update({k:r['metrics'][metric][k] for k in ('tp','fp','fn')})
        metrics[metric]=summarize(c,[])
    return {'recordings':len(clips),'deadline_ms':deadline,**metrics,
            'mean_frame_delay_ms':float(delays.mean()),'p95_frame_delay_ms':float(np.quantile(delays,.95)),
            'late_frames':int((delays>deadline).sum()),'late_frame_rate':float((delays>deadline).mean()),
            'frames':len(delays),'pcm_bytes':sum(r['pcm_bytes'] for r in clips),
            'pcm_wire_bytes':sum(r['pcm_wire_bytes'] for r in clips),
            'invalid_requests':sum(r['invalid_requests'] for r in clips),'actions':dict(actions),
            'boundary_matches_lost_to_deadline':sum(r['boundary_matches_lost_to_deadline'] for r in clips),
            'controller_mean_ms':float(runtimes.mean()) if len(runtimes) else None,
            'controller_p95_ms':float(np.quantile(runtimes,.95)) if len(runtimes) else None}


def baselines(runtime,records,deadline,policies=BASELINES,progress=None):
    results={p:[] for p in policies}
    for j,record in enumerate(records):
        with runtime.clip(record) as clip:
            cache={}
            for policy in policies:
                name='adaptive-no-pcm' if policy=='guarded-no-pcm' else policy
                trace,delays,actions,wire=evaluate_clip(clip.pcm,clip.batches,runtime.model,runtime.mel,
                    name,deadline,9000,runtime.timing,cache,guard_ms=200 if policy=='guarded-no-pcm' else 0)
                results[policy].append(clip_result(record,trace,delays,actions,wire,runtime.labels[record['filename']],deadline))
        if progress and (j+1)%50==0:progress(f'baselines {deadline}: {j+1}/{len(records)}')
    return {p:{'summary':aggregate(v,deadline),'clips':v} for p,v in results.items()}


def rollout(env,policy,overhead_ms=0.):
    runtimes=[]
    while not env.done:
        state,mask=env.observation(),env.mask()
        start=time.perf_counter_ns()
        action=policy(state,mask)
        runtimes.append((time.perf_counter_ns()-start)/1e6)
        env.step(action,overhead_ms=overhead_ms)
    return runtimes


def learned(runtime,records,deadline,policy,overhead_ms=0.):
    results=[]
    for record in records:
        with runtime.clip(record) as clip:
            env=Environment(clip,runtime.labels[record['filename']],runtime.timing,deadline,rewards=False)
            times=rollout(env,policy,overhead_ms)
            results.append(clip_result(record,env.trace(),env.delays,env.actions,env.bytes,
                env.labels,deadline,times,env.invalid_requests))
    return {'summary':aggregate(results,deadline),'clips':results,'charged_controller_ms_per_frame':overhead_ms}


def paired_bootstrap(a,b,seed=2026,samples=2000):
    assert [r['filename'] for r in a['clips']]==[r['filename'] for r in b['clips']]
    groups=sorted({r['source_id'] for r in a['clips']})
    def values(result,metric):
        return np.array([[sum(r['metrics'][metric][k] for r in result['clips'] if r['source_id']==g)
                          for k in ('tp','fp','fn')] for g in groups],dtype=np.float64)
    def f1(v):
        tp,fp,fn=np.moveaxis(v,-1,0)
        return np.divide(2*tp,2*tp+fp+fn,out=np.zeros_like(tp),where=2*tp+fp+fn!=0)
    draws=np.random.default_rng(seed).integers(len(groups),size=(samples,len(groups)))
    results={}
    for metric in ('boundary','timely_boundary'):
        av,bv=values(a,metric),values(b,metric)
        delta=f1(bv[draws].sum(1))-f1(av[draws].sum(1))
        results[metric]={'point':float(f1(bv.sum(0))-f1(av.sum(0))),
                         'low':float(np.quantile(delta,.025)),'high':float(np.quantile(delta,.975))}
    return {'seed':seed,'samples':samples,'unit':'source-video group','groups':len(groups),**results}
