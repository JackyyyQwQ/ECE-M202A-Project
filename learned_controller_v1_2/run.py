"""Fixed-grid causal replay; no optimizer, training or held-out evaluation."""
import argparse
import time
from .common import *
from .prepare import prepare


def equivalent(a,b):
    # Runtime requests are tuples; JSON restores them as lists.
    assert [tuple(x) for x in a['requests']]==[tuple(x) for x in b['requests']],(a['filename'],'requests')
    for k in ('filename','source_id','events','delays_ms','pcm_bytes','actions',
              'action_sequence','finalization_ms','total_wire_bytes_estimate'):
        assert a[k]==b[k],(a['filename'],k)
    for metric in ('boundary','timely_boundary','event'):
        for k in ('tp','fp','fn','micro_f1'):assert a['metrics'][metric][k]==b['metrics'][metric][k],(a['filename'],metric,k)


def pilot(runtime):
    path=OUT/'pilot.json'
    if path.exists():return read(path)
    # Thresholds are independent eligibility gates, not action-score offsets.
    assert select(np.array([0.,.5,.6]),np.ones(3,bool),.1,.7)==1
    assert select(np.array([0.,.5,.6]),np.ones(3,bool),.1,.55)==2
    assert select(np.array([0.,.5,.6]),np.array([1,1,0],bool),.6,0.)==0
    assert select(np.array([1.,1.,1.]),np.ones(3,bool),0.,0.)==0
    assert select(np.array([0.,.5,.6]),np.ones(3,bool),None,None)==0
    records=partitions()['train'][:3];checks=[]
    for s in specs():
        for r in records:
            for refine in ('zero','off'):
                new=metrics.replay_one(runtime,r,Policy(s,0.,0. if refine=='zero' else None))
                old=metrics.replay_one(runtime,r,metrics.make_policy(s,refine=='zero'))
                equivalent(new,old)
            p=Policy(s,grid_value(s,'WAIT','q50'),grid_value(s,'REFINE','q50'))
            row=metrics.replay_one(runtime,r,p)
            assert row['pcm_bytes']<=9000
            checks.append({'model':s['id'],'filename':r['filename'],'zero_controls':'exact',
                          'positive_margin_actions':row['actions']})
        print('pilot passed',s['id'],flush=True)
    result={'status':'pass','unit_fixtures':5,'training_recordings':3,'checks':checks,
            'zero_argmax_training_states':prepare()['training_histories']*6}
    write(path,result);return result


def run(runtime,s,w,r):
    folder=location(s,w,r);cfg=config(s,w,r);path=folder/'result.json'
    if path.exists():
        result=read(path);assert result['configuration']==cfg;return result
    clips=[];policy=Policy(s,cfg['wait_margin'],cfg['refine_margin']);start=time.monotonic()
    for record in partitions()['validation']:
        p=folder/'clips'/(record['filename']+'.json')
        row=read(p) if p.exists() else metrics.replay_one(runtime,record,policy)
        if not p.exists():write(p,row)
        clips.append(row)
    result={'configuration':cfg,'partition':'validation','summary':metrics.summarize(clips),'clips':clips}
    write(path,result)
    print('replay',s['id'],w,r,'F1',round(result['summary']['timely_boundary']['micro_f1'],6),
          'mean/p95',round(result['summary']['mean_frame_delay_ms'],2),result['summary']['p95_frame_delay_ms'],
          'requests',result['summary']['requests'],'seconds',round(time.monotonic()-start,1),flush=True)
    return result


def best(results,constrained):
    eligible=[r for r in results if not constrained or feasible(r['summary'])]
    if not eligible:return None
    def tie(r):
        c=r['configuration'];return (*key(r['summary']),
            float('inf') if c['wait_margin'] is None else c['wait_margin'],
            float('inf') if c['refine_margin'] is None else c['refine_margin'])
    r=max(eligible,key=tie)
    return {'configuration':r['configuration'],'summary':r['summary']}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['pilot','controls','A','B','all'],default='all')
    args=parser.parse_args();prepare();torch.set_num_threads(1);runtime=Runtime()
    pilot(runtime)
    if args.stage=='pilot':return
    # Always establish all exact zero controls before sweeping margins.
    controls=[]
    for s in specs():
        for r,mode in [('zero','on'),('off','off')]:
            result=run(runtime,s,'zero',r)
            previous=read(PREVIOUS/'evaluation/validation'/s['id']/mode/'result.json')
            assert len(result['clips'])==len(previous['clips'])==137
            for a,b in zip(result['clips'],previous['clips']):equivalent(a,b)
            controls.append({'model':s['id'],'refine':r,'recordings':137,'status':'exact trace/count agreement',
                             'reference_sha256':sha(PREVIOUS/'evaluation/validation'/s['id']/mode/'result.json')})
    write(OUT/'zero_controls.json',controls)
    if args.stage=='controls':return
    selections={}
    for s in specs():
        results=[run(runtime,s,w,'off') for w in LABELS]
        immediate=read(PREVIOUS/'evaluation/validation/REPORT/on/result.json')
        for a,b in zip(results[-1]['clips'],immediate['clips']):equivalent(a,b)
        selections[s['id']]={k:best(results,k=='constrained') for k in ('constrained','unconstrained')}
    a_path=OUT/'stage_A_selections.json'
    if a_path.exists():assert read(a_path)==selections
    else:write(a_path,selections)
    if args.stage=='A':return
    stage_b={};plan=[]
    for s in specs():
        chosen=selections[s['id']]['constrained']['configuration']['wait_label']
        anchors=list(dict.fromkeys(['zero',chosen]))
        plan += [config(s,w,r) for w in anchors for r in LABELS]
    frozen={'stage_A_sha256':sha(a_path),'configurations':plan,'protocol_sha256':sha(OUT/'protocol.json')}
    path=OUT/'stage_B_plan.json'
    if path.exists():assert read(path)==frozen
    else:write(path,frozen)
    for s in specs():
        results=[run(runtime,s,c['wait_label'],c['refine_label']) for c in plan if c['model']['id']==s['id']]
        stage_b[s['id']]={k:best(results,k=='constrained') for k in ('constrained','unconstrained')}
    write(OUT/'stage_B_selections.json',stage_b)
    write(OUT/'replays_complete.json',{'status':'pass','stage_A_configs':len(specs())*len(LABELS),
        'stage_B_configs':len(plan),'unique_configs':len(list((OUT/'validation').glob('*/*/result.json'))),
        'validation_recordings':137,'training_pilot_recordings':3,'held_out_access':False})


if __name__=='__main__':main()
