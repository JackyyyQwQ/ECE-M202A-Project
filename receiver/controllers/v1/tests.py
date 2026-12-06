"""Focused acceptance tests including real-model legacy equivalence."""
import copy
import json
import numpy as np
import torch
from .core import Environment, baseline_action, utility
from .data import OUT, write_json
from .train import masked_argmax, targets
from replay_controller_eval import evaluate_clip
from score_usb_traces import score


def run(runtime,records):
    checks=[]
    for record in records[:3]:
        with runtime.clip(record) as clip:
            for deadline in (1000,1200):
                cache={}
                for policy in ('report','lookahead-one-batch','uncertainty-refine','adaptive-no-pcm','adaptive','guarded-no-pcm'):
                    name='adaptive-no-pcm' if policy=='guarded-no-pcm' else policy
                    guard=200 if policy=='guarded-no-pcm' else 0
                    trace,delays,actions,wire=evaluate_clip(clip.pcm,clip.batches,runtime.model,runtime.mel,
                        name,deadline,9000,runtime.timing,cache,guard_ms=guard)
                    env=Environment(clip,runtime.labels[record['filename']],runtime.timing,deadline,legacy=True,rewards=False)
                    while not env.done:env.step(baseline_action(env,name,guard),enforce=False)
                    assert env.events==trace['events'],(record['filename'],deadline,policy,'events')
                    assert np.allclose(env.delays,delays,rtol=0,atol=1e-8),(policy,'times')
                    # Counter absent-zero entries have no semantic difference.
                    assert env.actions==actions and env.bytes==wire,(policy,env.actions,actions)
                    assert env.requests==trace['requests']
                    assert score(env.trace(),env.labels,deadline)==score(trace,env.labels,deadline)
                    checks.append(f'legacy_equivalence/{record["filename"]}/{deadline}/{policy}')
            env=Environment(clip,runtime.labels[record['filename']],runtime.timing,1200,.4)
            state=env.observation();assert state.shape==(61,) and state.dtype==np.float32
            assert not state[59] and state[60] and np.array_equal(state[30:40],np.zeros(10))
            assert np.isclose(state[51],env.slack()/1000) and state[55]==1
            snap=env.snapshot();before=env.history_id()
            for action in np.flatnonzero(env.mask()):
                ns,_,done,nm,info=env.step(int(action))
                assert env.frame==1 and info['duration_ms']>=0
                env.restore(snap)
                assert env.history_id()==before and np.array_equal(env.observation(),state)
            # Future labels, future unreceived features and future PCM cannot change a decision.
            oldlabels=env.labels;env.labels=[('Dog',.1,9.9)]
            assert np.array_equal(env.observation(),state);env.labels=oldlabels
            original=clip.batches[-1];clip.batches[-1]=original+123
            oldpred=clip.predictions.pop((1,-1),None)
            assert np.array_equal(clip.predict(1,-1),env.scores)
            clip.batches[-1]=original
            if oldpred is not None:clip.predictions[(1,-1)]=oldpred
            tail=clip.pcm[-100:].copy();clip.pcm[-100:]=32767
            assert np.array_equal(env.observation(),state);clip.pcm[-100:]=tail
            # Signed slack, expiry, and the budget mask are not confidence masks.
            env.now+=3000
            assert not env.mask()[1] and not env.mask()[2] and env.mask()[0]
            assert env.observation()[51]<0 and not env.interval()[1]
            env.restore(snap)
            if env.mask()[2]:
                env.step(2);assert env.refined==0 and env.bytes>0 and not env.mask()[2]
                assert (env.arrived,0) in clip.predictions
                assert not np.array_equal(clip.teacher(0),clip.batches[0][0].numpy())
            env.restore(snap)
            rng=np.random.default_rng(2026)
            while not env.done:
                s=env.observation()
                assert bool(s[60])==(env.frame+1<env.arrived*5)
                assert np.isclose(s[55],(env.arrived*5-env.frame)/5)
                if env.eof:assert s[52]==0 and not env.mask()[1]
                env.step(int(rng.choice(np.flatnonzero(env.mask()))))
            assert not env.observation().any() and not env.mask().any()
            final=score(env.trace(),env.labels,1200)['timely_boundary'][0]
            assert env.counts==final
            assert np.isclose(env.boundary_sum,utility(final,.4)-env.initial_utility)
            assert len(env.times)==env.total and np.all(np.diff(env.times)>=0)
            checks.append(f'observation_snapshot_causality_mask_reward/{record["filename"]}')
    # DDQN selects with online, evaluates with target; terminal masks are empty.
    class Constant(torch.nn.Module):
        def __init__(self,values):super().__init__();self.register_buffer('values',torch.tensor(values,dtype=torch.float32))
        def forward(self,x):return self.values.expand(len(x),-1)
    online=Constant([1,100,3]);target=Constant([10,2,7])
    mask=torch.tensor([[True,False,True],[False,False,False]])
    result=targets(online,target,torch.zeros(2,61),mask,torch.tensor([.5,-1.]),torch.tensor([False,True]))
    assert torch.equal(result,torch.tensor([7.5,-1.]))
    assert int(masked_argmax(torch.zeros(3),torch.ones(3,dtype=torch.bool)))==0
    checks.append('masked_double_dqn_terminal_and_tie_break')
    split=json.loads((OUT/'splits.json').read_text())
    ids=[{r['source_id'] for r in split['partitions'][k]} for k in ('train','validation','test')]
    assert not(ids[0]&ids[1] or ids[1]&ids[2] or ids[0]&ids[2])
    excluded={r['source_id'] for r in split['excluded_public_overlap']}
    assert not set.union(*ids)&excluded
    checks.append('source_group_disjoint_splits_public_overlap_excluded')
    result={'status':'pass','checks':checks,'count':len(checks)}
    write_json(OUT/'acceptance_checks.json',result)
    return result
