"""Focused causal and oracle checks; real-model replay tests use training only."""
import itertools
from types import SimpleNamespace
from .core import *


def tests():
    state=np.arange(61,dtype=np.float32)/61
    class Fake:
        labels=['hidden ground truth'];future=['unreceived'];duration=10000
        def observation(self):return state.copy()
    env=Fake();small=np.linspace(0,1,128,dtype=np.float32);large=small[::-1].copy()
    p0=np.linspace(.1,.9,10,dtype=np.float32);p1=p0[::-1].copy()
    x=inputs(env,small,large,p0,p1)
    env.labels=['changed'];env.future=['changed'];env.duration=1
    assert np.array_equal(x,inputs(env,small,large,p0,p1))
    assert np.array_equal(x[:128],small) and np.array_equal(x[128:256],large)
    assert np.array_equal(x[276:286],p1-p0)
    tie=x.copy();tie[266:276]=tie[256:266]
    assert not choose(tie,'entropy') and not choose(tie,'margin')
    model={'mean':np.zeros(347),'std':np.ones(347),'weight':np.zeros(347),'bias':0.}
    assert not choose(x,'classifier',model)
    runtime=Runtime();backbone=Backbone();checks=[]
    for record in diagnostic_records('train')[:2]:
        arr,table=load_table('train',record);old=load_gzip(OLD/'recordings/train'/(record['filename']+'.json.gz'))
        with runtime.clip(record) as clip:
            env,snapshots,actions=backbone_path(clip,record,runtime,backbone,arr,table)
            frame=int(arr['candidate_frame'][0]);by={a:{r['candidate_frame']:r for r in old['B'][a]} for a in ('0','1')}
            for kind,a in [('reject','0'),('accept','1')]:
                actual,info=full_branch(env,snapshots[frame],record,backbone,actions,table['baseline'],clip,kind)
                equivalent(actual,by[a][frame]);checks.append({'filename':record['filename'],'frame':frame,'mode':kind})
            # Verifier input is assembled from this one received prefix. Its
            # declared prediction slice must reproduce real post-retrieval inputs.
            f=frame;prefix=int(arr['prefix'][f,0]) if arr['prefix'].ndim>1 else int(arr['prefix'][f])
            assert info['prefix']==prefix
            # Exercise the actual verification hook with labels, remaining
            # horizon and unreceived caches/features perturbed in memory.
            original_labels=env.labels
            future_batches=clip.batches[prefix:]
            future_predictions={k:v for k,v in clip.predictions.items() if k[0]>prefix}
            old_keys=set(clip.predictions);old_dirty=clip.dirty
            env.restore(snapshots[frame]);env.total+=10000;env.labels=[]
            clip.batches[prefix:]=[b+123 for b in future_batches]
            for k in future_predictions:clip.predictions[k]=np.full_like(future_predictions[k],.987)
            wrapper=VerificationClip(clip,env,'accept');env.clip=wrapper
            try:
                env.step(2)
                assert np.array_equal(wrapper.info['feature_vector'],info['feature_vector'])
            finally:
                env.clip=clip;env.labels=original_labels
                clip.batches[prefix:]=future_batches;clip.predictions.update(future_predictions)
                for key in set(clip.predictions)-old_keys:del clip.predictions[key]
                clip.dirty=old_dirty
    d=load_gzip(OUT/'stage1_outcomes.json.gz');pair=d['triggers']['Uncertainty-REFINE'];bases=d['baseline']['clips'][:4]
    options=[[r,a] for r,a in zip(pair['reject']['clips'][:4],pair['accept']['clips'][:4])]
    chosen=oracle(options,bases)['summary']['timely_boundary']['micro_f1']
    exhaustive=max(result(list(rows),bases)['summary']['timely_boundary']['micro_f1'] for rows in itertools.product(*options))
    assert chosen==exhaustive
    write(OUT/'correctness.json',{'status':'pass','input_dimension':347,
        'checks':['inputs independent of labels/unreceived metadata/duration', 'feature/prediction slice ordering',
        'neutral rule and classifier ties reject','charged alpha=0/1 real replay matches saved outcomes',
        'same-prefix causal prediction anchors','live-hook invariance to labels, remaining horizon and unreceived feature/prediction perturbations',
        'pooled-F1 oracle agrees with exhaustive 16-choice fixture'],
        'real_rollouts':checks})
    print('correctness passed',flush=True)


if __name__=='__main__':tests()
