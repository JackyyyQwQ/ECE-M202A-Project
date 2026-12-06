import time
import torch
from .common import *
from learned_controller_v1.core import Environment
from learned_controller_v2.policy import Backbone
from learned_controller_v2.tables import load_table
from controller_overlooked.core import backbone_path,branch
from final_evaluation.core import make_policy,event_counts,communication,summarize
from usb_detect import predict


class Runtime(data.FrozenRuntime):
    def __init__(self):
        self.allowed={r['filename']:r for rr in partitions().values() for r in rr}
        super().__init__();self.labels={k:v for k,v in self.labels.items() if k in self.allowed}
    def clip(self,record):
        assert self.allowed[record['filename']]==record
        target=OUT/'cache'/(record['filename']+'.pkl');target.parent.mkdir(exist_ok=True,parents=True)
        old=data.CACHE
        try:
            if target.exists():data.CACHE=target.parent
            clip=data.Clip(self,record);clip.path=target;return clip
        finally:data.CACHE=old


def inputs(env,small,large,p0,p1):
    # Current state has charged retrieval time/bytes but still the committed
    # compact prediction. No report for this frame has yet been committed.
    state=env.observation()
    x=np.concatenate([small,large,p0,p1,p1-p0,state]).astype(np.float32)
    assert x.shape==(347,) and np.isfinite(x).all()
    return x


def choose(x,kind,model=None):
    p0,p1=x[256:266],x[266:276]
    if kind=='accept':return True
    if kind=='reject':return False
    if kind=='entropy':
        def h(p):
            p=np.clip(p,1e-7,1-1e-7).astype(np.float64)
            return float(np.mean(-p*np.log(p)-(1-p)*np.log(1-p)))
        return h(p1)<h(p0)
    if kind=='margin':
        thresholds=np.where(x[286+10:286+20]>.5,.3,.5)
        return np.abs(p1-thresholds).min()>np.abs(p0-thresholds).min()
    assert kind=='classifier'
    return float(np.dot((x-model['mean'])/model['std'],model['weight'])+model['bias'])>0.


class VerificationClip:
    """Accept/reject before current reporting; no changes to Environment.step."""
    def __init__(self,base,env,kind,overhead=0.,model=None):
        self.base,self.env,self.kind,self.overhead,self.model=base,env,kind,overhead,model
        self.pcm,self.batches,self.record=base.pcm,base.batches,base.record
        self.predictions=base.predictions;self.decision=None;self.info=None
    def predict(self,arrived,refined):
        if refined<0:return self.base.predict(arrived,-1)
        if self.decision is None:
            assert self.env.frame==refined and self.env.requests and self.env.bytes>0
            assert (arrived,-1) in self.base.predictions,'Compact prefix prediction must already exist'
            p0=self.base.predictions[(arrived,-1)]
            assert np.array_equal(self.env.scores,p0),'Anchor is the actually computed pre-request prefix'
            p1=self.base.predict(arrived,refined) # normal replacement computation, already charged
            tick=time.perf_counter_ns()
            block,index=divmod(refined,5);assert block<arrived
            small=self.batches[block][index].numpy();large=self.base.teacher(refined)
            x=inputs(self.env,small,large,p0[refined],p1[refined])
            build_ms=(time.perf_counter_ns()-tick)/1e6
            decision=choose(x,self.kind,self.model)
            elapsed=(time.perf_counter_ns()-tick)/1e6
            self.decision=bool(decision)
            self.info={'frame':refined,'prefix':arrived,'decision_ms':self.env.now,
                'feature_vector':x.tolist(),'accepted':self.decision,'measured_verification_ms':elapsed,'feature_build_ms':build_ms,
                'extra_bigru_calls':0,'compact_prediction_retained':True,'charged_verification_ms':self.overhead}
            self.env.now+=self.overhead
        return self.base.predict(arrived,refined if self.decision else -1)


def full_branch(env,snapshot,record,backbone,actions,baseline,clip,kind,overhead=0.,model=None):
    env.restore(snapshot);wrapper=VerificationClip(clip,env,kind,overhead,model);env.clip=wrapper
    row=branch(env,snapshot,record,backbone,actions,baseline)
    env.clip=clip
    assert wrapper.info and row['requests'][0][0]==wrapper.info['frame']
    return row,wrapper.info


def enrich(row,clip,labels,timing):
    row=dict(row);row['metrics']=dict(row['metrics'])
    row['metrics']['event'],_,_=event_counts(row['events'],labels,row['coverage_samples'])
    row.update(communication(clip,row['requests'],timing))
    row['total_wire_bytes_estimate']=row['compact_stream_wire_bytes_estimate']+row['pcm_bytes']
    return row
