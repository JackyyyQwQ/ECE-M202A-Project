import json
from pathlib import Path
import numpy as np
import torch
from learned_controller_v1 import data
from learned_controller_v1.train import load_policy,masked_argmax
from learned_controller_v2.config import partitions,RHO
from final_evaluation import core as metrics

ROOT=data.ROOT
OUT=ROOT/'output/controller_v1_2'
PREVIOUS=ROOT/'output/controller_v1_1'
read=lambda p:json.loads(Path(p).read_text())
write=data.write_json
sha=data.sha
QUANTILES=[.10,.25,.50,.75,.90]
LABELS=['zero','q10','q25','q50','q75','q90','off']


def specs():
    return [r for r in read(PREVIOUS/'selections.json') if r['selector']=='primary']


class Runtime(data.FrozenRuntime):
    def __init__(self):
        self.allowed={r['filename']:r for rows in partitions().values() for r in rows}
        super().__init__();self.labels={k:v for k,v in self.labels.items() if k in self.allowed}
    def clip(self,record):
        assert self.allowed[record['filename']]==record
        destination=OUT/'cache'/(record['filename']+'.pkl');destination.parent.mkdir(parents=True,exist_ok=True)
        old=data.CACHE
        try:
            if destination.exists():data.CACHE=destination.parent
            clip=data.Clip(self,record);clip.path=destination;return clip
        finally:data.CACHE=old


def select(q,mask,wait_margin,refine_margin):
    """Margins gate eligibility, never alter relative Q ranking of survivors."""
    legal=mask.copy();assert legal[0] and np.isfinite(q).all()
    for action,margin in [(1,wait_margin),(2,refine_margin)]:
        legal[action] &= margin is not None and float(q[action])-float(q[0]) >= (margin or 0.)
    return int(np.where(legal,q,-np.inf).argmax())


class Policy:
    def __init__(self,spec,wait_margin,refine_margin):
        old,self.saved=load_policy(ROOT/spec['checkpoint']);self.model=old.model.requires_grad_(False)
        self.wait_margin,self.refine_margin=wait_margin,refine_margin
    @torch.inference_mode()
    def __call__(self,env):
        q=self.model(torch.from_numpy(env.observation())).numpy()
        return select(q,env.mask(),self.wait_margin,self.refine_margin)


def feasible(s):return s['mean_frame_delay_ms']<=850 and s['p95_frame_delay_ms']<=1400
def key(s):return (s['timely_boundary']['micro_f1'] or 0.,-s['mean_frame_delay_ms'],-s['pcm_bytes'])


def grid_value(spec,action,label):
    return read(OUT/'grids.json')[spec['id']][action][label]


def config(spec,w,r):
    return {'model':spec,'wait_label':w,'refine_label':r,
            'wait_margin':grid_value(spec,'WAIT',w),'refine_margin':grid_value(spec,'REFINE',r)}


def location(spec,w,r):return OUT/'validation'/spec['id']/f'wait_{w}__refine_{r}'
