"""Complete train/validation replay with the existing final metric definitions."""
import argparse
import time

import numpy as np
import torch
from .common import *


def selections():
    rows=[]
    for c in COEFFICIENTS:
        for seed in SEEDS:
            folder=run_folder(c,seed)
            assert (folder/'complete.json').exists()
            for selector,name in [('primary','best.pt'),('constrained','best_constrained.pt')]:
                path=folder/name
                if not path.exists():continue
                saved=torch.load(path,map_location='cpu',weights_only=False)
                rows.append({'id':f'c{c}-s{seed}-e{saved["epoch"]}','kind':'v1',
                    'coefficient':c,'seed':seed,'selector':selector,'epoch':saved['epoch'],
                    'checkpoint':str(path.relative_to(ROOT)),'checkpoint_sha256':sha(path)})
    return rows


def run(runtime,records,spec,partition,allow_refine=True):
    mode='on' if allow_refine else 'off'; folder=OUT/'evaluation'/partition/spec['id']/mode
    if (folder/'result.json').exists():return read(folder/'result.json')
    policy=final.make_policy(spec,allow_refine);clips=[]
    for i,record in enumerate(records):
        path=folder/'clips'/(record['filename']+'.json')
        if path.exists():row=read(path)
        else:
            row=final.replay_one(runtime,record,policy)
            write(path,row)
        clips.append(row)
        if (i+1)%100==0:print('evaluate',partition,spec['id'],mode,i+1,'/',len(records),flush=True)
    result={'policy':spec,'allow_refine':allow_refine,'partition':partition,
            'summary':final.summarize(clips),'clips':clips}
    write(folder/'result.json',result)
    print('complete',partition,spec['id'],mode,result['summary']['timely_boundary']['micro_f1'],flush=True)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--partition',choices=['train','validation','both'],default='both')
    args=parser.parse_args();runtime=Runtime();selected=selections();write(OUT/'selections.json',selected)
    unique={s['id']:s for s in selected}
    for p,records in partitions().items():
        if args.partition not in ('both',p):continue
        for s in unique.values():
            for allow in (True,False):run(runtime,records,s,p,allow)
        for s in read(OUT/'protocol.json')['comparators']:
            # All comparators have full validation; train additionally anchors
            # reproduction and the reward ordering, without new model selection.
            if p=='train' and s['kind'] not in ('v1','report','guarded'):continue
            run(runtime,records,s,p)
    if args.partition in ('train','both'):
        new=read(OUT/'evaluation/train/V1-2000/on/result.json')
        old=read(ROOT/'output/controller_v2/train_backbone.json')
        assert len(new['clips'])==len(old['clips'])==639
        mae_error=0.
        for a,b in zip(new['clips'],old['clips']):
            for k in ('filename','events','requests','delays_ms','pcm_bytes','actions'):
                assert a[k]==b[k],(a['filename'],k)
            for k in ('boundary','timely_boundary'):
                x,y=a['metrics'][k],b['metrics'][k]
                for field in ('tp','fp','fn','micro_f1'):assert x[field]==y[field]
                if x['mae_ms'] is None or y['mae_ms'] is None:assert x['mae_ms']==y['mae_ms']
                else:mae_error=max(mae_error,abs(x['mae_ms']-y['mae_ms']))
        assert mae_error<1e-9
        write(OUT/'original_train_reproduction.json',{'status':'pass','recordings':639,
              'saved_reference':'output/controller_v2/train_backbone.json',
              'summary':new['summary'],'trace_equivalence':True,'max_boundary_mae_roundoff_ms':mae_error})


if __name__=='__main__':main()
