import argparse
from .core import *


def retime(part):
    assert (OUT/f'{part}_pairs_complete.json').exists()
    charge=read(OUT/'timing.json')['charged_extra_ms'];runtime=Runtime();backbone=Backbone()
    for i,record in enumerate(partitions()[part]):
        path=OUT/'charged_pairs'/part/(record['filename']+'.json.gz')
        if path.exists():
            assert load_gzip(path)['charged_extra_ms']==charge
            continue
        source=load_gzip(OUT/'zero_cost_pairs'/part/(record['filename']+'.json.gz'))
        arrays,table=load_table(part,record);base=source['baseline'];pairs={}
        with runtime.clip(record) as clip:
            env,snapshots,actions=backbone_path(clip,record,runtime,backbone,arrays,table)
            for frame,old in source['pairs'].items():
                f=int(frame);pair={'history':old['history']}
                for mode in ('accept','reject'):
                    row,info=full_branch(env,snapshots[f],record,backbone,actions,base,clip,mode,charge)
                    assert np.array_equal(info['feature_vector'],old['post_retrieval']['feature_vector'])
                    assert json.dumps(row['requests'])==json.dumps(old[mode]['requests'])
                    assert row['pcm_bytes']==old[mode]['pcm_bytes']
                    pair[mode]=enrich(row,clip,env.labels,env.timing)
                    if mode=='accept':pair['post_retrieval']=info
                assert pair['accept']['finalization_ms'][f]==pair['reject']['finalization_ms'][f]
                pairs[frame]=pair
        save_gzip(path,{**source,'pairs':pairs,'charged_extra_ms':charge})
        if (i+1)%50==0:print('retime',part,i+1,'/',len(partitions()[part]),flush=True)
    write(OUT/f'{part}_charged_complete.json',{'status':'pass','recordings':len(partitions()[part]),'charged_extra_ms':charge})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--partition',choices=['train','validation'],default='train');a=p.parse_args();retime(a.partition)
