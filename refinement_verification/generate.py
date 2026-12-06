import argparse
from .core import *


def one(runtime,backbone,gates,part,record):
    path=OUT/'zero_cost_pairs'/part/(record['filename']+'.json.gz')
    if path.exists():return load_gzip(path)
    arrays,table=load_table(part,record);baseline=table['baseline']
    by_frame={r['candidate_frame']:r for r in table['outcomes']}
    oldpath=OLD/'recordings'/part/(record['filename']+'.json.gz')
    old=load_gzip(oldpath) if oldpath.exists() else None
    old_reject={r['candidate_frame']:r for r in old['B'].get('0',[])} if old else {}
    with runtime.clip(record) as clip:
        env,snapshots,actions=backbone_path(clip,record,runtime,backbone,arrays,table)
        triggers={};active={s['id']:gates[s['id']] for s in specs()}
        for frame,snapshot in enumerate(snapshots):
            env.restore(snapshot)
            for name in list(active):
                if active[name](env)==2:
                    assert env.mask()[2];triggers[name]=frame;del active[name]
            if not active:break
        triggers.update({name:None for name in active})
        pairs={}
        for frame in sorted(set(f for f in triggers.values() if f is not None)):
            accept,info=full_branch(env,snapshots[frame],record,backbone,actions,baseline,clip,'accept')
            equivalent(accept,by_frame[frame])
            if frame in old_reject:
                reject=old_reject[frame];reused=True
            else:
                reject,other=full_branch(env,snapshots[frame],record,backbone,actions,baseline,clip,'reject');reused=False
                assert np.array_equal(info['feature_vector'],other['feature_vector'])
            assert accept['requests']==reject['requests'] or json.dumps(accept['requests'])==json.dumps(reject['requests'])
            assert accept['pcm_bytes']==reject['pcm_bytes']
            assert accept['finalization_ms'][frame]==reject['finalization_ms'][frame]
            pairs[str(frame)]={'accept':enrich(by_frame[frame],clip,env.labels,env.timing),
                'reject':enrich(reject,clip,env.labels,env.timing),'post_retrieval':info,
                'history':int(arrays['history'][frame]),'reused_reject':reused,'reused_accept':True}
        out={'record':record,'triggers':triggers,'pairs':pairs,'baseline':enrich(baseline,clip,env.labels,env.timing),
             'source_table_sha256':sha(ROOT/'output/controller_v2/tables'/part/(record['filename']+'.npz'))}
    save_gzip(path,out);return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--partition',choices=['train','validation'],default='train');p.add_argument('--pilot',action='store_true');a=p.parse_args()
    setup();assert read(OUT/'stage2_decision.json')['proceed']
    runtime=Runtime();backbone=Backbone();gates={s['id']:make_policy(s) for s in specs()}
    rr=diagnostic_records('train')[:2] if a.pilot else partitions()[a.partition]
    for i,record in enumerate(rr):
        one(runtime,backbone,gates,a.partition,record)
        if (i+1)%50==0 or a.pilot:print('pairs',a.partition,i+1,'/',len(rr),flush=True)
    if not a.pilot:write(OUT/f'{a.partition}_pairs_complete.json',{'recordings':len(rr),'status':'pass'})


if __name__=='__main__':main()
