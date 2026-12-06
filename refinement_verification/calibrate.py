import time
from .core import *


def calibrate():
    if (OUT/'timing.json').exists():
        assert (OUT/'training_scaler.npz').exists()
        print('Reusing frozen training timing and scaler',flush=True);return
    assert (OUT/'train_pairs_complete.json').exists()
    rows=[]
    for r in partitions()['train']:
        d=load_gzip(OUT/'zero_cost_pairs/train'/(r['filename']+'.json.gz'))
        for frame,pair in d['pairs'].items():rows.append((r,pair))
    x=np.array([p['post_retrieval']['feature_vector'] for _,p in rows],np.float64)
    mean=x.mean(0);std=x.std(0);std[std<1e-8]=1
    dummy={'mean':mean,'std':std,'weight':np.ones(347),'bias':0.}
    times={k:[] for k in ('entropy','margin','classifier')}
    for kind in times:
        for state in x:
            for _ in range(3):
                start=time.perf_counter_ns();choose(state,kind,dummy);times[kind].append((time.perf_counter_ns()-start)/1e6)
    build=np.array([p['post_retrieval'].get('feature_build_ms',p['post_retrieval']['measured_verification_ms']) for _,p in rows])
    charge=float(np.quantile(build,.95)+max(np.quantile(t,.95) for t in times.values()))
    # Actual frozen-model computation, rather than timing a cache lookup.
    runtime=Runtime();checks=[]
    for i in np.linspace(0,len(rows)-1,min(16,len(rows)),dtype=int):
        record,pair=rows[i];info=pair['post_retrieval'];prefix=info['prefix'];frame=info['frame']
        with runtime.clip(record) as clip:
            features=list(clip.batches[:prefix]);modified=list(features);b,j=divmod(frame,5)
            modified[b]=modified[b].clone();modified[b][j]=torch.from_numpy(clip.teacher(frame))
            samples=[];error=0.
            with torch.inference_mode():
                for vectors,key in [(features,-1),(modified,frame)]:
                    predict(runtime.model,vectors) # warm-up
                    for _ in range(5):
                        tick=time.perf_counter_ns();actual=predict(runtime.model,vectors)
                        samples.append((time.perf_counter_ns()-tick)/1e6)
                        error=max(error,float(np.max(np.abs(actual-clip.predict(prefix,key)))))
            assert error<1e-7
            checks.append({'filename':record['filename'],'frame':frame,'prefix':prefix,
                'max_cached_vs_fresh_prediction_error':error,'fresh_pass_ms':samples})
    result={'source':'training only; current laptop CPU, one PyTorch thread','states':len(rows),
        'feature_build_p95_ms':float(np.quantile(build,.95)),
        'decision_p95_ms':{k:float(np.quantile(v,.95)) for k,v in times.items()},
        'charged_extra_ms':charge,'charged_bigru_calls':0,
        'compact_prefix_reused':'already computed before request; no extra pass for comparison',
        'fresh_bigru_p95_ms':float(np.quantile([t for c in checks for t in c['fresh_pass_ms']],.95)),
        'fresh_prediction_checks':checks}
    write(OUT/'timing.json',result)
    np.savez(OUT/'training_scaler.npz',mean=mean,std=std)
    print({k:v for k,v in result.items() if k!='fresh_prediction_checks'},flush=True)


if __name__=='__main__':calibrate()
