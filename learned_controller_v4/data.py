"""Independent reconstruction from annotations, events, timestamps and wire protocol."""
import gzip
from collections import Counter
from .common import *
from learned_controller_v1.data import annotations
from score_usb_traces import score
from replay_controller_eval import usb_bytes

def reconstruct(outcome,labels,timing):
 trace={'sample_rate_hz':16000,'coverage_samples':outcome['coverage_samples'],
  'events':outcome['events'],'requests':outcome['requests']}
 scores=score(trace,labels,DEADLINE)
 for metric in ('boundary','timely_boundary'):
  for k in ('tp','fp','fn'):assert scores[metric][0].get(k,0)==outcome['metrics'][metric][k]
 def util(counts):return 2*counts.get('tp',0)-RHO*(2*counts.get('tp',0)+counts.get('fp',0)+counts.get('fn',0))
 initial=score({**trace,'events':[],'requests':[]},labels,DEADLINE)['timely_boundary'][0]
 boundary=util(scores['timely_boundary'][0])-util(initial)
 times=np.asarray(outcome['delays_ms'])+(4096+(np.arange(len(outcome['delays_ms']))+1)*1024)/16
 if 'finalization_ms' in outcome:assert np.allclose(times,outcome['finalization_ms'],rtol=0,atol=1e-8)
 extra=sum(max(0.,float(t)-(timing['first_arrival_ms']+(i//5)*timing['batch_interval_ms']+
   (timing['head_first_ms'] if i//5==0 else timing['head_batch_ms']))) for i,t in enumerate(times))
 wire=sum(usb_bytes(int(frame),int(first)) for frame,first in outcome['requests'])
 assert wire==outcome['pcm_bytes']==outcome['pcm_wire_bytes'] and wire<=9000
 if 'extra_delay_sum_ms' in outcome:assert abs(extra-outcome['extra_delay_sum_ms'])<1e-7
 if 'initial_utility' in outcome:assert abs(util(initial)-outcome['initial_utility'])<1e-8
 if 'boundary_return' in outcome:assert abs(boundary-outcome['boundary_return'])<1e-8
 old=boundary-.02*extra/320-.05*wire/9000
 if 'return_value' in outcome:assert abs(old-outcome['return_value'])<1e-8
 return boundary-.05*wire/9000,extra/320,old

def statistics(g,m):
 # Use the loss's equality tolerance for target preference ties: affine
 # rescoring can leave roundoff-sized differences at a zero delay price.
 top=np.max(np.where(m,g,-np.inf),axis=1)
 best=np.argmax(m&(g>=top[:,None]-CONFIG['equal_return_tolerance']),axis=1)
 result={'states':len(g),'best_action_counts':{str(a):int((best==a).sum()) for a in range(3)}}
 for name,a,against in [('WAIT_vs_REPORT',1,[0]),('REFINE_vs_REPORT',2,[0]),('REFINE_vs_best_RW',2,[0,1])]:
  valid=m[:,a];others=np.max(np.where(m[:,against],g[:,against],-np.inf),axis=1)
  delta=g[valid,a]-others[valid];pos=delta[delta>CONFIG['equal_return_tolerance']]
  result[name]={'eligible':len(delta),'positive':len(pos),'positive_fraction':len(pos)/len(delta),
   'positive_sum':float(pos.sum()),'positive_mean':float(pos.mean()) if len(pos) else 0.,
   'positive_quantiles':np.quantile(pos,[0,.5,.9,.99,1]).tolist() if len(pos) else [],
   'all_mean_gain':float(delta.mean()),'zero':int((np.abs(delta)<=CONFIG['equal_return_tolerance']).sum())}
 return result

def prepare():
 if (OUT/'pretraining_analysis.json').exists():return read(OUT/'pretraining_analysis.json')
 setup();labels=annotations();timing=read(ROOT/'output/controller_v1/provenance.json')['timing']
 stats={};audit={'status':'pass','unique_outcomes_reconstructed':0,'legal_entries_verified':0,'max_original_return_error':0.,'partitions':{}}
 for part,records in partitions().items():
  matrices={c:[] for c in COEFFICIENTS};masks=[];indices=[]
  for ri,record in enumerate(records):
   source=V3/'targets'/part/(record['filename']+'.npz')
   with np.load(source) as z:old=z['returns'];mask=z['mask'];kind=z['kind']
   with gzip.open(source.with_suffix('.json.gz'),'rt') as f:meta=json.load(f)
   assert meta['npz_sha256']==sha(source)
   base=np.zeros_like(old);delay=np.zeros_like(old);cache={}
   for i,branches in enumerate(meta['outcomes']):
    for action,outcome in enumerate(branches):
     assert (outcome is not None)==bool(mask[i,action])
     if outcome is None:continue
     key=json.dumps([outcome['events'],outcome['requests'],outcome['delays_ms']],sort_keys=True)
     if key not in cache:
      cache[key]=reconstruct(outcome,labels[record['filename']],timing);audit['unique_outcomes_reconstructed']+=1
     b,d,reference=cache[key];base[i,action]=b;delay[i,action]=d
     error=abs(reference-old[i,action]);assert error<1e-8
     audit['max_original_return_error']=max(audit['max_original_return_error'],error);audit['legal_entries_verified']+=1
   folder=OUT/'components'/part;folder.mkdir(parents=True,exist_ok=True)
   path=folder/(record['filename']+'.npz');np.savez_compressed(path,base_without_delay=base,delay_units=delay,mask=mask,kind=kind)
   for c in COEFFICIENTS:
    # Preserve exact reference labels after independent verification; reduced coefficients are affine rescoring.
    values=old+(.02-c)*delay
    assert np.allclose(values[mask],(base-c*delay)[mask],rtol=0,atol=1e-8)
    dest=OUT/'targets'/tag(c)/part;dest.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest/(record['filename']+'.npz'),returns=values)
    matrices[c].append(values)
   write_json(path.with_suffix('.json'),{'record':record,'v3_array_sha256':sha(source),
    'v3_outcomes_sha256':sha(source.with_suffix('.json.gz')),'components_sha256':sha(path),'protocol_sha256':sha(OUT/'protocol.json')})
   masks.append(mask);indices.append(kind)
   if (ri+1)%50==0:log(f'independent reconstruction {part} {ri+1}/{len(records)}')
  m=np.concatenate(masks);k=np.concatenate(indices)
  stats[part]={}
  for c in COEFFICIENTS:
   g=np.concatenate(matrices[c]);stats[part][tag(c)]={'all':statistics(g,m),
    'backbone_path':statistics(g[k==0],m[k==0]),
    'post_refinement_states':int((k==1).sum())}
  audit['partitions'][part]={'recordings':len(records),'states':len(m)}
 baseline={}
 for name,result in references().items():
  components=[reconstruct(x,labels[x['filename']],timing) for x in result['clips']]
  baseline[name]={'timely_f1':result['summary']['timely_boundary']['micro_f1'],
   'mean_delay_ms':result['summary']['mean_frame_delay_ms'],'p95_delay_ms':result['summary']['p95_frame_delay_ms'],
   'mean_rewards':{tag(c):float(np.mean([b-c*d for b,d,_ in components])) for c in COEFFICIENTS},
   'mean_delay_units':float(np.mean([d for _,d,_ in components]))}
 trainrefs={'REPORT':read(ROOT/'output/controller_deadline_sweep/2000/train_report.json'),
  'V1':read(V2/'train_original_v1.json')}
 training={}
 for name,result in trainrefs.items():
  components=[reconstruct(x,labels[x['filename']],timing) for x in result['clips']]
  training[name]={tag(c):float(np.mean([b-c*d for b,d,_ in components])) for c in COEFFICIENTS}
 write_json(OUT/'reconstruction_audit.json',audit)
 analysis={'action_preferences':stats,'validation_baselines':baseline,'available_training_baseline_rewards':training,
  'scope':'completed before any V4 training; no new audio inference trajectory generated for target rescoring'}
 write_json(OUT/'pretraining_analysis.json',analysis);return analysis

def load_buffer(records,part,c):
 pieces=[]
 for r in records:
  with np.load(V3/'targets'/part/(r['filename']+'.npz')) as z:a={k:z[k] for k in z.files}
  with np.load(OUT/'targets'/tag(c)/part/(r['filename']+'.npz')) as z:a['returns']=z['returns']
  pieces.append(a)
 return {k:np.concatenate([x[k] for x in pieces]) for k in pieces[0]}

def refresh_statistics():
 """Recompute descriptive statistics from already verified targets, no inference."""
 analysis=read(OUT/'pretraining_analysis.json')
 for part,records in partitions().items():
  for c in COEFFICIENTS:
   b=load_buffer(records,part,c);g=b['returns'];m=b['mask'];k=b['kind']
   analysis['action_preferences'][part][tag(c)]={'all':statistics(g,m),
    'backbone_path':statistics(g[k==0],m[k==0]),'post_refinement_states':int((k==1).sum())}
 write_json(OUT/'pretraining_analysis.json',analysis)
