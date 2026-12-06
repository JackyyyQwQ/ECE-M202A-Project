from .core import *
from .train import ranking_metrics

def on_policy(runtime,records,policy):
 rows=[];outcomes=[];requests=positive=missed=opportunities=0
 regret=[];correct=[];weights=[]
 for ri,record in enumerate(records):
  with runtime.clip(record) as clip:
   env=Environment(clip,runtime.labels[record['filename']],runtime.timing,DEADLINE,RHO);actions=[]
   while not env.done:
    a=policy(env);mask=env.mask()
    if (env.frame%10==0 and mask.sum()>1) or a==2:
     s=snapshot(env,actions);x=policy.features(env);identity=env.history_id()
     with torch.inference_mode():q=policy.model(torch.from_numpy(x)).numpy()
     branches={int(k):complete_branch(env,record,s,int(k),policy) for k in np.flatnonzero(mask)}
     g=np.array([branches[k]['return_value'] if k in branches else -np.inf for k in range(3)])
     benefit=float(g[2]-max(g[:2])) if mask[2] else None
     available=mask[2] and benefit>1e-10
     requests+=a==2;positive+=(a==2 and available)
     opportunities+=available;missed+=(a!=2 and available)
     for u,v in [(0,1),(0,2),(1,2)]:
      if mask[u] and mask[v] and abs(g[u]-g[v])>1e-10:
       correct.append((q[u]-q[v])*(g[u]-g[v])>0);weights.append(abs(g[u]-g[v]))
     regret.append(float(np.max(g)-g[a]))
     rows.append({'filename':record['filename'],'source_id':record['source_id'],'frame':s['frame'],
       'history':identity,'chosen_action':a,'mask':mask.tolist(),'scores':q.tolist(),
       'returns':[float(v) if np.isfinite(v) else None for v in g],'refine_advantage':benefit,
       'post_refinement':s['refined']>=0,'decision_regret':regret[-1]})
     outcomes.append({'filename':record['filename'],'frame':s['frame'],'branches':branches})
     env.restore(s)
    env.step(a);actions.append(a)
  if (ri+1)%25==0:log(f'actual-policy diagnostic {ri+1}/{len(records)}')
 return {'summary':{'sampled_states':len(rows),'requests':requests,'beneficial_requests':positive,
  'beneficial_request_precision':positive/requests if requests else None,
  'sampled_refinement_opportunities':int(opportunities),'sampled_missed_refinements':int(missed),
  'pair_accuracy':float(np.mean(correct)) if correct else None,
  'return_gap_weighted_accuracy':float(np.average(correct,weights=weights)) if weights else None,
  'mean_decision_regret':float(np.mean(regret)) if regret else None,
  'definition':'full same-prefix outcomes with selected V3 continuation; beneficial REFINE exceeds best legal REPORT/WAIT; every chosen request plus every tenth decision sampled'},
  'rows':rows,'outcomes':outcomes}
