"""Complete legal counterfactual returns under an explicitly frozen continuation."""
import time
from collections import Counter
from .common import *


def restore(env,s):env.restore(s['snapshot'])
def snap(env,actions):return {'snapshot':env.snapshot(),'prefix':list(actions),'fingerprint':fingerprint(env,actions)}


def branch(env,record,s,action,policy):
    restore(env,s);actions=list(s['prefix']);env.step(action);actions.append(action)
    while not env.done:
        a=policy(env);env.step(a);actions.append(a)
    return finish(env,record,actions)


def generate_one(runtime,record,checkpoint,folder,round_number,earlier=None):
    path=folder/(record['filename']+'.npz');meta=path.with_suffix('.json.gz')
    if path.exists() and meta.exists():
        info=read_gzip(meta);assert info['checkpoint_sha256']==sha(checkpoint) and info['npz_sha256']==sha(path)
        return info['stats']
    start=time.monotonic();policy=Policy(model_at(checkpoint).requires_grad_(False),cache=True)
    oldarrays=oldmeta=None;oldlookup={};source={}
    if round_number==1:
        op=ROOT/'output/controller_v3/targets/train'/(record['filename']+'.npz')
        with np.load(op) as z:oldarrays={k:z[k] for k in z.files}
        oldmeta=read_gzip(op.with_suffix('.json.gz'));assert oldmeta['npz_sha256']==sha(op)
        oldlookup={int(h):i for i,h in enumerate(oldarrays['history'])}
        source={'array_sha256':sha(op),'outcome_sha256':sha(op.with_suffix('.json.gz')),'origin':'V3 full targets with V2-derived matched refinement branches'}
    rows=[];outcomes=[];pool={};stats=Counter();seen={}
    with runtime.clip(record) as clip:
        env=Environment(clip,runtime.labels[record['filename']],runtime.timing,2000,rewards=False)
        snapshots=[];actions=[];path_actions=[]
        while not env.done:
            s=snap(env,actions);snapshots.append(s);a=policy(env);path_actions.append(a)
            env.step(a);actions.append(a)
        baseline=finish(env,record,actions)
        def outcome_index(result):
            key=hashlib.sha256(json.dumps([result['events'],result['requests'],result['delays_ms'],result['action_sequence']],sort_keys=True).encode()).hexdigest()
            if key not in pool:pool[key]=len(outcomes);outcomes.append(result)
            return pool[key]
        def add(s,kind,known=None):
            restore(env,s);assert fingerprint(env,s['prefix'])==s['fingerprint']
            if s['fingerprint'] in seen:
                if kind=='retained':stats['retained_duplicate_of_fresh']+=1
                return
            state=env.observation();mask=env.mask();base=policy(env);history=env.history_id()
            values=np.zeros(3,np.float64);indices=[-1]*3;reuse=[False]*3
            oldi=oldlookup.get(history)
            if oldi is not None:
                assert np.array_equal(state,oldarrays['state'][oldi,:61]) and np.array_equal(mask,oldarrays['mask'][oldi])
                assert env.now==oldarrays['before_ms'][oldi] and env.refined==oldarrays['refined'][oldi]
            for a in np.flatnonzero(mask):
                a=int(a)
                result=known if a==base and known is not None else branch(env,record,s,a,policy)
                stats['current_policy_base_reuse' if a==base and known is not None else 'simulated_complete_branches']+=1
                if oldi is not None:
                    old=oldmeta['outcomes'][oldi][a]
                    assert old is not None
                    prefix_ok=(old['action_sequence'][:s['snapshot']['frame']]==s['prefix'] and old['finalization_ms'][:s['snapshot']['frame']]==s['snapshot']['times'] and old['events'][:len(s['snapshot']['events'])]==s['snapshot']['events'])
                    if prefix_ok and result['action_sequence']==old['action_sequence']:
                        same(result,old)
                        # Suffix legality and actual full-policy choices were checked by
                        # executing this branch. Full V1 need not equal masked V1 globally.
                        assert abs(components(old,runtime.timing)['return']-result['components']['return'])<1e-8
                        reuse[a]=True;stats['exact_V3_outcomes_reused']+=1
                    else:stats['V3_history_or_continuation_mismatch']+=1
                values[a]=result['components']['return'];indices[a]=outcome_index(result)
                stats['legal_'+str(a)]+=1
            row={'state':state,'mask':mask,'returns':values,'base_action':base,'history':history,
                'frame':s['snapshot']['frame'],'refined':s['snapshot']['refined'],'retained':kind=='retained',
                'kind':kind,'fingerprint':s['fingerprint'],'prefix':s['prefix'],'outcome_indices':indices,'reuse':reuse}
            seen[s['fingerprint']]=len(rows);rows.append(row)
        for i,s in enumerate(snapshots):
            if i%5==0 or path_actions[i] in (1,2) or i==len(snapshots)-1:add(s,'visited',baseline)
        # Outcome-independent branch seeds; include legal WAIT and post-retrieval histories.
        eligible={a:[s for s in snapshots if legal_at(env,s,a)] for a in (1,2)}
        forced=[]
        for a,qs in [(1,[.5]),(2,[.25,.75])]:
            candidates=eligible[a]
            if candidates:
                forced.extend((a,candidates[int(q*(len(candidates)-1))]) for q in qs)
        for action,s in forced:
            restore(env,s);seq=list(s['prefix']);env.step(action);seq.append(action);post=[]
            while not env.done:
                if env.frame==s['snapshot']['frame']+1 or env.frame%10==0 or env.frame==env.total-1:post.append(snap(env,seq))
                a=policy(env);env.step(a);seq.append(a)
            result=finish(env,record,seq)
            for ps in post:add(ps,'post_REFINE' if action==2 else 'post_WAIT',result)
        if earlier is not None:
            prior=read_gzip(earlier/(record['filename']+'.json.gz'))
            for item in prior['rows'][::4]:
                env.reset();seq=[]
                for a in item['prefix']:env.step(a);seq.append(a)
                assert fingerprint(env,seq)==item['fingerprint']
                add(snap(env,seq),'retained')
        stats.update(states=len(rows),post_refinement=sum(r['refined']>=0 for r in rows),
                     visited=sum(r['kind']=='visited' for r in rows),retained=sum(r['retained'] for r in rows),
                     unique_complete_outcomes=len(outcomes))
    arrays={}
    for k,dtype in [('state',np.float32),('mask',bool),('returns',np.float64),('base_action',np.int64),
                   ('history',np.uint64),('frame',np.int32),('refined',np.int32),('retained',bool),('reuse',bool)]:
        arrays[k]=np.asarray([r[k] for r in rows],dtype=dtype)
    arrays['advantage']=arrays['returns']-arrays['returns'][np.arange(len(rows)),arrays['base_action']][:,None]
    arrays['advantage'][~arrays['mask']]=0.
    assert arrays['state'].shape[1]==61 and np.isfinite(arrays['advantage']).all()
    path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,**arrays)
    metadata=[{k:v for k,v in r.items() if k not in arrays and k!='advantage'} for r in rows]
    info={'record':record,'checkpoint':str(checkpoint.relative_to(ROOT)),'checkpoint_sha256':sha(checkpoint),
          'npz_sha256':sha(path),'protocol_sha256':sha(OUT/'protocol.json'),'round':round_number,
          'source':source,'rows':metadata,'outcomes':outcomes,'baseline':baseline,
          'stats':dict(stats),'seconds':time.monotonic()-start}
    save_gzip(meta,info);return info['stats']


def legal_at(env,s,a):
    restore(env,s);return bool(env.mask()[a])


def generate(runtime,records,checkpoint,folder,round_number,earlier=None):
    allowed={r['filename']:r for r in partitions()['train']};stats=Counter()
    for i,record in enumerate(records):
        assert allowed[record['filename']]==record
        stats.update(generate_one(runtime,record,checkpoint,folder,round_number,earlier))
        if (i+1)%12==0 or i+1==len(records):print('targets',str(folder.relative_to(OUT)),i+1,len(records),dict(stats),flush=True)
    write(folder/'summary.json',{'recordings':len(records),'stats':dict(stats),'checkpoint_sha256':sha(checkpoint)})
    return dict(stats)


def load_buffer(folder,records):
    pieces=[]
    for record in records:
        with np.load(folder/(record['filename']+'.npz')) as z:pieces.append({k:z[k] for k in z.files})
    return {k:np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
