from .common import *
from .generate import generate,load_buffer,branch,snap
from .train import loss_terms,evaluate
from learned_controller_v4.data import reconstruct


def checks(runtime):
    if (OUT/'correctness.json').exists():return read(OUT/'correctness.json')
    # Relative loss is shift invariant, ignores illegal actions, and has finite gradients.
    q=torch.tensor([[.1,.2,99.],[.3,-.1,.2]],requires_grad=True)
    anchor=q.detach().clone();mask=torch.tensor([[True,True,False],[True,False,True]])
    base=torch.tensor([1,0]);target=torch.tensor([[.4,0.,20.],[0.,50.,-.3]])
    loss,*_=loss_terms(q,anchor,target,mask,base)
    shifted=loss_terms(q+3,anchor+3,target,mask,base)[0]
    assert torch.allclose(loss,shifted,atol=1e-6)
    loss.backward();assert torch.isfinite(q.grad).all() and q.grad[0,2]==0 and q.grad[1,1]==0
    assert q.grad[0,0]<0 and q.grad[0,1]>0
    records=diagnostic()[:3];folder=OUT/'targets/round1'
    generate(runtime,records,CHECKPOINT,folder,1)
    count=0;reuse=0;maxerror=0.
    for record in records:
        info=read_gzip(folder/(record['filename']+'.json.gz'))
        with np.load(folder/(record['filename']+'.npz')) as z:arrays={k:z[k] for k in z.files}
        for row in info['outcomes']:
            b,d,_=reconstruct(row,runtime.labels[record['filename']],runtime.timing)
            error=abs(row['components']['return']-(b-.005*d));assert error<1e-8
            maxerror=max(error,maxerror);count+=1
        reuse+=info['stats'].get('exact_V3_outcomes_reused',0)
        assert np.all(arrays['advantage'][np.arange(len(arrays['state'])),arrays['base_action']]==0.)
        # Independent per-step utility/delay/byte telescoping on two full trajectories.
        policy=Policy(model_at(CHECKPOINT));sequences=[info['baseline']['action_sequence']]
        request=next((o for o in info['outcomes'] if o['requests']),None)
        if request:sequences.append(request['action_sequence'])
        with runtime.clip(record) as clip:
            for seq in sequences:
                env=Environment(clip,runtime.labels[record['filename']],runtime.timing,2000,RHO,rewards=True)
                total=0.;actions=[]
                for a in seq:
                    _,old,_,_,step=env.step(a);actions.append(a)
                    total+=old+(.02-.005)*step['extra_delay_ms']/320
                outcome=finish(env,record,actions)
                assert abs(total-outcome['components']['return'])<1e-8
            # Labels and unreceived cache entries cannot affect model inputs/action.
            env=Environment(clip,[],runtime.timing,2000,rewards=False)
            x=env.observation().copy();a=policy(env)
            env.labels=[('Speech',0.,999.)]
            assert np.array_equal(x,env.observation()) and a==policy(env)
    reference=read(ROOT/'output/controller_v1_1/evaluation/validation/V1-2000/on/result.json')
    actual=evaluate(runtime,partitions()['validation'],model_at(CHECKPOINT))
    for a,b in zip(actual['clips'],reference['clips']):same(a,b)
    write(OUT/'original_validation.json',actual)
    diagnostic_base=evaluate(runtime,diagnostic(),model_at(CHECKPOINT))
    write(OUT/'original_diagnostic.json',diagnostic_base)
    result={'status':'pass','pilot_training_recordings':len(records),'independently_reconstructed_outcomes':count,
        'exact_V3_outcomes_reused':reuse,'max_return_reconstruction_error':maxerror,
        'full_trajectory_telescoping':True,'zero_controller_validation_exact_recordings':137,
        'loss_shift_invariant':True,'illegal_action_gradients_zero':True,'labels_invisible':True,
        'original_checkpoint_epoch':torch.load(CHECKPOINT,map_location='cpu',weights_only=False)['epoch']}
    write(OUT/'correctness.json',result);print('correctness',result,flush=True);return result


if __name__=='__main__':setup();checks(Runtime())
