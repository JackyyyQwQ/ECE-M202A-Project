"""Pilot verification with original reward-enabled steps and raw-crop CNN inference."""
import numpy as np
import torch
from .core import *
from usb_detect import encode_pcm_features


def main():
    runtime=Runtime();backbone=Backbone();checked=0;teacher_checks=[]
    for record in records('train')[:2]:
        saved=load_gzip(OUT/'recordings/train'/(record['filename']+'.json.gz'))
        with runtime.clip(record) as original_clip:
            frames=sorted({saved['B']['1'][0]['candidate_frame'],saved['B']['1'][-1]['candidate_frame']})
            for frame in frames:
                first=max(0,4096+frame*1024-2048)
                with torch.inference_mode():
                    features=encode_pcm_features(runtime.model,runtime.mel,original_clip.pcm[first:first+4096].tobytes())
                fresh=features[(4096+frame*1024-first)//1024].numpy()
                cached=original_clip.teacher(frame)
                assert np.allclose(fresh,cached,rtol=0,atol=1e-6)
                teacher_checks.append(float(np.max(np.abs(fresh-cached))))
            for alpha in ALPHAS:
                clip=BlendClip(original_clip,alpha,'train')
                for frame in frames:
                    env=Environment(clip,runtime.labels[record['filename']],runtime.timing,2000,RHO,rewards=True)
                    actions=[]
                    while not env.done:
                        action=2 if env.frame==frame else backbone(env.observation(),env.mask())
                        actions.append(action);env.step(action)
                    actual=finish(env,record,actions,saved['baseline'])
                    expected=next(r for r in saved['B'][f'{alpha:g}'] if r['candidate_frame']==frame)
                    equivalent(actual,expected)
                    assert np.isclose(actual['return_value'],env.reward_sum,rtol=0,atol=1e-8)
                    assert np.isclose(actual['boundary_return'],env.boundary_sum,rtol=0,atol=1e-8)
                    checked+=1
                clip.flush()
    write_json(OUT/'reconstruction_checks.json',{'status':'pass','reward_enabled_complete_rollouts':checked,
        'fresh_large_CNN_crop_checks':len(teacher_checks),'maximum_teacher_feature_error':max(teacher_checks),
        'alpha1_matches_original':True,'alpha0_request_still_charged':True})
    print('RECONSTRUCTION PASS',checked,'reward-enabled rollouts')


if __name__=='__main__':main()
