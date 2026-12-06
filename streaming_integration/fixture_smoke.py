"""Real frozen models on existing development fixture PCM; no physical Nano.

Fresh output required. Packet delivery is simulated, host computation is measured.
This is a software integration check, never an accuracy/latency benchmark.
"""
import argparse
import base64
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from . import ROOT
from .engine import Engine, AudioModels
from .policies import FrozenNetwork, verify_artifact
from .transport import PrerecordedTransport
from .verify_wire import verify
from final_evaluation.core import read, write, sha
from learned_controller_v1.train import Policy as OriginalPolicy
from pcm_usb_probe import fixture_array
from replay_controller_eval import encode_clip
from usb_detect import MODEL, CHECKPOINT, load_detector


class LoggedReplay(PrerecordedTransport):
    def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs);self.rows=[]
    def get(self,deadline_ms):
        p=super().get(deadline_ms)
        if p is not None:
            row={k:v for k,v in p.items() if k!='payload'}
            if 'payload' in p:row['payload_base64']=base64.b64encode(p['payload']).decode()
            self.rows.append(row)
        return p
    def send_read(self,request_id,first,count):
        charged=super().send_read(request_id,first,count)
        self.rows.append({'kind':'read_command','received_ms':self.clock.now(),
                          'wire_bytes':charged,'header':f'READ {request_id} {first} {count}'})
        return charged


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    import tensorflow as tf
    torch.set_num_threads(1)
    name='YzY_7jujh3t4_300.000_310.000.wav'
    partitions=read(ROOT/'output/controller_v1/splits.json')['partitions']
    assert any(r['filename']==name for k in ('train','validation') for r in partitions[k])
    for path in (MODEL,MODEL.with_suffix('.json'),CHECKPOINT):verify_artifact(str(path.relative_to(ROOT)))
    model,mel,_=load_detector(ROOT/'cache/DESED_task',CHECKPOINT);model.requires_grad_(False)
    audio=AudioModels(model,mel);audio.probabilities([torch.zeros(5,128)],-1,None)
    interpreter=tf.lite.Interpreter(model_path=str(MODEL),experimental_preserve_all_tensors=True)
    interpreter.allocate_tensors();config=read(MODEL.with_suffix('.json'))
    timing=read(ROOT/'output/final_evaluation/protocol.json')['timing']
    modes=[('REPORT',2026,True),('forced-REFINE',2026,True),('Fixed-WAIT',2026,True),
           ('V1-2000',2026,True),('V1-2000',2026,False),
           ('Guarded-no-PCM',2026,True),('Uncertainty-REFINE',2026,True)]
    modes += [('V1.3',seed,enabled) for seed in (2026,2027,2028) for enabled in (True,False)]
    modes += [('V6-3',seed,True) for seed in (2026,2027,2028)]
    rows=[]
    for fixture,batch_count in [('short',5),('long',20)]:
        header=ROOT/f'output/hardware_integration/fixtures/{fixture}/pcm_fixture.h'
        verify_artifact(str(header.relative_to(ROOT)))
        content=header.read_text();source_pcm=np.array(fixture_array(content,'fixture_pcm'),dtype=np.int16)
        reference=np.array(fixture_array(content,'expected_output'),dtype=np.int16)
        wav=args.output/f'{fixture}.wav';sf.write(wav,source_pcm,16000,subtype='PCM_16')
        pcm,batches=encode_clip(wav,mel,interpreter)
        np.testing.assert_array_equal(pcm,source_pcm)
        assert len(batches)==batch_count
        actual=np.rint(torch.cat(batches).numpy()/config['output_scale']+config['output_zero_point']).astype(np.int16).ravel()
        error=int(np.max(np.abs(actual-reference)));assert error<=1
        for policy,seed,enabled in modes:
            tag=f'{fixture}-{policy}-{seed}'+('' if enabled else '-refine-off')
            transport=LoggedReplay(pcm,batches,config,timing)
            engine=Engine(transport,audio,config,policy,seed,allow_refine=enabled)
            try:
                result=engine.run()
                assert len(result['frames'])==batch_count*5 and result['pcm_wire_bytes']<=9000
                if not enabled:assert result['pcm_wire_bytes']==0
                if policy=='forced-REFINE':assert len(result['refinements'])==1
                checked=verify(transport.rows,reference,source_pcm)
                parity=0
                if isinstance(engine.policy,FrozenNetwork):
                    original=OriginalPolicy(engine.policy.model)
                    for d in result['decisions']:
                        x=np.array(d['observation61'],np.float32);mask=np.array(d['mask'],bool)
                        assert original(x,mask)==d['selected_action']
                        with torch.inference_mode():q=engine.policy.model(torch.from_numpy(x)).numpy()
                        np.testing.assert_array_equal(q,np.array(d['controller_scores'],np.float32));parity+=1
                rows.append({'fixture':fixture,'policy':policy,'seed':seed,'refine_enabled':enabled,
                             'int8_error':error,'wire_check':checked,'exact_controller_parity_states':parity,
                             'actions':result['actions'],**result['summary']})
                print(tag,'PASS',result['actions'],result['pcm_wire_bytes'],flush=True)
            finally:
                result=engine.trace();result.update(audio_source='simulated fixture packet delivery',physical_hardware_used=False,
                     fixture_sha256=sha(header),clip=name)
                write(args.output/f'{tag}.json',result)
                (args.output/f'{tag}-wire.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in transport.rows))
    write(args.output/'summary.json',{'status':'pass','hardware_used':False,'recordings_accessed':'existing development fixture headers only',
          'timing':'synthetic arrivals; measured host CPU; not calibrated replay or physical measurements',
          'runs':rows,'exact_controller_parity_states':sum(r['exact_controller_parity_states'] for r in rows)})


if __name__=='__main__':main()
