"""Live Nano USB or prerecorded WAV packet replay using frozen controllers."""
import argparse
import contextlib
import json
from pathlib import Path

import torch

from . import ROOT
from .engine import Engine, AudioModels
from .policies import POLICIES, verify_artifact
from .transport import SerialTransport, PrerecordedTransport
from final_evaluation.core import read,sha,write
from pcm_usb_probe import open_usb
from usb_detect import MODEL, CHECKPOINT, load_detector
from replay_controller_eval import encode_clip


def main():
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--port');source.add_argument('--wav',type=Path)
    p.add_argument('--policy',choices=POLICIES,default='REPORT')
    p.add_argument('--disable-refine',action='store_true',help='mask REFINE, retaining the same frozen controller')
    p.add_argument('--seed',type=int,choices=[2026,2027,2028],default=2026)
    p.add_argument('--force-frame',type=int,default=0,help='first legal frame at or after this index, diagnostic only')
    p.add_argument('--trace',type=Path,required=True);p.add_argument('--wire-log',type=Path)
    p.add_argument('--clip',help='annotation filename for subsequent scoring');p.add_argument('--timeout',type=float,default=10)
    p.add_argument('--expected-batches',type=int,help='fixture audit after completion only; never an inference input')
    a=p.parse_args()
    if a.trace.exists():p.error('Trace exists; choose a new path to preserve it')
    if a.force_frame<0:p.error('force-frame must be nonnegative')
    if a.wire_log and a.wire_log.exists():p.error('Wire log exists; choose a new path')
    config=read(MODEL.with_suffix('.json'));assert sha(MODEL)==config['model_sha256']
    for path in (MODEL,MODEL.with_suffix('.json'),CHECKPOINT):verify_artifact(str(path.relative_to(ROOT)))
    torch.set_num_threads(1)
    model,mel,_=load_detector(ROOT/'cache/DESED_task',CHECKPOINT);model.requires_grad_(False)
    audio=AudioModels(model,mel)
    # Warm up outside the stream so model startup is not hidden in first-frame latency.
    audio.probabilities([torch.zeros(5,128)],-1,None)
    with contextlib.ExitStack() as stack:
        if a.wav:
            import tensorflow as tf
            interpreter=tf.lite.Interpreter(model_path=str(MODEL),experimental_preserve_all_tensors=True)
            interpreter.allocate_tensors();pcm,batches=encode_clip(a.wav,mel,interpreter)
            if not batches:p.error('WAV has no complete feature batch')
            transport=PrerecordedTransport(pcm,batches,config,read(ROOT/'output/final_evaluation/protocol.json')['timing'])
        else:
            reader=stack.enter_context(open_usb(a.port));log=None
            if a.wire_log:
                a.wire_log.parent.mkdir(parents=True,exist_ok=True);log=stack.enter_context(a.wire_log.open('x'))
            transport=SerialTransport(reader,a.timeout,log)
        engine=Engine(transport,audio,config,a.policy,a.seed,a.force_frame,allow_refine=not a.disable_refine)
        try:
            result=engine.run()
            if a.expected_batches is not None and engine.arrived!=a.expected_batches:
                engine.status='failed';engine.error=f'Expected {a.expected_batches} batches; received {engine.arrived}'
                raise ValueError(engine.error)
        finally:
            result=engine.trace();result['clip']=a.clip or (a.wav.name if a.wav else None)
            result['audio_source']='simulated prerecorded packets' if a.wav else 'physical Nano USB stream'
            if a.wav:result['source_audio_sha256']=sha(a.wav)
            write(a.trace,result)
        print(json.dumps({'status':result['status'],'policy':a.policy,**result['summary']},indent=2))


if __name__=='__main__':main()
