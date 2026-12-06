"""Select a development REFINE example by action coverage; never score accuracy."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import soundfile as sf
import torch

from streaming_integration import ROOT
from streaming_integration.engine import Engine,AudioModels
from streaming_integration.fixture_smoke import LoggedReplay
from streaming_integration.policies import verify_artifact
from streaming_integration.verify_wire import verify
from pcm_usb_probe import fixture_array
from usb_detect import MODEL,CHECKPOINT,load_detector
from .audit import read,write,sha


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    saved=ROOT/'output/controller_v1_3/round1/full/2026/epoch_1_validation.json'
    partitions=read(ROOT/'output/controller_v1/splits.json')['partitions']
    allowed={r['filename'] for r in partitions['validation']}
    candidates=[]
    # Deliberately never inspect metrics/reward/usefulness fields.
    for row in read(saved)['clips']:
        if row['requests']:
            assert row['filename'] in allowed
            frame,first=row['requests'][0]
            candidates.append({'filename':row['filename'],'request_frame':frame,'crop_first':first})
    candidates.sort(key=lambda r:(r['request_frame'],r['filename']))
    selection={'criterion':'Earliest saved legal REFINE frame, then lexicographic filename; validation action coverage only, no accuracy/reward comparison',
               'saved_outcomes_sha256':sha(saved),'candidates':candidates,'chosen':candidates[0],
               'purpose':'separate adaptive-action demonstration, excluded from quantitative accuracy claims',
               'seed':2026,'checkpoint':'output/controller_v1_3/round1/full/2026/best_constrained.pt'}
    write(a.output/'selection.json',selection)
    chosen=candidates[0];blocks=max(5,chosen['request_frame']//5+2)
    if blocks>28:raise ValueError('Chosen example exceeds existing fixture generator')
    wav=ROOT/'data/raw/dcase2019_validation_youtube/wav'/chosen['filename']
    fixture=ROOT/'output/hardware_integration/fixtures/adaptive/pcm_fixture.h'
    if fixture.exists():raise FileExistsError(fixture)
    for path in (MODEL,MODEL.with_suffix('.json'),CHECKPOINT):verify_artifact(str(path.relative_to(ROOT)))
    alternate=ROOT/'output/distill/ds_w0125_window2_block5/student_int8.tflite'
    if alternate.exists():assert sha(alternate)==sha(MODEL),'Generator would select a different model'
    command=[sys.executable,str(ROOT/'scripts/prepare_pcm_probe.py'),'--run','ds_w0125_window2',
             '--blocks',str(blocks),'--output',str(fixture),str(wav)]
    with (a.output/'generation.log').open('x') as f:
        subprocess.run(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True,
                       env={**os.environ,'OMP_NUM_THREADS':'1','TF_NUM_INTRAOP_THREADS':'1','TF_NUM_INTEROP_THREADS':'1'})
    content=fixture.read_text();pcm=np.array(fixture_array(content,'fixture_pcm'),dtype='<i2')
    reference=np.array(fixture_array(content,'expected_output'),dtype=np.int8)
    # Frozen frontend constants must be identical to the existing fixture.
    import re
    old=(ROOT/'output/hardware_integration/fixtures/short/pcm_fixture.h').read_text()
    for name in ('hamming','mel_first','mel_offset','mel_weights'):
        pattern=rf'{name}\[\]\s*=\s*\{{([^}}]+)\}}'
        assert re.search(pattern,content)[1]==re.search(pattern,old)[1],name
    config=read(MODEL.with_suffix('.json'));timing=read(ROOT/'output/final_evaluation/protocol.json')['timing']
    data=(reference.astype(np.float32)-config['output_zero_point'])*config['output_scale']
    batches=[torch.from_numpy(x) for x in data.reshape(-1,5,128)]
    torch.set_num_threads(1);model,mel,_=load_detector(ROOT/'cache/DESED_task',CHECKPOINT);model.requires_grad_(False)
    audio=AudioModels(model,mel);audio.probabilities([torch.zeros(5,128)],-1,None)
    sf.write(a.output/'adaptive.wav',pcm,16000,subtype='PCM_16')
    results=[]
    for mode in ('nominal','recorded-arrivals','refine-off'):
        transport=LoggedReplay(pcm,batches,config,timing)
        if mode=='recorded-arrivals':
            rows=[json.loads(x) for x in (ROOT/'output/physical_runs/short-report.fkpO7Z/wire.jsonl').read_text().splitlines()]
            origin=next(r['received_ms'] for r in rows if r['kind']=='start')
            actual=[r for r in rows if r['kind']=='feature']
            assert len(actual)==blocks
            for synthetic,measured in zip([r for r in transport.events if r['kind']=='feature'],actual):
                for key in ('first','captured','ready_ms'):synthetic[key]=measured[key]
                synthetic['received_ms']=measured['received_ms']-origin
                synthetic['wire_bytes']=measured['wire_bytes']
            transport.events[-1]['received_ms']=next(r['received_ms'] for r in rows if r['kind']=='end')-origin
        engine=Engine(transport,audio,config,'V1.3',2026,allow_refine=mode!='refine-off')
        try:
            result=engine.run()
            wire_check=verify(transport.rows,reference,pcm)
            assert result['pcm_wire_bytes']<=9000
            assert len(result['refinements'])==(0 if mode=='refine-off' else 1),mode
            if mode!='refine-off':
                request=result['refinements'][0];decision=result['decisions'][request['frame']]
                assert decision['selected_action']==2 and decision['mask'][2] and decision['execution_mask'][2]
            results.append({'mode':mode,'actions':result['actions'],'requests':result['refinements'],
                            'first_decision':result['decisions'][0],'wire_check':wire_check})
        finally:
            result=engine.trace();result.update(audio_source='software demonstration rehearsal; simulated packets',clip=chosen['filename'])
            write(a.output/f'{mode}.json',result)
            (a.output/f'{mode}-wire.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in transport.rows))
    write(a.output/'manifest.json',{**selection,'source_wav':str(wav.relative_to(ROOT)),'source_wav_sha256':sha(wav),
          'fixture':str(fixture.relative_to(ROOT)),'fixture_sha256':sha(fixture),'blocks':blocks,'samples':len(pcm),
          'duration_s':len(pcm)/16000,'model_sha256':sha(MODEL),'checkpoint_sha256':verify_artifact(selection['checkpoint']),
          'frozen_DSP_constants_match':True,'generator_command':command,'rehearsals':results,
          'hardware_used':False,'accuracy_scored':False,'fixture_generated_without_model_export':True})
    print('Prepared',chosen['filename'],blocks,'batches; autonomous software REFINE verified, hardware confirmation pending.')


if __name__=='__main__':main()
