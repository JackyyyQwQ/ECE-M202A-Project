"""Real frozen CNN/BiGRU/controller execution on the existing hardware fixture audio."""
import tensorflow as tf
import torch

from . import ROOT,OUT
from .engine import Engine,AudioModels
from .transport import PrerecordedTransport
from final_evaluation.core import read,write,sha
from replay_controller_eval import encode_clip
from usb_detect import MODEL,CHECKPOINT,load_detector


def main():
    path=ROOT/'data/raw/dcase2019_validation_youtube/wav/YzY_7jujh3t4_300.000_310.000.wav'
    torch.set_num_threads(1);model,mel,_=load_detector(ROOT/'cache/DESED_task',CHECKPOINT);model.requires_grad_(False)
    interpreter=tf.lite.Interpreter(model_path=str(MODEL),experimental_preserve_all_tensors=True);interpreter.allocate_tensors()
    pcm,batches=encode_clip(path,mel,interpreter);config=read(MODEL.with_suffix('.json'))
    timing=read(ROOT/'output/final_evaluation/protocol.json')['timing'];audio=AudioModels(model,mel)
    audio.probabilities([torch.zeros(5,128)],-1,None)
    rows=[]
    for policy,seed in [('REPORT',2026),('Fixed-WAIT',2026),('V1-2000',2026),('forced-REFINE',2026)]+[('V6-3',s) for s in (2026,2027,2028)]:
        transport=PrerecordedTransport(pcm,batches,config,timing)
        engine=Engine(transport,audio,config,policy,seed)
        result=engine.run();result['clip']=path.name
        assert result['status']=='pass' and len(result['frames'])==len(batches)*5
        assert result['pcm_wire_bytes']<=9000
        write(OUT/'real_smoke'/f'{policy}-{seed}.json',result)
        rows.append({'policy':policy,'seed':seed,**result['summary']})
        print(policy,seed,'pass',result['summary'],flush=True)
    write(OUT/'real_model_smoke.json',{'status':'pass','source':str(path),'sha256':sha(path),'runs':rows,
            'physical_hardware_used':False,'timing':'simulated arrivals with measured host computation; not hardware performance'})


if __name__=='__main__':main()
