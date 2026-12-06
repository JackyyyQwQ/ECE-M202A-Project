"""Load-only design-freeze verification. No datasets, replay, training or hardware I/O."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'receiver')]
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '1')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '1')
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'output/final_design_freeze/matplotlib'))


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--manifest', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists; use a new filename to preserve prior checks.')
    report = {'scope': 'model loading and artificial tensor forward passes only',
              'training': False, 'recording_replay': False, 'dataset_access': False,
              'physical_hardware_used': False, 'checks': {}, 'errors': {}}
    def check(name, fn):
        try:
            report['checks'][name] = fn()
            print(name, 'PASS', flush=True)
        except Exception as exc:
            report['errors'][name] = repr(exc)
            print(name, 'FAIL', repr(exc), flush=True)
    if args.manifest:
        def manifest_check():
            manifest = json.loads(args.manifest.read_text())
            for a in manifest['artifacts']:
                p = ROOT / a['path']
                assert p.exists() and sha(p) == a['sha256'], str(p)
            return {'verified_artifacts': len(manifest['artifacts'])}
        check('manifest_hashes', manifest_check)
    import numpy as np
    import torch
    import tensorflow as tf
    torch.set_num_threads(1)
    report['environment'] = {'python': sys.version, 'platform': platform.platform(),
        'machine': platform.machine(), 'executable': sys.executable,
        'packages': {n: importlib.metadata.version(n) for n in
                     ['torch','torchaudio','tensorflow','numpy','scipy','soundfile','librosa',
                      'pandas','matplotlib','sed_eval']}}
    from learned_controller_v1.train import load_policy
    from learned_controller_v1_3.common import Policy
    from final_evaluation.core import make_policy
    for seed in (2026,2027,2028):
        def controller(seed=seed):
            folder = ROOT / f'output/controller_v1_3/round1/full/{seed}'
            path = folder / 'best_constrained.pt'
            policy, saved = load_policy(path)
            assert saved['epoch'] == 1 and saved['seed'] == seed
            assert saved['config']['pilot'] is False
            assert saved['config']['training_recordings'] == 639
            for alias in ['epoch_1.pt', 'best_unconstrained.pt']:
                _, other = load_policy(folder / alias)
                assert all(torch.equal(v, other['online'][k]) for k,v in saved['online'].items())
            x = np.zeros(61, np.float32)
            x[51] = 1.0; x[56] = 1.0
            for mask in ([1,0,0],[1,1,0],[1,0,1],[1,1,1]):
                m = np.array(mask, dtype=bool)
                assert m[policy(x,m)]
            with torch.inference_mode():
                q = policy.model(torch.from_numpy(x))
            assert q.shape == (3,) and torch.isfinite(q).all()
            return {'path': str(path.relative_to(ROOT)), 'sha256': sha(path),
                    'epoch': saved['epoch'], 'seed': seed, 'parameters': sum(p.numel() for p in policy.model.parameters()),
                    'aliases_identical_weights': True, 'synthetic_scores': q.tolist(),
                    'saved_validation': saved['validation']}
        check(f'V1.3-R1-{seed}', controller)
    def original():
        path = ROOT / 'output/controller_deadline_sweep/2000/training/best.pt'
        policy, saved = load_policy(path)
        assert saved['epoch'] == 2
        with torch.inference_mode():
            q = policy.model(torch.zeros(61))
        assert torch.isfinite(q).all()
        return {'path': str(path.relative_to(ROOT)), 'epoch': 2, 'sha256': sha(path)}
    check('original_V1', original)
    protocol = json.loads((ROOT / 'output/final_evaluation/protocol.json').read_text())
    def old_freeze():
        for p,h in protocol['frozen_inputs'].items():
            assert sha(ROOT/p) == h, p
        assert sha(ROOT/'output/final_evaluation/protocol.json') == (ROOT/'output/final_evaluation/protocol.sha256').read_text().strip()
        return {'frozen_inputs_unchanged': len(protocol['frozen_inputs'])}
    check('historical_final_protocol', old_freeze)
    for spec in protocol['policies']:
        if spec['kind'] not in ('v5','v6'): continue
        def comparator(spec=spec):
            policy = make_policy(spec)
            n = 341 if spec['kind']=='v6' else 190
            with torch.inference_mode():
                value = policy.model(torch.zeros(n))
            assert value.numel()==1 and torch.isfinite(value).all()
            return {'checkpoint': spec['checkpoint'], 'threshold': spec['threshold'], 'inputs': n}
        check(spec['id'], comparator)
    for name in ['output/controller_v2/ablations/input190/scaler.npz', 'output/controller_v6/scalers/temporal.npz']:
        def scaler(name=name):
            with np.load(ROOT/name, allow_pickle=False) as z:
                arrays={k: z[k] for k in z.files}
            assert all(np.isfinite(v).all() for v in arrays.values())
            assert (arrays['std'] > 0).all()
            return {k: list(v.shape) for k,v in arrays.items()}
        check(name, scaler)
    def audio():
        from scripts.pretrained_sed import CHECKPOINT, load_detector, normalized_mel
        from scripts.distill_cnn import Student
        from usb_detect import predict, encode_pcm_features
        model,mel,config = load_detector(ROOT/'cache/DESED_task', CHECKPOINT)
        model.requires_grad_(False)
        compact=Student(.125)
        compact.load_state_dict(torch.load(ROOT/'models/distill/ds_w0125_window2/student.pt',map_location='cpu',weights_only=True))
        compact.eval()
        with torch.inference_mode():
            small=compact(torch.zeros(1,1,56,128))
            pcm=(np.sin(np.arange(4096)*.03)*1000).astype('<i2').tobytes()
            replacement=encode_pcm_features(model,mel,pcm)
            probabilities=predict(model,[torch.zeros(5,128)])
        assert small.shape == (1,14,128) and replacement.shape == (4,128)
        assert probabilities.shape == (5,10)
        assert torch.isfinite(small).all() and torch.isfinite(replacement).all() and np.isfinite(probabilities).all()
        return {'compact_shape':list(small.shape),'replacement_shape':list(replacement.shape),
            'head_shape':list(probabilities.shape),'compact_parameters':sum(p.numel() for p in compact.parameters()),
            'DCASE_parameters':sum(p.numel() for p in model.parameters()),'DCASE_config':config,
            'upstream_commit':subprocess.check_output(['git','-C',str(ROOT/'cache/DESED_task'),'rev-parse','HEAD'],text=True).strip()}
    check('compact_float_large_CNN_BiGRU', audio)
    def tflite():
        path=ROOT/'models/distill/ds_w0125_window2/student_int8_block5.tflite'
        config=json.loads(path.with_suffix('.json').read_text())
        assert sha(path) == config['model_sha256']
        interpreter=tf.lite.Interpreter(model_path=str(path),experimental_preserve_all_tensors=True)
        interpreter.allocate_tensors(); i=interpreter.get_input_details()[0]; o=interpreter.get_output_details()[0]
        interpreter.set_tensor(i['index'],np.zeros(i['shape'],np.int8));interpreter.invoke()
        value=interpreter.get_tensor(o['index'])
        assert tuple(i['shape'])==(1,56,128,1) and value.shape==(1,14,1,128)
        assert o['quantization']==(config['output_scale'],config['output_zero_point'])
        header=(ROOT/'firmware/tflm_probe/src/model_ds_w0125_window2_block5.h').read_text()
        data=header[header.index('{')+1:header.index('}')]
        blob=bytes(int(h,16) for h in re.findall(r'0x([0-9a-fA-F]{2})',data))
        assert blob==path.read_bytes(), 'Firmware model array differs from desktop export'
        return {'bytes':path.stat().st_size,'input_shape':i['shape'].tolist(),'output_shape':o['shape'].tolist(),
            'input_quantization':list(i['quantization']),'output_quantization':list(o['quantization']),
            'firmware_array_exact':True,'retained_slice':'[0,4:9,0,:]'}
    check('int8_and_firmware_array', tflite)
    report['status']='pass' if not report['errors'] else 'failed'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,default=lambda x: x.item() if isinstance(x,np.generic) else str(x))+'\n')
    print('Saved',args.output,report['status'],flush=True)
    if report['errors']:raise SystemExit(1)


if __name__=='__main__': main()
