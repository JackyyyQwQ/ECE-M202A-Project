"""Immutable split/provenance manifests and versioned frozen-inference caches."""
import csv
import hashlib
import json
import pickle
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from . import ROOT
from .core import SCHEMA
from replay_controller_eval import encode_clip, timings, FIRST, STRIDE, BATCH, PCM_COUNT
from usb_detect import MODEL, CHECKPOINT, load_detector, predict, encode_pcm_features

OUT = ROOT / 'output/controller_v1'
CACHE = ROOT / 'cache/controller_v1'
RAW = ROOT / 'data/raw/dcase2019_validation_youtube'
SEED = 2026
VERSION = 'v1.0'
CONFIG = {'version': VERSION, 'seed': SEED, 'observation': SCHEMA, 'budget': 9000,
          'deadlines_order': [1200, 1000], 'network': [61,128,128,3], 'lr': 1e-4,
          'batch_size': 256, 'loss': 'SmoothL1 beta=1', 'gamma': 1., 'tau': .003,
          'max_epochs': 30, 'patience': 5, 'delay_weight': .02, 'byte_weight': .05,
          'behaviors': ['report','adaptive','guarded','random','refine10','refine50','refine100',
                        'refine0','refine30','refine70','refine90','refine120','refine140'],
          'bootstrap_samples': 2000, 'oracle_clips': 8, 'oracle_frame_stride': 10,
          'smoke_train_clips': 12, 'smoke_validation_clips': 4, 'smoke_epochs': 2,
          'arrival_mode': 'drain ready packets, explicit ordered EOF at last packet',
          'overhead_evaluation': 'fixed validation p95 NN-selection time per frame; legacy unchanged'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def source_id(name, public=False):
    stem = Path(name).stem.rsplit('_', 2)[0]
    return stem if public else stem[1:]


def annotations():
    labels = defaultdict(list)
    with (RAW / 'validation.tsv').open() as f:
        for row in csv.DictReader(f, delimiter='\t'):
            labels[row['filename']]
            if row['event_label']:
                labels[row['filename']].append((row['event_label'],float(row['onset']),float(row['offset'])))
    return dict(labels)


def provenance():
    paths = [MODEL, CHECKPOINT, ROOT/'scripts/distill_cnn.py',
             ROOT/'scripts/pretrained_sed.py', ROOT/'receiver/replay_controller_eval.py',
             ROOT/'receiver/score_usb_traces.py', ROOT/'receiver/usb_detect.py']
    return {'frozen_files': {str(p.relative_to(ROOT)): sha(p) for p in paths},
            'annotation_sha256': sha(RAW/'validation.tsv'), 'timing': timings(ROOT),
            'upstream_commit': subprocess.check_output(['git','-C',str(ROOT/'cache/DESED_task'),'rev-parse','HEAD'],text=True).strip(),
            'repository_commit': subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'DSP': {'rate':16000,'FFT':2048,'hop':256,'mel_bands':128,'db_clamp':[-50,80],
                    'normalization':'existing causal 2 s rolling minmax','window':56,'advance':20,
                    'output_slice':'[0,4:9,0]','stride':1024,'first':4096},
            'generator_version': VERSION}


def setup():
    OUT.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    if not (OUT/'config.json').exists():
        write_json(OUT/'config.json', CONFIG)
    else:
        assert json.loads((OUT/'config.json').read_text()) == CONFIG, 'Frozen config changed'
    p = provenance()
    if (OUT/'provenance.json').exists():
        assert json.loads((OUT/'provenance.json').read_text()) == p
    else:
        write_json(OUT/'provenance.json', p)
    split_path = OUT/'splits.json'
    if split_path.exists():
        return json.loads(split_path.read_text())
    manifest = json.loads((ROOT/'output/preparation/resource_setup/dataset_manifest.json').read_text())
    records = manifest['datasets']['dcase2019_validation_youtube']['files']
    public_path = ROOT/'cache/DCASE2019_task4/dataset/metadata/eval/public.tsv'
    with public_path.open() as f:
        public = {source_id(row['filename'], True) for row in csv.DictReader(f,delimiter='\t')}
    groups = defaultdict(list)
    excluded = []
    for r in records:
        sid = source_id(r['filename'])
        entry = {'filename':r['filename'],'source_id':sid,'sha256':r['sha256']}
        (excluded if sid in public else groups[sid]).append(entry)
    ids = np.array(sorted(groups))
    ids = np.random.default_rng(SEED).permutation(ids)
    ntrain, nval = int(.70*len(ids)), int(.15*len(ids))
    split = {'seed':SEED, 'grouping':'original YouTube video ID',
             'annotation_sha256':p['annotation_sha256'],'public_metadata_sha256':sha(public_path),
             'excluded_public_overlap':excluded,'partitions':{}}
    for name, gids in [('train',ids[:ntrain]),('validation',ids[ntrain:ntrain+nval]),('test',ids[ntrain+nval:])]:
        split['partitions'][name] = sorted([r for gid in gids for r in groups[gid]],key=lambda r:r['filename'])
    write_json(split_path,split)
    return split


class FrozenRuntime:
    def __init__(self):
        import tensorflow as tf
        torch.set_num_threads(1)
        self.model, self.mel, _ = load_detector(ROOT/'cache/DESED_task', CHECKPOINT)
        self.model.requires_grad_(False)
        self.interpreter = tf.lite.Interpreter(model_path=str(MODEL),experimental_preserve_all_tensors=True)
        self.interpreter.allocate_tensors()
        self.labels = annotations()
        self.timing = timings(ROOT)
        self.signature = hashlib.sha256(json.dumps(provenance(),sort_keys=True).encode()).hexdigest()

    def clip(self, record):
        return Clip(self, record)


class Clip:
    """Trusted locally generated pickle cache. No pretrained pickle is read here.

    Prefix keys include received batch count AND the replaced feature frame.
    Single-request cap makes this a complete refinement-history identity.
    """
    def __init__(self, runtime, record):
        self.runtime, self.record = runtime, record
        self.path = CACHE/(record['filename']+'.pkl')
        self.meta = {'signature':runtime.signature,'audio_sha256':record['sha256'],'version':VERSION}
        self.dirty = False
        if self.path.exists():
            with self.path.open('rb') as f:
                data = pickle.load(f)
            assert data['meta'] == self.meta, 'Stale frozen cache'
            self.pcm, arrays = data['pcm'],data['batches']
            self.predictions, self.refinements = data['predictions'],data['refinements']
            self.batches = [torch.from_numpy(b) for b in arrays]
        else:
            path = RAW/'wav'/record['filename']
            assert sha(path)==record['sha256']
            with torch.inference_mode():
                self.pcm, self.batches = encode_clip(path,runtime.mel,runtime.interpreter)
            self.predictions, self.refinements = {}, {}
            self.dirty = True
        assert self.batches

    def teacher(self, frame):
        if frame not in self.refinements:
            first = max(0,FIRST + frame*STRIDE - 2*STRIDE)
            start_frame = (first-FIRST)//STRIDE
            with torch.inference_mode():
                all_features = encode_pcm_features(self.runtime.model,self.runtime.mel,self.pcm[first:first+PCM_COUNT].tobytes())
            self.refinements[frame] = all_features[frame-start_frame].numpy().copy()
            self.dirty = True
        return self.refinements[frame]

    def predict(self, arrived, refined):
        key = (arrived,refined)
        if key not in self.predictions:
            batches = list(self.batches[:arrived])
            if refined >= 0:
                block,index = divmod(refined,BATCH)
                assert block < arrived
                batches[block] = batches[block].clone()
                batches[block][index] = torch.from_numpy(self.teacher(refined))
            with torch.inference_mode():
                self.predictions[key] = predict(self.runtime.model,batches)
            self.dirty = True
        return self.predictions[key]

    def flush(self):
        if self.dirty:
            data = {'meta':self.meta,'pcm':self.pcm,'batches':[b.numpy() for b in self.batches],
                    'predictions':self.predictions,'refinements':self.refinements}
            temp = self.path.with_suffix('.tmp')
            with temp.open('wb') as f:pickle.dump(data,f,protocol=5)
            temp.replace(self.path)
            self.dirty = False

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.flush()
