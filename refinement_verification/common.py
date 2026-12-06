import json
from pathlib import Path
import numpy as np
from learned_controller_v1 import data
from learned_controller_v2.config import partitions, RHO
from controller_overlooked.common import load_gzip, save_gzip, records as diagnostic_records
from controller_overlooked.core import result, oracle, equivalent, train_reference_gain
from learned_controller_v1.evaluate import paired_bootstrap

ROOT=data.ROOT
OUT=ROOT/'output/refinement_verification'
OLD=ROOT/'output/controller_overlooked'
read=lambda p:json.loads(Path(p).read_text())
write=data.write_json
sha=data.sha


def specs():
    return [s for s in read(OLD/'protocol.json')['triggers'] if s['kind'] in ('uncertainty','v6')]


def setup():
    OUT.mkdir(exist_ok=True,parents=True)
    protocol={'deadline_ms':2000,'pcm_cap':9000,'crop_samples':4096,'triggers':specs(),
      'backbone':'original V1 2000-ms REPORT/WAIT; no V1.1 modification',
      'stage1_records':diagnostic_records('train'),
      'headroom_gate':'Oracle improves over the better always-accept/always-reject policy by >=0.001 timely F1 for uncertainty OR mean of all three V6 triggers; oracle mean/p95<=850/1400. Diagnostic only, not a confidence claim.',
      'oracle':'pooled timely-F1 maximization over charged alpha=0/1 at fixed actual retrieval positions; no abstention from retrieval',
      'conditional_stage2':{'training':'unique actual request states from the four frozen triggers on all 639 training recordings',
        'validation':'all 137 validation recordings; fixed triggers and request positions',
        'models':'fixed simple entropy and hysteresis-confidence rules, then one L2 logistic classifier (C=1), no architecture/reward/threshold sweep',
        'targets':'accept versus reject complete count delta; binary sign of marginal pooled timely F1 against frozen full-training V1 counts; exact-neutral targets ignored in classifier fitting',
        'normalization':'all training request states only; constant feature SD ->1',
        'threshold':0.5,'tie':'reject','regularization_C':1.,'max_iter':2000,'seed':2026,
        'features':'347D: compact128, large128, same-received-prefix compact probabilities10, replacement probabilities10, difference10, post-retrieval original controller state61',
        'timing':'compare at request-prefix before draining new arrivals; retain already-computed compact predictions, so no second BiGRU pass is required; measure fresh-pass equivalence/cost and charge measured verification overhead identically to all verification policies',
        'no_future':'no labels, branch outcomes, unreceived features, later states or remaining duration in inputs'},
      'partitions':partitions(),'split_sha256':sha(data.OUT/'splits.json'),
      'frozen_inputs':read(data.OUT/'provenance.json')['frozen_files'],
      'bootstrap_samples':2000,'bootstrap_seed':2026,'new_held_out_evaluation':False}
    p=OUT/'protocol.json'
    if p.exists():assert read(p)==protocol
    else:
        write(p,protocol)
        metadata={}
        for root in [ROOT/'output',ROOT/'cache/controller_v1']:
            for f in root.rglob('*'):
                if f.is_file() and OUT not in f.parents:
                    st=f.stat();metadata[str(f.relative_to(ROOT))]=[st.st_size,st.st_mtime_ns]
        sources=list(ROOT.glob('learned_controller*/*.py'))+list((ROOT/'controller_overlooked').glob('*.py'))
        sources+=list((ROOT/'receiver').rglob('*.py'))+[ROOT/p for p in protocol['frozen_inputs']]
        sources+=list(ROOT.parent.glob('Controller_*.md'))
        write(OUT/'preserved_before.json',{'metadata':metadata,'hashes':{str(p.relative_to(ROOT.parent)):sha(p) for p in set(sources)}})
    return protocol


def strip(value):
    if isinstance(value,dict):return {k:strip(v) for k,v in value.items() if k not in ('clips','request_diagnostics')}
    if isinstance(value,list):return [strip(v) for v in value]
    return value
