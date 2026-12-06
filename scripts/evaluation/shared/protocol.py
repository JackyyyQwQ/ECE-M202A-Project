"""Freeze validation-selected settings and audit data provenance before test."""
import csv
import datetime
import platform
import subprocess
from pathlib import Path

import numpy as np
import torch

from .core import *


def preservation_manifest():
    paths = []
    for name in ['controller_v1', 'controller_deadline_sweep'] + [f'controller_v{i}' for i in range(2, 7)]:
        paths.extend(p for p in (ROOT / 'output' / name).rglob('*') if p.is_file())
    for i in range(1, 7):
        paths.extend((ROOT / f'learned_controller_v{i}').glob('*.py'))
        paths.append(ROOT.parent / f'Controller_V{i}_Results.md')
    paths.extend((ROOT / 'scripts').glob('*controller*.py'))
    paths.extend((ROOT / 'cache/controller_v1').glob('*.pkl'))
    paths.extend(ROOT / p for p in read(ROOT / 'output/controller_v1/provenance.json')['frozen_files'])
    return {str(p.relative_to(ROOT.parent)): sha(p) for p in sorted(set(paths))}


def check_preservation():
    old = read(OUT / 'preserved_before.json')
    for name, digest in old.items():
        assert sha(ROOT.parent / name) == digest, name
    frozen = read(OUT / 'protocol.json')
    for name, digest in frozen['frozen_inputs'].items():
        assert sha(ROOT / name) == digest, name
    write(OUT / 'preservation_audit.json', {'status': 'pass', 'previous_files_verified': len(old)})


def public_readiness():
    meta = ROOT / 'cache/DCASE2019_task4/dataset/metadata'
    def rows(path):
        with path.open() as f:
            return list(csv.DictReader(f, delimiter='\t'))
    def ids(path, prefix=False):
        return {audio_data.source_id(r['filename'], public=not prefix) for r in rows(path)}
    public = rows(meta / 'eval/public.tsv')
    names = sorted({r['filename'] for r in public})
    public_ids = ids(meta / 'eval/public.tsv')
    split = read(ROOT / 'output/controller_v1/splits.json')
    overlap = {p: sorted(public_ids & {r['source_id'] for r in records})
               for p, records in split['partitions'].items()}
    published = {k: sorted(public_ids & ids(meta / path, prefix=True)) for k, path in
                 [('weak', 'train/weak.tsv'), ('unlabeled', 'train/unlabel_in_domain.tsv')]}
    known = set().union(*(set(v) for v in published.values()))
    affected = [n for n in names if audio_data.source_id(n, public=True) in known]
    project = ROOT.parent.parent
    candidates = [ROOT / 'data/raw/dcase2019_public_eval',
                  project / 'ECE-M202A-feasibility/data/raw/dcase2019_public_eval',
                  project / 'ECE-M202A-Project/data/raw/dcase2019_public_eval',
                  project / 'Audio_Data/dcase2019_public_eval']
    availability = [{'path': str(p), 'exists': p.exists(),
                     'wav_files': len(list((p / 'wav').glob('*.wav'))),
                     'archive_present': (p / 'DESED_public_eval.tar.gz').exists(),
                     'manifest_present': (p / 'manifest.json').exists()} for p in candidates]
    result = {'public_evaluated': False, 'public_audio_opened': False,
              'official_record': 'https://zenodo.org/records/4560759',
              'archive_url': 'https://zenodo.org/records/4560759/files/DESED_public_eval.tar.gz',
              'archive_md5': 'c1bf328257523f7e93244f3c1b160eb4', 'archive_bytes': 889698336,
              'recordings': len(names), 'annotation_rows': len(public), 'source_groups': len(public_ids),
              'metadata_sha256': sha(meta / 'eval/public.tsv'),
              'metadata_commit': subprocess.check_output(['git', '-C', str(meta.parents[1]), 'rev-parse', 'HEAD'], text=True).strip(),
              'controller_partition_overlap': overlap, 'excluded_from_controller_splits': split['excluded_public_overlap'],
              'published_2019_training_source_overlap': published, 'known_overlap_public_files': affected,
              'no_known_2019_overlap_count': len(names) - len(affected), 'availability': availability,
              'provenance_notes': [
                  'Frozen reference detectors were previously evaluated on this public corpus; it is reserved for frozen controller comparisons, not globally unseen project data.',
                  'Published 2019 source lists cannot establish complete exposure history of the 2023 checkpoint or synthetic source recordings.',
                  'The real development corpus historically informed compact-model and project design choices; controller source separation does not undo that exposure.'],
              'blockers': [
                  'No complete public WAV corpus/verified archive is present in the inspected project locations.',
                  'A separate public data adapter is required: current frozen runtime hard-codes the real validation audio root and annotation loader.',
                  'Archive MD5, extracted file SHA-256, audio-format/coverage integrity and annotation identity must be verified before replay.',
                  'Public controller results must include all 692 clips and a predeclared 688-clip no-known-2019-source-overlap sensitivity view; neither certifies unseen pretrained-model exposure.'],
              'future_public_protocol': {'primary_population': 'all 692 official recordings',
                  'sensitivity_population': 'exclude four published-2019-training-overlap source clips',
                  'selection': 'same frozen internal-test protocol checkpoints and thresholds, no public calibration',
                  'authorization': 'readiness inspection only in this task; no download or public evaluation'}}
    assert all(not v for v in overlap.values())
    write(OUT / 'public_readiness.json', result)
    return result


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    specs = policy_specs()
    if not (OUT / 'preserved_before.json').exists():
        write(OUT / 'preserved_before.json', preservation_manifest())
    planned = {'primary_learned_candidate': 'V6-3, original 25% validation retrieval operating point, all seeds',
               'primary_contrast': 'mean of three V6-3 seed pooled timely F1 values minus REFINE-disabled frozen V1 backbone',
               'seed_reporting': 'all 2026/2027/2028 separately and equal-weight mean; no ensemble or favorable-seed selection',
               'policies': specs, 'deadline_ms': 2000, 'per_recording_pcm_wire_cap': 9000,
               'latency_reference_limits_ms': {'mean': 850, 'p95': 1400},
               'timing': read(ROOT / 'output/controller_v1/provenance.json')['timing'],
               'mechanics': 'unchanged V1 hardware-calibrated environment with arrival draining, exact frozen policies',
               'fixed_wait': 'unchanged lookahead-one-batch baseline; terminal flush at observed EOF',
               'uncertainty': 'min absolute signed hysteresis margin < 0.15 if legal; otherwise frozen V1 REPORT/WAIT backbone',
               'test_partition': 'existing 138 recordings, exact source-group split manifest; no resplitting',
               'prior_test_exposure': 'V1 and deadline sweep already reported this internal partition; not a globally untouched benchmark',
               'threshold_policy': 'no calibration, fitting, checkpoint selection or configuration change from test outcomes',
               'primary_metrics': 'pooled timely and ordinary boundary F1 using unchanged 200 ms onset / max(200 ms,20% duration) offset collar',
               'event_metric': 'supplementary offline event micro/macro F1: clip references to replay coverage, pair onset/offset transitions, close active predictions at coverage end only for event scoring; optimal class-wise matching with both collars',
               'latency': 'all frame finalization time minus frame end; mean/p95, >2000 ms late frames and deadline-lost boundary TPs separately',
               'communication': 'exact compact int8 payload (128 bytes/frame) + modeled FEAT ASCII headers + PCM STREAM/END markers + exact existing bidirectional PCM framing; exclude USB link-layer overhead, startup debug/model banners and offline input WAV upload',
               'feature_header_estimate': 'ready_ms=round(first_arrival-6+b*320), captured=min(audio_samples,ready_ms*16); used only for byte-length accounting, no timing or model change',
               'useful_request': 'strict positive change in pooled test timely F1 versus removing that request while keeping other recordings fixed; compare same-controller REFINE-disabled recording; also frozen training-reference label',
               'refine_disabled': 'same models/thresholds, acquisition masked; V1 explicitly masked; no retraining',
               'overhead': 'measure observation plus policy selection; freeze validation p95 before test and charge it in separate sensitivity replays; exclude audio-model inference already charged by hardware timings',
               'bootstrap': {'samples': 2000, 'seed': 2026, 'unit': 'source-video group', 'confidence': .95,
                             'paired': True, 'seed_mean': 'average per-seed pooled F1 in each common group resample, do not replicate recordings as independent',
                             'metrics': ['timely F1', 'ordinary F1', 'event micro F1', 'mean/p95 frame delay', 'PCM bytes/recording', 'total modeled wire bytes/recording'],
                             'secondary_multiplicity': 'unadjusted descriptive intervals; only declared V6-3 mean versus backbone contrast is primary'},
               'public': 'metadata/provenance/readiness only, no public inference or download',
               'new_training': False}
    path = OUT / 'planned_protocol.json'
    if path.exists():
        assert read(path) == planned
    else:
        write(path, planned)
    return planned


def preflight_and_freeze():
    if (OUT / 'protocol.json').exists():
        check_preservation()
        return read(OUT / 'protocol.json')
    planned = prepare()
    public_readiness()
    records = read(ROOT / 'output/controller_v1/splits.json')['partitions']['validation']
    runtime = IsolatedRuntime()
    overhead, equivalence = {}, {}
    import sed_eval
    event_checks = 0
    for spec in planned['policies']:
        actual = run_policy(runtime, records, spec, 'validation_preflight')
        overhead[spec['id']] = actual['summary']['controller_p95_ms']
        for row in actual['clips']:
            event, predicted, reference = event_counts(row['events'], runtime.labels[row['filename']], row['coverage_samples'])
            metric = sed_eval.sound_event.EventBasedMetrics(list(CLASSES), t_collar=.2, percentage_of_length=.2)
            def entries(values):
                return [dict(event_label=a, event_onset=b, event_offset=c) for a, b, c in values]
            metric.evaluate(reference_event_list=entries(reference), estimated_event_list=entries(predicted))
            # sed_eval's overall error-rate FP/FN subtract substitutions;
            # F1 uses class-wise counts (or Nsys/Nref), with no subtraction.
            assert [event[k] for k in ('tp', 'fp', 'fn')] == [
                sum(c[k] for c in metric.class_wise.values()) for k in ('Ntp', 'Nfp', 'Nfn')]
            event_checks += 1
        ref = None
        if spec['kind'] == 'v5':
            ref = ROOT / f'output/controller_v5/accuracy/{spec["seed"]}/constrained_direct.json'
        if spec['kind'] == 'v6':
            ref = ROOT / f'output/controller_v6/V6-3/{spec["seed"]}/validation_0.25.json'
        if ref is not None:
            old = read(ref)
            for a, b in zip(actual['clips'], old['clips']):
                for key in ('filename', 'events', 'requests', 'action_sequence', 'finalization_ms', 'delays_ms', 'pcm_bytes'):
                    assert json.dumps(a[key], sort_keys=True) == json.dumps(b[key], sort_keys=True), (spec['id'], a['filename'], key)
            equivalence[spec['id']] = {'source': str(ref.relative_to(ROOT)), 'sha256': sha(ref), 'exact_full_trace_match': True}
    inputs = [ROOT / 'output/controller_v1/splits.json', ROOT / 'output/controller_v1/provenance.json',
              CHECKPOINT, ROOT / 'output/controller_v2/ablations/input190/scaler.npz',
              ROOT / 'output/controller_v6/scalers/temporal.npz', ROOT / 'output/controller_v6/label_reference.json']
    inputs.extend(ROOT / s['checkpoint'] for s in planned['policies'] if 'checkpoint' in s)
    inputs.extend((ROOT / 'final_evaluation').glob('*.py'))
    frozen = {**planned, 'frozen_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'validation_overhead_p95_ms': overhead, 'validation_replay_equivalence': equivalence,
              'event_metric_sed_eval_checks': event_checks,
              'frozen_inputs': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(inputs))},
              'environment': {'python': platform.python_version(), 'platform': platform.platform(),
                              'torch': torch.__version__, 'numpy': np.__version__}}
    write(OUT / 'protocol.json', frozen)
    (OUT / 'protocol.sha256').write_text(sha(OUT / 'protocol.json') + '\n')
    check_preservation()
    print('FINAL PROTOCOL FROZEN BEFORE INTERNAL TEST ACCESS', frozen['frozen_at_utc'], flush=True)
    return frozen
