"""Dataset-only adapter to the sealed final evaluation. No fitting or selection."""
import argparse
import csv
import datetime
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from . import ROOT, OUT, DATA
from final_evaluation import core
from learned_controller_v1 import data as original
from final_evaluation.protocol import preservation_manifest

read, write, sha = core.read, core.write, core.sha


def seal():
    source = ROOT / 'output/final_evaluation/protocol.json'
    protocol = read(source)
    assert sha(source) == (source.parent / 'protocol.sha256').read_text().strip()
    for p, h in protocol['frozen_inputs'].items():
        assert sha(ROOT / p) == h, p
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / 'protocol.json'
    value = {'internal_protocol_sha256': sha(source), 'frozen': protocol,
             'populations': {'primary': 692, 'overlap_excluded': 688},
             'excluded_files': read(source.parent / 'public_readiness.json')['known_overlap_public_files'],
             'models_thresholds_overhead_selection': 'identical to sealed internal evaluation',
             'tuning': False}
    if p.exists(): assert read(p) == value
    else: write(p, value)
    if not (OUT / 'preserved_before.json').exists():
        old = preservation_manifest()
        for directory in (ROOT / 'output/final_evaluation', ROOT / 'final_evaluation', ROOT / 'firmware', ROOT / 'receiver'):
            for f in directory.rglob('*'):
                if f.is_file() and '__pycache__' not in f.parts:
                    old[str(f.relative_to(ROOT.parent))] = sha(f)
        f = ROOT.parent / 'Controller_Final_Evaluation.md';old[str(f.relative_to(ROOT.parent))] = sha(f)
        write(OUT / 'preserved_before.json', old)
    return value


def annotations(path):
    result = defaultdict(list)
    with path.open() as f:
        for row in csv.DictReader(f, delimiter='\t'):
            result.setdefault(row['filename'],[])
            if not row['event_label']:
                assert not row['onset'] and not row['offset']
                continue
            label, onset, offset = row['event_label'], float(row['onset']), float(row['offset'])
            assert label in core.CLASSES and np.isfinite([onset, offset]).all() and 0 <= onset < offset
            result[row['filename']].append((label, onset, offset))
    return dict(result)


def verify():
    protocol = seal()
    from scripts.fetch_public_eval import MD5, SIZE, URL
    archive = DATA / 'DESED_public_eval.tar.gz'
    required = [archive, DATA / 'manifest.json', DATA / 'public.tsv']
    if any(not p.exists() for p in required):
        write(OUT / 'resource_status.json', {'status': 'blocked', 'missing': [str(p) for p in required if not p.exists()],
              'reason': 'Downloader failed DNS lookup for zenodo.org; no public audio evaluated.'})
        raise FileNotFoundError('Public archive/manifest/annotations missing. See download.log and resource_status.json.')
    assert archive.stat().st_size == SIZE
    with archive.open('rb') as f: assert hashlib.file_digest(f, 'md5').hexdigest() == MD5
    manifest = read(DATA / 'manifest.json');labels = annotations(DATA / 'public.tsv')
    assert manifest['record']==4560759 and manifest['source']==URL
    assert manifest['archive_bytes']==SIZE and manifest['archive_md5']==MD5
    official_path = ROOT / 'cache/DCASE2019_task4/dataset/metadata/eval/public.tsv'
    official = annotations(official_path)
    readiness=read(ROOT/'output/final_evaluation/public_readiness.json')
    assert sha(official_path)==readiness['metadata_sha256']
    assert labels.keys() == official.keys()
    for name in labels: assert sorted(labels[name]) == sorted(official[name])
    assert len(manifest['files']) == len(labels) == 692
    assert {p['filename'] for p in manifest['files']}==set(labels)
    assert set(labels) == {p.name for p in (DATA / 'wav').glob('*.wav')}
    records, details = [], []
    for item in manifest['files']:
        name = item['filename'];path = DATA / 'wav' / name
        assert path.stat().st_size==item['bytes']
        assert sha(path) == item['sha256']
        audio, rate = sf.read(path, always_2d=True, dtype='float32')
        assert len(audio) and np.isfinite(audio).all()
        duration = len(audio) / rate
        excess = max((off-duration for _, _, off in labels[name]), default=0)
        # Retain annotations exactly; report rounded-duration discrepancies.
        assert excess < .05, (name, duration, excess)
        records.append({'filename': name, 'source_id': original.source_id(name, public=True), 'sha256': item['sha256']})
        details.append({'filename': name, 'samples': len(audio), 'rate': rate, 'channels': audio.shape[1],
                        'duration_s': duration, 'annotation_excess_s': max(0., excess)})
    records.sort(key=lambda r: r['filename'])
    ids = {r['source_id'] for r in records}
    split = read(ROOT / 'output/controller_v1/splits.json')['partitions']
    assert all(ids.isdisjoint({r['source_id'] for r in rows}) for rows in split.values())
    excluded = set(protocol['excluded_files']);assert len(excluded) == 4 and excluded <= labels.keys()
    write(OUT / 'dataset_verified.json', {'status': 'pass', 'archive_md5': MD5, 'archive_bytes': SIZE,
          'archive_sha256': sha(archive), 'annotation_sha256': sha(DATA/'public.tsv'),
          'official_metadata_sha256': sha(official_path), 'records': records, 'audio': details,
          'source_groups': len(ids), 'excluded_files': sorted(excluded), 'sensitivity_count': 688})
    write(OUT / 'resource_status.json', {'status': 'ready', 'recordings': 692})
    return records, labels


class Runtime(original.FrozenRuntime):
    def __init__(self, labels, raw=DATA, cache=OUT/'cache'):
        super().__init__()
        self.labels = labels;self.raw = Path(raw);self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.signature = hashlib.sha256((self.signature + str(self.raw.resolve())).encode()).hexdigest()

    def clip(self, record):
        # Only redirect data locations while constructing the existing cache.
        raw, cache = original.RAW, original.CACHE
        try:
            original.RAW, original.CACHE = self.raw, self.cache
            return original.Clip(self, record)
        finally:
            original.RAW, original.CACHE = raw, cache


def preserve():
    for p, digest in read(OUT/'preserved_before.json').items():
        assert sha(ROOT.parent / p) == digest, p
    write(OUT/'preservation_audit.json', {'status': 'pass', 'files': len(read(OUT/'preserved_before.json'))})


def evaluate():
    records, labels = verify();protocol = read(OUT/'protocol.json')['frozen']
    if not (OUT/'public_access.json').exists():
        write(OUT/'public_access.json',{'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'protocol_sha256':sha(OUT/'protocol.json'),'records':records})
    runtime = Runtime(labels)
    # The final scorer, trace builder and rollouts are reused unchanged.
    old_out = core.OUT
    try:
        core.OUT = OUT
        coverage = []
        for spec in protocol['policies']:
            for enabled, charge in [(True, 0.), (True, protocol['validation_overhead_p95_ms'][spec['id']])] + (
                [(False, 0.)] if spec['kind'] in ('v1','v5','v6','uncertainty') else []):
                result = core.run_policy(runtime, records, spec, 'public692', enabled, charge)
                if spec['id'] == 'REPORT' and not charge:
                    for row in result['clips']:
                        coverage.append({'filename': row['filename'], 'coverage_samples': row['coverage_samples'],
                                         'frames': len(row['delays_ms'])})
        write(OUT/'coverage.json', coverage)
    finally:
        core.OUT = old_out
    write(OUT/'replays_complete.json', {'status':'pass', 'recordings':692})
    preserve()


def analyze():
    # Reuse every final-analysis definition with population-specific paths.
    # Sensitivity subsets are filtered traces; no new policy execution/selection.
    from final_evaluation import analyze as statistics
    protocol = read(OUT/'protocol.json');excluded=set(protocol['excluded_files'])
    for population in ('all692','overlap_excluded688'):
        dest=OUT/population;dest.mkdir(exist_ok=True)
        write(dest/'protocol.json',protocol['frozen'])
        write(dest/'replays_complete.json',{'status':'pass'})
        for spec in protocol['frozen']['policies']:
            for path in (OUT/'public692'/spec['id']).glob('*/result.json'):
                result=read(path)
                result['clips']=[r for r in result['clips'] if population=='all692' or r['filename'] not in excluded]
                assert len(result['clips'])==(692 if population=='all692' else 688)
                result['summary']=core.summarize(result['clips'])
                write(dest/'test'/spec['id']/path.parent.name/'result.json',result)
        old=statistics.OUT
        try: statistics.OUT=dest;statistics.main()
        finally: statistics.OUT=old


def smoke():
    """Validate the adapter on existing validation data, never substitute for public."""
    seal()
    records=read(ROOT/'output/controller_v1/splits.json')['partitions']['validation'][:2]
    runtime=Runtime(original.annotations(), original.RAW, OUT/'adapter_smoke_cache')
    checked=0
    for spec in read(OUT/'protocol.json')['frozen']['policies']:
        saved=read(ROOT/'output/final_evaluation/validation_preflight'/spec['id']/'nominal/result.json')
        by_name={r['filename']:r for r in saved['clips']}
        for record in records:
            actual=core.replay_one(runtime,record,core.make_policy(spec))
            old=by_name[record['filename']]
            for key in ('events','requests','action_sequence','finalization_ms','pcm_bytes'):
                assert json.dumps(actual[key])==json.dumps(old[key]),(spec['id'],key)
            checked+=1
    write(OUT/'adapter_smoke.json',{'status':'pass','validation_recording_policy_checks':checked,
                                  'public_evaluated':False})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['seal','verify','smoke','evaluate','analyze','audit','report','all'],default='all')
    stage=parser.parse_args().stage
    if stage=='seal':seal()
    elif stage=='verify':verify()
    elif stage=='smoke':smoke()
    elif stage=='analyze':analyze()
    elif stage=='audit':
        from .audit import main
        main()
    elif stage=='report':
        from .report import main
        main()
    else:
        evaluate()
        if stage=='all':
            analyze()
            from .audit import main as audit
            from .report import main as report
            audit();report()


if __name__=='__main__':main()
