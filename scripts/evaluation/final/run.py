"""Sealed development preflight, internal evaluation, and public evaluation."""
import argparse
import contextlib
import datetime
import json
from pathlib import Path

from .core import *
from .protocol import frozen, preflight_and_seal, now


def access_start(population, protocol, **extra):
    path = OUT / population / 'access.json'
    digest = sha(OUT/'protocol.json')
    if path.exists():
        assert read(path)['protocol_sha256'] == digest
    else:
        write(path, {'started_utc':now(), 'protocol_sha256':digest,
                     'preflight_completed_utc':read(OUT/'preflight.json')['completed_utc'], **extra})
    assert protocol['frozen_at_utc'] < read(path)['started_utc']


def internal():
    protocol = frozen()
    access_start('internal', protocol, description='existing 138-recording internal-test partition')
    records = read(ROOT/'output/controller_v1/splits.json')['partitions']['test']
    assert len(records) == 138
    for r in records:
        assert sha(data.RAW/'wav'/r['filename']) == r['sha256']
    assert sha(data.RAW/'validation.tsv') == read(ROOT/'output/controller_v1/splits.json')['annotation_sha256']
    write(OUT/'internal/dataset_verified.json', {'status':'pass','records':records,'audio_hashes_verified':True})
    runtime = Runtime(records, OUT/'internal/cache')
    assert runtime.timing == protocol['timing']
    reused = {}
    for spec in protocol['policies']:
        for mode, allow, charge in modes(spec, protocol):
            if spec['kind'] != 'v13':
                source = ROOT/'output/final_evaluation/test'/spec['id']/mode/'result.json'
                # Frozen original protocol and development parity precede reuse.
                result = read(source)
                assert result['policy'] == spec and result['allow_refine'] == allow
                assert result['charged_controller_ms'] == charge
                assert [r['filename'] for r in result['clips']] == [r['filename'] for r in records]
                assert legacy.summarize(result['clips']) == result['summary']
                reused[f'{spec["id"]}/{mode}'] = {'path':str(source.relative_to(ROOT)),'sha256':sha(source)}
                write(OUT/'internal/replays'/spec['id']/mode/'result.json', result)
            else:
                run_policy(runtime, records, spec, 'internal', mode, allow, charge)
    write(OUT/'internal/legacy_reuse.json',reused)
    write(OUT/'internal/replays_complete.json', {'status':'pass','recordings':138,'configurations':39,
          'new_v13_recording_policy_rollouts':138*9,'legacy_recording_policy_rollouts_reused':138*30})


def verify_public():
    protocol = frozen()
    from public_controller_evaluation import run as public
    from public_controller_evaluation import DATA
    missing = [str(DATA/n) for n in ['DESED_public_eval.tar.gz','manifest.json','public.tsv'] if not (DATA/n).exists()]
    if missing:
        write(OUT/'public/resource_status.json',{'status':'blocked','missing':missing,
              'reason':'Required official resources absent. See the separately saved downloader log.',
              'public_audio_evaluated':False})
        raise FileNotFoundError('Public resources missing; run the existing scripts/fetch_public_eval.py from normal Terminal.')
    access_start('public', protocol, description='official 692 recordings; integrity verification before inference')
    previous_out, previous_seal = public.OUT, public.seal
    try:
        public.OUT = OUT/'public'
        public.seal = lambda: {'frozen':protocol,'excluded_files':protocol['public']['excluded_files']}
        records, labels = public.verify()
    finally:
        public.OUT, public.seal = previous_out, previous_seal
    assert len(records)==692 and len({r['source_id'] for r in records})==677
    return records, labels


def public():
    protocol = frozen()
    records, labels = verify_public()
    from public_controller_evaluation import DATA
    runtime = Runtime(records, OUT/'public/cache', raw=DATA, labels=labels)
    assert runtime.timing == protocol['timing']
    for spec in protocol['policies']:
        for mode, allow, charge in modes(spec, protocol):
            run_policy(runtime, records, spec, 'public', mode, allow, charge)
    write(OUT/'public/replays_complete.json', {'status':'pass','recordings':692,'configurations':39})


def preserve():
    before = read(OUT/'preserved_before.json')
    for path,digest in before['hashes'].items():
        assert sha(ROOT/path)==digest, path
    for path,(size,mtime) in before['output_metadata'].items():
        s=(ROOT/path).stat()
        assert (s.st_size,s.st_mtime_ns)==(size,mtime),path
    write(OUT/'preservation_audit.json',{'status':'pass','hashed_files':len(before['hashes']),
          'old_output_metadata_entries':len(before['output_metadata']),'checked_utc':now(),
          'original_seals_preserved':True,'commit_or_push':False})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,choices=['seal','internal','verify-public','public','analyze','audit','report','preserve','all-public'])
    parser.add_argument('--population',choices=['internal','public'],default='internal')
    a=parser.parse_args()
    if a.stage=='seal':preflight_and_seal()
    elif a.stage=='internal':internal()
    elif a.stage=='verify-public':verify_public()
    elif a.stage=='public':public()
    elif a.stage=='analyze':
        from .analyze import analyze
        analyze(a.population)
    elif a.stage=='audit':
        from .audit import audit
        audit(a.population)
    elif a.stage=='report':
        from .report import report
        report(a.population)
    elif a.stage=='preserve':preserve()
    elif a.stage=='all-public':
        public()
        from .analyze import analyze
        from .audit import audit
        from .report import report
        analyze('public');audit('public');report('public');preserve()


if __name__=='__main__':main()
