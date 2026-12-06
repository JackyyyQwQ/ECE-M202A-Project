import argparse
import datetime

from .core import *
from .protocol import prepare, preflight_and_freeze, check_preservation


def run_test():
    protocol = preflight_and_freeze()
    assert sha(OUT / 'protocol.json') == (OUT / 'protocol.sha256').read_text().strip()
    records = read(ROOT / 'output/controller_v1/splits.json')['partitions']['test']
    assert len(records) == 138
    for r in records:
        assert sha(audio_data.RAW / 'wav' / r['filename']) == r['sha256']
    if not (OUT / 'test_access.json').exists():
        write(OUT / 'test_access.json', {'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                       'frozen_protocol_sha256': sha(OUT / 'protocol.json'), 'records': records})
    runtime = IsolatedRuntime()
    for spec in protocol['policies']:
        run_policy(runtime, records, spec, 'test')
        run_policy(runtime, records, spec, 'test', overhead=protocol['validation_overhead_p95_ms'][spec['id']])
        if spec['kind'] in ('v1', 'v5', 'v6', 'uncertainty'):
            run_policy(runtime, records, spec, 'test', allow_refine=False)
    check_preservation()
    write(OUT / 'replays_complete.json', {'status': 'pass', 'recordings': 138, 'policies': len(protocol['policies']),
                                        'public_evaluated': False, 'frozen_protocol_sha256': sha(OUT / 'protocol.json')})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['prepare', 'freeze', 'test', 'all'], default='all')
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare()
    elif args.stage == 'freeze':
        preflight_and_freeze()
    else:
        run_test()


if __name__ == '__main__':
    main()
