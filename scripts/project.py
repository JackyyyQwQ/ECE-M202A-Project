"""Run the frozen project through a verified, ignored compatibility layout.

No source rewriting, retraining, threshold changes or protocol resealing.
"""
import argparse
import datetime
import os
from pathlib import Path
import subprocess
import sys

from _layout import ROOT, prepare, check_distribution


def execute(command, cwd):
    env = os.environ.copy()
    mpl = ROOT / 'results/runtime/matplotlib'; mpl.mkdir(parents=True, exist_ok=True)
    env['MPLCONFIGDIR'] = str(mpl)
    return subprocess.run(command, cwd=cwd, env=env, check=True)


def absolute_paths(args):
    values = list(args)
    options = ('--trace', '--wire-log', '--wav', '--output', '--fixture')
    for i, item in enumerate(values):
        if any(item.startswith(option + '=') for option in options):
            name, value = item.split('=', 1)
            values[i] = name + '=' + str(Path(value).resolve())
    for i, item in enumerate(values[:-1]):
        if item in options:
            values[i+1] = str(Path(values[i+1]).resolve())
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['verify', 'test', 'smoke', 'receive', 'verify-wire',
        'build', 'evaluate', 'fetch-public', 'training-help', 'run-batch', 'build-batch', 'demo', 'check'])
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    extra = args.arguments
    if extra[:1] == ['--']:
        extra = extra[1:]
    py = sys.executable
    local_entries = {
        'run-batch': [py, 'scripts/batch/run.py'],
        'build-batch': ['bash', 'firmware/batch/build.sh'],
        'demo': [py, 'scripts/demo/server.py'],
    }
    if args.command in local_entries:
        execute([*local_entries[args.command][:-1], str(ROOT / local_entries[args.command][-1]), *extra], Path.cwd())
        return
    if args.command == 'check':
        if extra:
            parser.error('check takes no arguments')
        execute([py, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], ROOT)
        execute([py, 'scripts/batch/test_upload.py'], ROOT)
        return
    stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    if args.command == 'build':
        if extra not in (['short'], ['long'], ['adaptive']):
            parser.error('build requires short, long or adaptive')
        runtime = prepare(ROOT / f'results/runtime/build-{stamp}/ECE-M202A-Project', include_build_exports=False)
        execute(['bash', 'streaming_integration/build_fixture.sh', *extra], runtime)
        print('Fresh build exports:', runtime / 'output/hardware_integration/build' / extra[0])
        return
    runtime = prepare()
    py = sys.executable
    if args.command == 'verify':
        execute([py, str(ROOT / 'tests/verify_relocated_models.py'), str(runtime)], runtime)
        print('PASS: canonical relocation files:', check_distribution())
    elif args.command == 'test':
        execute([py, '-m', 'unittest', 'streaming_integration.tests', 'streaming_integration.test_frozen',
                 'streaming_integration.test_provenance', 'frozen_v13_evaluation.tests', '-v'], runtime)
        execute([py, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_*.py', '-v'], runtime)
        execute([py, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_layout.py', '-v'], ROOT)
        binary = runtime.parent / 'native-ring-test'
        execute(['clang', '-Wall', '-Wextra', '-Werror', '-std=c11', '-Ifirmware/app/src',
                 'streaming_integration/ring_test.c', 'firmware/app/src/pcm_ring.c', '-o', str(binary)], runtime)
        execute([str(binary)], runtime)
    elif args.command == 'smoke':
        extra = absolute_paths(extra)
        if not any(item == '--output' or item.startswith('--output=') for item in extra):
            extra += ['--output', str(ROOT / 'results/software_checks' / stamp)]
        execute([py, '-m', 'streaming_integration.fixture_smoke', *extra], runtime)
    elif args.command in ('receive', 'verify-wire'):
        module = 'streaming_integration.run' if args.command == 'receive' else 'streaming_integration.verify_wire'
        if args.command == 'verify-wire' and extra and not extra[0].startswith('-'):
            extra[0] = str(Path(extra[0]).resolve())
        execute([py, '-m', module, *absolute_paths(extra)], runtime)
    elif args.command == 'fetch-public':
        execute([py, 'scripts/fetch_public_eval.py', *extra], runtime)
    elif args.command == 'evaluate':
        if '--stage' not in extra:
            parser.error('Specify --stage; no evaluation population is accessed by default')
        stage = extra[extra.index('--stage')+1]
        if stage in ('seal', 'preserve', 'all-public'):
            parser.error('Do not reseal or run the historical full-workspace preservation inventory in a slim checkout')
        execute([py, '-m', 'frozen_v13_evaluation.run', *extra], runtime)
    elif args.command == 'training-help':
        # The historical V1.3 runner has no argparse: even '--help' would train.
        # Inspect definitions only, never execute either research orchestrator.
        execute([py, '-c', 'import inspect; from learned_controller_v1.train import train; '
                 'from learned_controller_v1_3.train import fit; '
                 'print("V1 train", inspect.signature(train)); '
                 'print("V1.3 fit", inspect.signature(fit))'], runtime)
        print('Training implementations/configs are retained as frozen references. No training ran.')


if __name__ == '__main__':
    main()
