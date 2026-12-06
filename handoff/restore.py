"""Restore the frozen layout and separately supplied assets; never overwrite files.

Standard library only. Run from a trusted clone. Bundles are allowlisted and hashed
before any write; links and arbitrary archive paths are rejected.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / 'handoff'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def target(root, relative):
    rel = PurePosixPath(relative)
    if rel.is_absolute() or '..' in rel.parts or not rel.parts:
        raise ValueError(f'Unsafe destination: {relative}')
    dest = root / relative
    if not dest.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Destination escapes root: {relative}')
    return dest


def unchanged_or_absent(path, entry):
    if path.exists() and (not path.is_file() or sha(path) != entry['sha256']):
        raise ValueError(f'Refusing to overwrite different existing file: {path}')


def restore_reports():
    entries = json.loads((HERE / 'reports_manifest.json').read_text())
    for name, entry in entries.items():
        source = target(HERE / 'reports', name)
        if sha(source) != entry['sha256']:
            raise ValueError(f'Changed report: {source}')
        unchanged_or_absent(target(ROOT.parent, name), entry)
    for name in entries:
        dest = target(ROOT.parent, name)
        if not dest.exists():
            with (HERE / 'reports' / name).open('rb') as src, dest.open('xb') as out:
                shutil.copyfileobj(src, out)
    print(f'Original parent layout verified/restored: {len(entries)} reports and seals')


def restore_bundle(path):
    matches = [json.loads(p.read_text()) for p in (HERE / 'bundles').glob('*.json')]
    matches = [m for m in matches if m['archive'] == path.name]
    if len(matches) != 1:
        raise ValueError('Unknown bundle filename; see handoff/bundles/*.json')
    info = matches[0]
    if path.stat().st_size != info['archive_bytes'] or sha(path) != info['archive_sha256']:
        raise ValueError('Bundle identity mismatch')
    entries = info['files']
    with tarfile.open(path, 'r:gz') as archive:
        members = archive.getmembers()
        if len(members) != len(entries) or {m.name for m in members} != set(entries):
            raise ValueError('Bundle member set mismatch')
        # Validate the entire archive and all destination conflicts before writing.
        for m in members:
            entry = entries[m.name]
            if not m.isfile() or m.size != entry['bytes']:
                raise ValueError(f'Invalid archive member: {m.name}')
            dest = target(ROOT, m.name)
            unchanged_or_absent(dest, entry)
            with archive.extractfile(m) as f:
                if hashlib.file_digest(f, 'sha256').hexdigest() != entry['sha256']:
                    raise ValueError(f'Corrupted archive member: {m.name}')
        for m in members:
            dest = target(ROOT, m.name)
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(m) as src, dest.open('xb') as out:
                    shutil.copyfileobj(src, out)
    print(f'Verified/restored {info["name"]}: {len(entries)} files')
    if info['name'] == 'deployment':
        upstream = ROOT / 'cache/DESED_task'
        revision = info['upstream_revision']
        if not upstream.exists():
            subprocess.run(['git', 'clone', '--no-checkout', str(ROOT / 'cache/_handoff/DESED_task.bundle'), str(upstream)], check=True)
            subprocess.run(['git', '-C', str(upstream), 'checkout', '--detach', revision], check=True)
        head = subprocess.check_output(['git', '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip()
        status = subprocess.check_output(['git', '-C', str(upstream), 'status', '--porcelain'], text=True).strip()
        if head != revision or status:
            raise ValueError('Existing upstream checkout differs; preserved without reset. Inspect it separately.')
        print('Clean pinned upstream checkout:', revision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, action='append', default=[])
    args = parser.parse_args()
    restore_reports()
    for path in args.bundle:
        restore_bundle(path.resolve())


if __name__ == '__main__':
    main()
