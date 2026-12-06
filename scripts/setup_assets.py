"""Install existing separate bundles into the reorganized canonical directories.

No downloads, model exports, environment installation or data generation.
"""
import argparse
from pathlib import Path
import hashlib
import shutil
import subprocess
import tarfile

from _layout import ROOT, read, sha, asset_destination


def install(archive):
    manifests = [read(p) for p in (ROOT / 'configs/artifacts').glob('*.json')]
    matches = [m for m in manifests if m['archive'] == archive.name]
    if len(matches) != 1:
        raise ValueError('Unknown bundle; use the exact name from configs/artifacts')
    info = matches[0]
    if archive.stat().st_size != info['archive_bytes'] or sha(archive) != info['archive_sha256']:
        raise ValueError('Archive identity mismatch')
    with tarfile.open(archive, 'r:gz') as tar:
        members = tar.getmembers()
        if len(members) != len(info['files']) or {m.name for m in members} != set(info['files']):
            raise ValueError('Archive member set mismatch')
        for member in members:
            entry = info['files'][member.name]
            if not member.isfile() or member.size != entry['bytes']:
                raise ValueError(f'Invalid member: {member.name}')
            dest = asset_destination(member.name, allow_existing_data=True)
            if dest.exists() and (not dest.is_file() or sha(dest) != entry['sha256']):
                raise ValueError(f'Refusing to overwrite different file: {dest}')
            with tar.extractfile(member) as source:
                if hashlib.file_digest(source, 'sha256').hexdigest() != entry['sha256']:
                    raise ValueError(f'Member identity mismatch: {member.name}')
        for member in members:
            dest = asset_destination(member.name, allow_existing_data=True)
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, dest.open('xb') as target:
                    shutil.copyfileobj(source, target)
    if info['name'] == 'deployment':
        source = ROOT / 'models/external/DESED_task'
        revision = info['upstream_revision']
        if not source.exists():
            subprocess.run(['git', 'clone', '--no-checkout', str(ROOT / 'models/external/_bundle/DESED_task.bundle'), str(source)], check=True)
            subprocess.run(['git', '-C', str(source), 'checkout', '--detach', revision], check=True)
        head = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
        status = subprocess.check_output(['git', '-C', str(source), 'status', '--porcelain'], text=True).strip()
        if head != revision or status:
            raise ValueError('Existing upstream checkout differs; preserved without reset')
    print(f'PASS: {info["name"]}, {len(info["files"])} exact files installed/verified')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True, action='append')
    for path in parser.parse_args().bundle:
        install(path.resolve())


if __name__ == '__main__':
    main()
