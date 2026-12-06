"""Packaging adapter: preserve exact research source bytes and sealed path names.

Canonical files live in the nine project directories. Legacy paths are materialized
only inside ignored results/runtime, never at the published repository root.
"""
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def inside(root, relative):
    rel = PurePosixPath(relative)
    if rel.is_absolute() or '..' in rel.parts or not rel.parts:
        raise ValueError(f'Unsafe relative path: {relative}')
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Path escapes destination: {relative}')
    return path


def asset_destination(old, allow_existing_data=False):
    pairs = [
        ('checkpoints/dcase2023/', 'models/external/dcase2023/'),
        ('cache/_handoff/', 'models/external/_bundle/'),
        ('cache/DCASE2019_task4/', 'data/metadata/DCASE2019_task4/'),
        ('output/hardware_integration/fixtures/', 'firmware/fixtures/'),
        ('output/hardware_integration/build/', 'results/firmware_builds/'),
        ('output/physical_runs/', 'results/physical/raw/'),
        ('output/final_evaluation/test/', 'results/internal/evidence/legacy/'),
        ('output/final_frozen_v13_evaluation/internal/replays/', 'results/internal/evidence/final/'),
        ('output/final_frozen_v13_evaluation/internal/analysis/all138/', 'results/internal/evidence/bootstrap/'),
        ('data/raw/', 'data/raw/'),
    ]
    for prefix, destination in pairs:
        if old.startswith(prefix):
            relative = destination + old[len(prefix):]
            # Existing recordings may be linked from the preserved research tree.
            # Only an already-existing annotation file can take this read-only path;
            # the installer verifies its hash and never writes through that link.
            if prefix == 'data/raw/' and allow_existing_data:
                rel = PurePosixPath(relative)
                if not rel.is_absolute() and '..' not in rel.parts:
                    existing = ROOT / relative
                    if existing.is_file():
                        return existing
            return inside(ROOT, relative)
    raise ValueError(f'Unmapped external artifact: {old}')


def check_distribution():
    manifest = read(ROOT / 'configs/relocation.json')
    for old, item in manifest['retained'].items():
        path = inside(ROOT, item['path'])
        if not path.is_file() or sha(path) != item['sha256']:
            raise ValueError(f'Relocated original changed or missing: {old} -> {path}')
    return len(manifest['retained'])


def legacy_target(runtime, old):
    if old.startswith('../'):
        # Only these three original parent inputs are required by the frozen seal.
        name = old[3:]
        if name not in ('FINAL_DESIGN_FREEZE.json', 'FINAL_DESIGN_FREEZE.sha256', 'FINAL_EVALUATION_PLAN.md'):
            raise ValueError(f'Unexpected parent dependency: {old}')
        return runtime.parent / name
    return inside(runtime, old)


def copy_input(source, destination, digest):
    if sha(source) != digest:
        raise ValueError(f'Input identity mismatch: {source}')
    if destination.exists():
        if sha(destination) != digest:
            raise ValueError(f'Existing runtime input changed; preserve it and use a fresh runtime: {destination}')
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Copies keep mutable legacy commands from modifying canonical published files.
    with source.open('rb') as src, destination.open('xb') as out:
        shutil.copyfileobj(src, out)
    destination.chmod(source.stat().st_mode & 0o777)


def prepare(runtime=None, include_build_exports=True):
    check_distribution()
    layout = read(ROOT / 'configs/layout.json')
    runtime = ROOT / layout['runtime'] if runtime is None else Path(runtime).resolve()
    if not runtime.resolve().is_relative_to((ROOT / 'results/runtime').resolve()):
        raise ValueError('Compatibility layout must remain inside ignored results/runtime')
    runtime.mkdir(parents=True, exist_ok=True)
    for old, item in layout['files'].items():
        copy_input(ROOT / item['path'], legacy_target(runtime, old), item['sha256'])
    for old, canonical in layout['external_directory_links'].items():
        dest = runtime / old; source = ROOT / canonical
        if old == 'data/raw':
            source.mkdir(parents=True, exist_ok=True)
        if source.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists() and not dest.is_symlink():
                dest.symlink_to(source, target_is_directory=True)
            elif not dest.is_symlink() or dest.resolve() != source.resolve():
                raise ValueError(f'Conflicting external directory: {dest}')
    external_count = 0
    for path in sorted((ROOT / 'configs/artifacts').glob('*.json')):
        bundle = read(path)
        for old, item in bundle['files'].items():
            if not include_build_exports and old.startswith('output/hardware_integration/build/'):
                continue
            source = asset_destination(old, allow_existing_data=True)
            if not source.exists():
                continue
            if old.startswith('data/raw/'):
                # The whole raw-data directory is already linked; never duplicate it.
                if sha(source) != item['sha256']:
                    raise ValueError(f'Annotation identity mismatch: {source}')
                external_count += 1
                continue
            # An installed evidence file may already be an intentional leaf link;
            # validate its parent here and its exact target below, without treating
            # that approved link as a directory traversal on repeated launches.
            rel = PurePosixPath(old)
            destination = inside(runtime, str(rel.parent)) / rel.name
            if old.startswith(('output/physical_runs/', 'output/final_evaluation/test/',
                                  'output/final_frozen_v13_evaluation/internal/',
                                  'output/hardware_integration/build/')):
                # Large optional evidence/old binaries are read-only links. Fresh build
                # workspaces deliberately omit old exports; canonical input files are copied.
                if sha(source) != item['sha256']:
                    raise ValueError(f'Evidence identity mismatch: {source}')
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not destination.exists():
                    destination.symlink_to(source)
                elif destination.resolve() != source.resolve():
                    raise ValueError(f'Conflicting evidence: {destination}')
            else:
                copy_input(source, destination, item['sha256'])
            external_count += 1
    return runtime
