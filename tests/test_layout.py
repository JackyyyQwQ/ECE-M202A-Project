"""Packaging boundary safety; inference semantics are tested in the frozen suite."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from _layout import ROOT, inside, asset_destination, legacy_target, copy_input


class LayoutTests(unittest.TestCase):
    def test_path_traversal_and_unmapped_assets_rejected(self):
        with self.assertRaises(ValueError): inside(ROOT, '../outside')
        with self.assertRaises(ValueError): inside(ROOT, '/tmp/outside')
        with self.assertRaises(ValueError): asset_destination('unknown/asset')
        with self.assertRaises(ValueError): legacy_target(ROOT, '../../escape')

    def test_only_declared_parent_inputs_allowed(self):
        with self.assertRaises(ValueError): legacy_target(ROOT, '../unlisted.json')
        self.assertEqual(legacy_target(ROOT, '../FINAL_DESIGN_FREEZE.json'), ROOT.parent / 'FINAL_DESIGN_FREEZE.json')

    def test_copy_preserves_source_and_refuses_conflict(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'original'; dest = Path(folder) / 'copy'
            source.write_bytes(b'frozen'); digest = hashlib.sha256(b'frozen').hexdigest()
            copy_input(source, dest, digest); copy_input(source, dest, digest)
            dest.write_bytes(b'changed')
            with self.assertRaises(ValueError): copy_input(source, dest, digest)
            self.assertEqual(source.read_bytes(), b'frozen')

    def test_external_assets_remain_in_requested_roots(self):
        pairs = {'checkpoints/dcase2023/model.ckpt': 'models',
                 'output/hardware_integration/fixtures/short/pcm_fixture.h': 'firmware',
                 'output/physical_runs/run/wire.jsonl': 'results',
                 'cache/DCASE2019_task4/dataset/metadata/eval/public.tsv': 'data'}
        for old, top in pairs.items(): self.assertEqual(asset_destination(old).relative_to(ROOT).parts[0], top)

    def test_existing_external_annotation_is_read_only(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder); repo = base / 'repo'; dataset = base / 'original'
            (repo / 'data/raw').mkdir(parents=True); dataset.mkdir()
            (dataset / 'validation.tsv').write_text('unchanged annotation')
            (repo / 'data/raw/existing').symlink_to(dataset, target_is_directory=True)
            with patch('_layout.ROOT', repo):
                old = 'data/raw/existing/validation.tsv'
                with self.assertRaises(ValueError): asset_destination(old)
                self.assertEqual(asset_destination(old, allow_existing_data=True).read_text(), 'unchanged annotation')
                with self.assertRaises(ValueError):
                    asset_destination('data/raw/existing/missing.tsv', allow_existing_data=True)


if __name__ == '__main__': unittest.main()
