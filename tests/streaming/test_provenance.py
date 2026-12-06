"""Exercise real export scripts in a temporary workspace with a simulated West CLI.

No Docker, firmware compilation, downloads, models or corpus access. Git revision
queries use the existing repository read-only; all written artifacts are fixtures.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from .dependency_provenance import MODULES

ROOT=Path(__file__).resolve().parents[1]
HELPER=ROOT/'streaming_integration/export_provenance.sh'


class ProvenanceTests(unittest.TestCase):
    def execute(self, *, missing=None, bad_config=False, freeze_fail=True, list_fail=False):
        with tempfile.TemporaryDirectory(prefix='p13-provenance-') as folder:
            base=Path(folder);workspace=base/'workspace';zephyr=workspace/'zephyr'
            artifacts=base/'artifacts';output=base/'output';binaries=base/'bin'
            for p in (zephyr,artifacts,output,binaries):p.mkdir(parents=True)
            projects=[]
            for name,relative in MODULES.items():
                path=workspace/relative
                if name!=missing:
                    path.mkdir(parents=True);(path/'source.h').write_text('fixture source\n')
                projects.append({'name':name,'path':str(path),'revision':'declared-ref'})
            # The frozen fixture files are materialized below results/runtime;
            # provenance must inspect the actual checkout, not that generated folder.
            checkout=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','--show-toplevel'],text=True).strip()
            projects += [{'name':'acpica','path':str(workspace/'modules/lib/acpica'),'revision':'not-cloned'},
                         {'name':'existing-project','path':checkout,'revision':'HEAD'}]
            (zephyr/'west.yml').write_text(json.dumps({'manifest':{'projects':projects}}))
            (zephyr/'VERSION').write_text('VERSION_MAJOR = 4\n')
            (zephyr/'CMakeLists.txt').write_text('# fixture kernel\n')
            (base/'projects.json').write_text(json.dumps(projects))
            for n in ('zephyr.bin','zephyr.elf','zephyr.map','zephyr.dts'):(artifacts/n).write_bytes(b'compiled test artifact\n')
            config=(ROOT/'output/hardware_integration/build/short/.config').read_text()
            if bad_config:config=config.replace('CONFIG_FLASH_LOAD_OFFSET=0x10000','CONFIG_FLASH_LOAD_OFFSET=0x0')
            (artifacts/'.config').write_text(config)
            compiler=binaries/'test-compiler';compiler.write_text('#!/bin/sh\necho "fixture compiler version"\n');compiler.chmod(0o755)
            (artifacts/'CMakeCache.txt').write_text(f'P13_MODEL:STRING=ds_w0125_window2_block5\nCMAKE_C_COMPILER:STRING={compiler}\n')
            (binaries/'python3').symlink_to(sys.executable)
            checksum=binaries/'sha256sum';checksum.write_text('#!/bin/sh\nexec shasum -a 256 "$@"\n');checksum.chmod(0o755)
            west=binaries/'west'
            west.write_text(f'#!{sys.executable}\n'+'''import sys,os,json
args=sys.argv[1:]
if args==['manifest','--freeze','--active-only']:
    if os.environ['TEST_FREEZE_FAIL']=='1':
        print('RuntimeError: cannot freeze; project acpica is uncloned',file=sys.stderr);sys.exit(1)
    print('manifest: {projects: []}');sys.exit(0)
if args[:2]==['list','--all']:
    assert '{sha}' not in args[-1]
    if os.environ['TEST_LIST_FAIL']=='1':
        print('simulated list failure',file=sys.stderr);sys.exit(1)
    for p in json.load(open(os.environ['TEST_PROJECTS'])):
        print(p['name']+'\\t'+p['path']+'\\t'+p['revision'])
    sys.exit(0)
if args==['--version']:print('West test shim for v1.5.0');sys.exit(0)
raise RuntimeError('Unexpected/mutating west command: '+repr(args))
''');west.chmod(0o755)
            env={**os.environ,'PATH':str(binaries)+os.pathsep+os.environ['PATH'],
                 'ZEPHYR_BASE':str(zephyr),'TEST_FREEZE_FAIL':str(int(freeze_fail)),
                 'TEST_LIST_FAIL':str(int(list_fail)),'TEST_PROJECTS':str(base/'projects.json')}
            before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts.iterdir()}
            completed=subprocess.run(['sh',str(HELPER),str(artifacts),str(output)],env=env,capture_output=True,text=True)
            after={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts.iterdir()}
            self.assertEqual(before,after)
            files={p.name:p.read_text() for p in output.iterdir()}
            return completed,files

    def test_uncloned_optional_project_does_not_abort(self):
        result,files=self.execute()
        self.assertEqual(result.returncode,0,result.stderr)
        status=json.loads(files['provenance-status.json'])
        self.assertFalse(status['west_manifest_frozen']);self.assertEqual(status['status'],'partial')
        self.assertNotIn('west-manifest.yml',files)
        self.assertIn('acpica',files['west-manifest.stderr.txt'])
        absent=next(p for p in json.loads(files['uncloned-projects.json']) if p['name']=='acpica')
        self.assertEqual(absent['checkout_status'],'uncloned')
        self.assertIsNone(absent['actual_git_head'])
        installed=json.loads(files['installed-dependencies.json'])
        row=next(p for p in installed if p['name']=='existing-project')
        expected=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
        self.assertEqual(row['actual_git_head'],expected)
        required=json.loads(files['required-modules.json'])
        self.assertEqual(required['status'],'pass');self.assertEqual(len(required['modules']),8)
        self.assertIn('SHA256SUMS',files)

    def test_successful_freeze_is_kept(self):
        result,files=self.execute(freeze_fail=False)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertTrue(json.loads(files['provenance-status.json'])['west_manifest_frozen'])
        self.assertIn('west-manifest.yml',files)

    def test_list_failure_uses_direct_manifest_with_honest_limit(self):
        result,files=self.execute(list_fail=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('Imported manifests may be incomplete',files['PROVENANCE_STATUS.txt'])
        self.assertIn('acpica',files['uncloned-projects.json'])

    def test_missing_required_module_still_fails(self):
        result,files=self.execute(missing='cmsis-nn')
        self.assertNotEqual(result.returncode,0)
        self.assertEqual(json.loads(files['required-modules.json'])['missing_or_disabled'],['cmsis-nn'])
        self.assertNotIn('provenance-status.json',files)

    def test_bad_firmware_configuration_still_fails(self):
        result,files=self.execute(bad_config=True)
        self.assertNotEqual(result.returncode,0)
        self.assertNotIn('provenance-status.json',files)


if __name__=='__main__':unittest.main()
