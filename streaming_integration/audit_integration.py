"""Seal/verify integration identities without rewriting the original freeze."""
import argparse
import datetime
import difflib
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path

from . import ROOT
from .policies import FREEZE_SHA256, frozen_manifest

ALLOWED_CHANGES={'streaming_integration/engine.py','streaming_integration/run.py',
                 'streaming_integration/transport.py','streaming_integration/build_fixture.sh'}
OUT=ROOT/'output/physical_integration'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path)
    p.add_argument('--verify',type=Path)
    a=p.parse_args()
    if bool(a.output)==bool(a.verify):p.error('Choose --output NEW.json or --verify existing.json')
    original=frozen_manifest()
    if a.verify:
        expected=a.verify.with_suffix('.sha256').read_text().split()[0]
        assert sha(a.verify)==expected,'Integration manifest checksum'
        manifest=json.loads(a.verify.read_text())
        for row in manifest['artifacts']:
            assert sha(ROOT/row['path'])==row['sha256'],row['path']
        assert manifest['original_freeze_sha256']==FREEZE_SHA256
        print('PASS:',len(manifest['artifacts']),'integration artifacts; original manifest unchanged')
        return
    if a.output.exists() or a.output.with_suffix('.sha256').exists():raise FileExistsError(a.output)
    preservation=json.loads((OUT/'preservation.json').read_text())
    archive=ROOT/preservation['archive']
    assert sha(archive)==preservation['archive_sha256']
    expected={str((ROOT/r['path']).resolve().relative_to(ROOT.parent)):r['sha256'] for r in original['artifacts']}
    old_source={};verified=0
    with tarfile.open(archive,'r:gz') as t:
        for member in t:
            if not member.isfile():continue
            data=t.extractfile(member).read()
            if member.name in expected:
                assert hashlib.sha256(data).hexdigest()==expected[member.name],member.name
                verified+=1
            if member.name.startswith(ROOT.name+'/') and member.name[len(ROOT.name)+1:] in ALLOWED_CHANGES:
                old_source[member.name[len(ROOT.name)+1:]]=data.decode()
    assert verified==len(original['artifacts'])
    changes=[];diff=[]
    for row in original['artifacts']:
        digest=sha(ROOT/row['path'])
        if digest!=row['sha256']:
            assert row['path'] in ALLOWED_CHANGES,('Unexpected frozen-artifact modification',row['path'])
            changes.append({'path':row['path'],'before_sha256':row['sha256'],'after_sha256':digest})
            diff.extend(difflib.unified_diff(old_source[row['path']].splitlines(True),
                (ROOT/row['path']).read_text().splitlines(True),fromfile='frozen/'+row['path'],tofile='integrated/'+row['path']))
    diff_path=OUT/'integration_changes.patch'
    if diff_path.exists():raise FileExistsError(diff_path)
    diff_path.write_text(''.join(diff))
    paths={(ROOT/r['path']).resolve() for r in original['artifacts']}
    paths.update(p.resolve() for p in (ROOT/'streaming_integration').glob('*') if p.is_file())
    paths.update(p.resolve() for p in OUT.rglob('*') if p.is_file() and 'matplotlib' not in p.parts)
    paths.update([ROOT.parent/'FINAL_DESIGN_FREEZE.json',ROOT.parent/'FINAL_DESIGN_FREEZE.sha256',
                  ROOT.parent/'PHYSICAL_INTEGRATION_STATUS.md'])
    rows=[]
    for path in sorted(paths):
        relative=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else '../'+path.name
        rows.append({'path':relative,'bytes':path.stat().st_size,'sha256':sha(path)})
    manifest={'schema_version':1,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'path_base':'ECE-M202A-Project','original_freeze_sha256':FREEZE_SHA256,
        'original_artifacts':len(original['artifacts']),'unchanged_original_artifacts':len(original['artifacts'])-len(changes),
        'recovery_archive_verified_original_artifacts':verified,'authorized_source_changes':changes,
        'git_head':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        'git_status':subprocess.check_output(['git','-C',str(ROOT),'status','--porcelain','-uall'],text=True),
        'primary_checkpoint':'output/controller_v1_3/round1/full/2026/best_constrained.pt',
        'hardware_used':False,'firmware_built':False,
        'blockers':['OrbStack socket denied by sandbox; escalation unavailable',
                    'Pinned host course common source missing; GitHub DNS unavailable',
                    'No Nano USB serial port detected'],
        'internal_test_or_public_recordings_accessed':False,'training_or_model_export_performed':False,
        'artifacts':rows}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(manifest,indent=2)+'\n')
    a.output.with_suffix('.sha256').write_text(sha(a.output)+'  '+a.output.name+'\n')
    print('SEALED',a.output,len(rows),'artifacts;',len(changes),'authorized source changes')


if __name__=='__main__':main()
