"""Read-only dependency checks/inventory for the selectively cloned course image.

No west update/config writes, Git checkout, fetching or compilation. Missing
optional manifest projects do not make a successful firmware build invalid.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess


# These eight modules are enabled in the frozen short firmware .config. Paths
# are the course Zephyr workspace paths, not downloads or desired new modules.
MODULES = {
    'tflite-micro': 'optional/modules/lib/tflite-micro',
    'cmsis': 'modules/hal/cmsis',
    'cmsis_6': 'modules/hal/cmsis_6',
    'cmsis-dsp': 'modules/lib/cmsis-dsp',
    'cmsis-nn': 'modules/lib/cmsis-nn',
    'hal_nordic': 'modules/hal/nordic',
    'picolibc': 'modules/lib/picolibc',
    'segger': 'modules/debug/segger',
}


def write(path, value):
    with Path(path).open('x') as f:
        f.write(value if isinstance(value, str) else json.dumps(value, indent=2)+'\n')


def run(command, cwd):
    try:
        p = subprocess.run(command, cwd=cwd, capture_output=True, text=True,
                           timeout=60, env={**os.environ, 'GIT_OPTIONAL_LOCKS': '0'})
        return {'command':command, 'returncode':p.returncode, 'stdout':p.stdout, 'stderr':p.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'command':command, 'returncode':-1, 'stdout':'', 'stderr':str(exc)}


def has_source(path):
    return path.is_dir() and any(p.name != '.git' for p in path.iterdir())


def required_check(workspace, config):
    text = config.read_text()
    configured = {line.removeprefix('CONFIG_ZEPHYR_').removesuffix('_MODULE=y')
                  for line in text.splitlines()
                  if line.startswith('CONFIG_ZEPHYR_') and line.endswith('_MODULE=y')}
    known = {name.replace('-', '_').upper():name for name in MODULES}
    unknown = sorted(configured-set(known))
    metadata = run(['west','list','--all','-f','{name}\t{abspath}\t{revision}'],workspace)
    declared = {}
    if metadata['returncode']==0:
        for line in metadata['stdout'].splitlines():
            fields=line.split('\t',2)
            if len(fields)==3:declared[fields[0]]=fields[1]
    rows = []
    for name, relative in MODULES.items():
        path = Path(declared[name]) if name in declared else workspace/relative
        rows.append({'name':name, 'path':str(path),
                     'path_source':'west list metadata' if name in declared else 'verified course path fallback',
                     'enabled_in_build_config':name.replace('-', '_').upper() in configured,
                     'source_present':has_source(path)})
    zephyr = Path(os.environ.get('ZEPHYR_BASE', str(workspace/'zephyr')))
    kernel = {'name':'zephyr', 'path':str(zephyr),
              'source_present':all((zephyr/n).is_file() for n in ('VERSION','CMakeLists.txt','west.yml'))}
    missing = [r['name'] for r in rows if not r['source_present'] or not r['enabled_in_build_config']]
    if not kernel['source_present']:missing.append('zephyr')
    return {'status':'pass' if not missing and not unknown else 'fail',
            'modules':rows, 'kernel':kernel, 'missing_or_disabled':missing,
            'metadata_command':metadata,
            'unrecognized_configured_modules':unknown,
            'scope':'Source availability for all eight configured course modules and Zephyr; compiler/link success and artifact hashes are separate checks. No modules fetched.'}


def git_state(path):
    if not path.is_dir():return {'checkout_status':'uncloned', 'actual_git_head':None}
    top = run(['git','-C',str(path),'rev-parse','--show-toplevel'],path)
    if top['returncode'] or Path(top['stdout'].strip()).resolve() != path.resolve():
        return {'checkout_status':'present_unversioned' if has_source(path) else 'uncloned',
                'actual_git_head':None, 'git_error':top['stderr']}
    head = run(['git','-C',str(path),'rev-parse','HEAD'],path)
    status = run(['git','-C',str(path),'status','--porcelain','--untracked-files=no'],path)
    return {'checkout_status':'cloned' if head['returncode']==0 else 'present_unversioned',
            'actual_git_head':head['stdout'].strip() if head['returncode']==0 else None,
            'tracked_status':status['stdout'].splitlines() if status['returncode']==0 else None,
            'git_error':head['stderr']+status['stderr']}


def declared_projects(workspace, output, limitations):
    # Only metadata fields: requesting {sha} makes west inspect every project,
    # including unrelated absent checkouts such as acpica.
    result = run(['west','list','--all','-f','{name}\t{abspath}\t{revision}'],workspace)
    write(output/'west-list-command.json',result)
    if result['returncode']==0:
        rows=[]
        for line in result['stdout'].splitlines():
            fields=line.split('\t',2)
            if len(fields)!=3:
                limitations.append('Malformed west list metadata; using direct YAML fallback.')
                break
            name,path,revision=fields
            rows.append({'name':name,'path':path,'declared_revision':revision})
        else:return rows
    limitations.append('west list metadata failed; using direct Zephyr west.yml declarations. Imported manifests may be incomplete.')
    try:
        import yaml
        manifest=yaml.safe_load((workspace/'zephyr/west.yml').read_text())['manifest']
        if manifest.get('self',{}).get('import') or any(p.get('import') for p in manifest.get('projects',[])):
            limitations.append('Direct-YAML fallback does not expand manifest imports.')
        return [{'name':p['name'],'path':str(workspace/p.get('path',p['name'])),
                 'declared_revision':p.get('revision',manifest.get('defaults',{}).get('revision'))}
                for p in manifest.get('projects',[])]
    except Exception as exc:
        limitations.append(f'Cannot enumerate all declared projects: {exc!r}; uncloned list is incomplete.')
        return []


def export(workspace, output):
    limitations=[]
    freeze=run(['west','manifest','--freeze','--active-only'],workspace)
    write(output/'manifest-export-command.json',freeze)
    write(output/'west-manifest.stderr.txt',freeze['stderr'])
    write(output/('west-manifest.yml' if freeze['returncode']==0 else 'west-manifest.failed.yml'),freeze['stdout'])
    if freeze['returncode']:
        limitations.append('west manifest --freeze --active-only failed. No complete frozen West manifest was produced. Installed Git revisions below are the fallback, not an equivalent full-manifest freeze.')
    projects=declared_projects(workspace,output,limitations)
    by_path={str(Path(p['path']).resolve()):p for p in projects}
    for name,relative in {'zephyr':'zephyr',**MODULES}.items():
        path=workspace/relative
        if not any(p['name']==name for p in projects):
            by_path.setdefault(str(path.resolve()),{'name':name,'path':str(path),'declared_revision':None})
    # Include installed checkouts which are not listed in the current manifest.
    for directory in ('modules','tools','optional/modules','optional/tools'):
        for parent,dirs,files in os.walk(workspace/directory):
            if '.git' in dirs or '.git' in files:
                path=Path(parent)
                by_path.setdefault(str(path.resolve()),{'name':path.name,'path':str(path),'declared_revision':None})
                dirs[:]=[]
            else:dirs[:]=[d for d in dirs if not d.startswith('.')]
    rows=[{**p,**git_state(Path(p['path']))} for p in sorted(by_path.values(),key=lambda p:p['name'])]
    installed=[p for p in rows if p['checkout_status']!='uncloned']
    # Include source copies without a readable Git checkout, distinguishing them
    # from absent directories with checkout_status rather than concealing them.
    uncloned=[p for p in rows if p['checkout_status']!='cloned']
    if any(p['actual_git_head'] is None for p in installed):
        limitations.append('Some present source directories have no readable Git HEAD; their revisions are explicitly unknown.')
    if any(p.get('tracked_status') for p in installed):
        limitations.append('Some installed checkouts contain tracked modifications; Git HEAD alone does not identify those working files.')
    write(output/'installed-dependencies.json',installed)
    write(output/'uncloned-projects.json',uncloned)
    write(output/'dependency-revisions.txt','\n'.join(
        f"{p['name']}\t{p['checkout_status']}\t{p['actual_git_head'] or 'UNKNOWN'}\t{p['path']}\tdeclared={p['declared_revision']}"
        for p in rows)+'\n')
    checks={}
    commands={'west-version.txt':['west','--version'],
              'zephyr-commit.txt':['git','-C',str(workspace/'zephyr'),'rev-parse','HEAD']}
    for filename,command in commands.items():
        result=run(command,workspace);checks[filename]=result
        write(output/filename,result['stdout'])
        if result['returncode']:limitations.append(f'{filename} export failed: {result["stderr"].strip()}')
    write(output/'version-commands.json',checks)
    status={'status':'partial' if limitations else 'complete',
            'west_manifest_frozen':freeze['returncode']==0,'installed_project_count':len(installed),
            'uncloned_project_count':len(uncloned),'limitations':limitations,
            'workspace_modified':False,'downloads_performed':False,
            'scope':'Installed source/checkout HEADs and explicit absent or unversioned project list; not a claim that all West projects are installed.'}
    write(output/'provenance-status.json',status)
    write(output/'PROVENANCE_STATUS.txt',status['status'].upper()+'\n'+status['scope']+'\n'+'\n'.join(limitations)+'\n')
    print(f"Provenance: {status['status']}; {len(installed)} installed, {len(uncloned)} uncloned projects. See PROVENANCE_STATUS.txt.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['check-required','export'])
    p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path)
    a=p.parse_args()
    if a.mode=='check-required':
        if a.config is None:p.error('--config required')
        report=required_check(a.workspace,a.config);write(a.output,report)
        print('Required firmware sources:',report['status'])
        if report['status']!='pass':raise SystemExit(2)
    else:export(a.workspace,a.output)


if __name__=='__main__':main()
