"""Capture local source/artifact identities; never opens recording data or trajectories."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/final_design_freeze'


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def git(*args):
    return subprocess.check_output(['git','-C',str(ROOT),*args],text=True).strip()


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--output',type=Path,required=True);args=a.parse_args()
    if args.output.exists():a.error('Preserve existing manifest; use a new filename.')
    tracked=set(git('ls-files').splitlines()); files={}
    def add(p,role):
        p=p.resolve()
        if not p.is_file():raise FileNotFoundError(p)
        rel=os.path.relpath(p,ROOT)
        if rel in files:
            if role not in files[rel]['roles']:files[rel]['roles'].append(role)
            return
        outside=rel.startswith('../')
        ignored=False if outside else subprocess.run(['git','-C',str(ROOT),'check-ignore','-q',rel]).returncode==0
        files[rel]={'path':rel,'bytes':p.stat().st_size,'sha256':sha(p),'roles':[role],
                    'git_status':'outside_repository' if outside else 'tracked' if rel in tracked else 'ignored' if ignored else 'untracked'}
    excluded={'.git','.conda','.venv','__pycache__','.pytest_cache','cache','output','checkpoints','results','design_freeze'}
    for directory,dirs,names in os.walk(ROOT):
        dirs[:]=[d for d in dirs if d not in excluded and not (Path(directory)==ROOT/'data' and d in ('raw','processed'))]
        for name in names:
            p=Path(directory)/name
            if p.suffix in {'.py','.md','.cpp','.c','.h','.sh','.conf','.cmake','.yaml','.yml','.json','.html'} or name in {'Dockerfile','CMakeLists.txt','requirements.txt','run','.gitignore'}:
                add(p,'source_or_configuration')
    for p in (ROOT/'design_freeze').glob('*'):
        if p.is_file():add(p,'freeze_tool')
    for p in ROOT.parent.glob('*.md'):add(p,'project_report_or_handoff')
    protocol=json.loads((ROOT/'output/final_evaluation/protocol.json').read_text())
    for p in protocol['frozen_inputs']:add(ROOT/p,'historical_final_protocol_dependency')
    for p in json.loads((ROOT/'output/controller_v1/provenance.json').read_text())['frozen_files']:add(ROOT/p,'frozen_audio_or_replay')
    for p in ['output/final_evaluation/protocol.json','output/final_evaluation/protocol.sha256',
              'models/distill/ds_w0125_window2/student.pt','models/distill/ds_w0125_window2/student_int8.tflite',
              'models/distill/ds_w0125_window2/student_int8_block5.json',
              'output/controller_v1_3/protocol.json','output/controller_v1_3/started.json',
              'output/controller_v1_3/comparison.json','output/controller_v1_3/comparison.csv',
              'output/controller_v1_3/audit.json','output/controller_deadline_sweep/2000/rho.json',
              'output/hardware_integration/software_tests.json','output/hardware_integration/real_model_smoke.json',
              'output/hardware_integration/fixtures/short/pcm_fixture.h','output/hardware_integration/fixtures/long/pcm_fixture.h']:
        add(ROOT/p,'deployment_or_evidence')
    for seed in (2026,2027,2028):
        for name in ['best_constrained.pt','epoch_1.pt','best_unconstrained.pt','config.json','complete.json']:
            add(ROOT/f'output/controller_v1_3/round1/full/{seed}/{name}','selected_round1_candidate')
    for p in (ROOT/'results/distill').glob('*.json'):
        if any(s in p.name for s in ('nano_','pcm_','usb_detect','usb_fixture')):add(p,'historical_hardware_evidence')
    upstream=ROOT/'cache/DESED_task'
    for p in (upstream/'desed_task/nnet').glob('*.py'):add(p,'upstream_model_source')
    for p in [upstream/'LICENSE',upstream/'LICENSE.md']:
        if p.exists():add(p,'upstream_license')
    for p in OUT.glob('*'):
        if p.is_file() and p.suffix in ('.json','.txt'):add(p,'freeze_verification')
    load=json.loads((OUT/'load_checks.json').read_text())
    assert load['status']=='pass'
    candidates=[]
    for seed in (2026,2027,2028):
        v=load['checks'][f'V1.3-R1-{seed}']
        candidates.append({'seed':seed,'round':1,'epoch':1,'fitting_population':'full639',
            'path':v['path'],'sha256':v['sha256'],'role':'primary' if seed==2026 else 'retained_final_evaluation_seed',
            'refine_enabled':True,'selection':'existing best_constrained; identical weights to epoch_1 and best_unconstrained'})
    result={'schema_version':1,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'repository_root_at_freeze':str(ROOT),'path_base':'ECE-M202A-Project; ../ paths refer to its parent',
        'git':{'head':git('rev-parse','HEAD'),'branch':git('branch','--show-current'),
               'status_porcelain_v1':git('status','--porcelain=v1','--untracked-files=all').splitlines(),
               'tracked_diff':git('diff','--stat'),'staged_diff':git('diff','--cached','--stat'),
               'remotes':git('remote','-v')},
        'decision':{'primary':'V1.3 Round 1 seed 2026 full-training epoch 1',
             'authority':'explicit user final design decision after V1.3 report',
             'reason':'demonstrate unified deadline-aware REPORT/WAIT/REFINE; modest validation changes, no significant superiority claim',
             'prior_report_conclusions_preserved':True,'new_training_or_policy_evaluation':False,
             'internal_test_recordings_accessed':False,'reserved_public_data_accessed':False},
        'candidates':candidates,
        'comparators':{'original_V1':{'path':'output/controller_deadline_sweep/2000/training/best.pt','epoch':2,'seed':2026,
                          'no_retrieval_comparison':'explicitly mask REFINE for controlled ablation; historical unmasked V1 preserved'},
                      'historical_frozen_policies':protocol['policies'],
                      'V6_role_now':'refinement comparator, original 25% validation thresholds, all three seeds'},
        'parameters':{'observation_dim':61,'network':[61,128,128,3],'hidden':'ReLU','parameters':24835,
                      'actions':['REPORT','WAIT','REFINE'],'argmax_tie_order':[0,1,2],'score_margins':[0,0,0],
                      'deadline_ms':2000,'pcm_budget_bytes':9000,'request_samples':4096,'sample_rate_hz':16000,
                      'pcm_ring_samples':32000,'feature_stride_samples':1024,'first_feature_sample':4096,
                      'features_per_batch':5,'feature_dimensions':128,'wait_min_slack_ms':335,'refine_min_slack_ms':125,
                      'PCM_expiry_cushion_ms':100,'validation_mean_limit_ms':850,'validation_p95_limit_ms':1400,
                      'hysteresis_on':.5,'hysteresis_off':.3,'replacement_alpha':1,
                      'training_rho':.3499098716997137,'delay_coefficient':.005,'communication_coefficient':.05,
                      'training_protocol':'output/controller_v1_3/protocol.json','timing':protocol['timing']},
        'upstream':{'path':'cache/DESED_task','commit':subprocess.check_output(['git','-C',str(upstream),'rev-parse','HEAD'],text=True).strip(),
                    'status':subprocess.check_output(['git','-C',str(upstream),'status','--porcelain'],text=True).strip()},
        'environment':load['environment'],
        'unavailable_or_unverified':[{'item':'V1.3 streaming receiver policy adapter','status':'not implemented'},
                {'item':'V1 explicit REFINE-off switch in streaming CLI','status':'not exposed'},
                {'item':'Nano serial device','status':'none detected'},
                {'item':'course-software/zephyr at documented sibling path','status':'absent'},
                {'item':'Docker daemon/images','status':'client 29.8.2; sandbox socket permission denied, not verified'},
                {'item':'compiled stream firmware zephyr.bin and .config','status':'absent from current project build outputs'},
                {'item':'sustained/live-microphone learned-controller physical tests','status':'not performed'}],
        'review_scope':'Repository authored source/config/docs inventory plus parent handoff/controller reports; deployment path inspected in detail. Generated model arrays verified by hash and exact equality. Installed dependency trees, bulk experience shards and protected recordings are not a line-by-line review.',
        'artifacts':sorted(files.values(),key=lambda x:x['path'])}
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print('Saved',args.output,'artifacts',len(files),'untracked',sum(x['git_status']=='untracked' for x in files.values()),'ignored',sum(x['git_status']=='ignored' for x in files.values()))


if __name__=='__main__':main()
