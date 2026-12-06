"""Frozen, train-first diagnostic protocol; no training or threshold search."""
import datetime
import gzip
import json
from . import ROOT,OUT
from learned_controller_v1.data import sha,write_json
from learned_controller_v2.config import partitions,RHO,DEADLINE

read=lambda p:json.loads(p.read_text())
ALPHAS=(0.,.25,.5,.75,1.)
RULES=('first','distance','temporal','combined')


def records(part):
    assert part in ('train','validation')
    if part=='train':
        rows=read(ROOT/'output/controller_deadline_sweep/headroom_subset.json')['records']
        assert len(rows)==96 and all(r in partitions()['train'] for r in rows)
        return rows
    return partitions()['validation']


def specs():
    return [s for s in read(ROOT/'output/final_evaluation/protocol.json')['policies'] if s['kind'] in ('uncertainty','v5','v6')]


def setup():
    OUT.mkdir(parents=True,exist_ok=True)
    frozen=read(ROOT/'output/final_evaluation/protocol.json')
    for p,h in frozen['frozen_inputs'].items():assert sha(ROOT/p)==h,p
    protocol={'deadline_ms':2000,'pcm_budget_bytes':9000,'crop_samples':4096,'rho':RHO,
        'training_records':records('train'),'validation_records':records('validation'),
        'triggers':specs(),'rules':RULES,'alphas':ALPHAS,
        'candidate_set':'current through current+4, intersect already-arrived unreported frames and current-instant request legality',
        'distance':'max(0, 1 - minimum class distance to currently committed hysteresis thresholds / 0.15)',
        'temporal':'maximum absolute probability change across classes, from preceding same-prefix frame or previous received-prefix same frame when available',
        'combined':'0.5 * distance + 0.5 * temporal; earliest frame breaks ties',
        'pending':'continue frozen REPORT/WAIT until selected frame, recheck legal mask; cancel without retargeting if expired; no committed report revision',
        'blend':'(1-alpha)*original dequantized compact vector + alpha*existing chunk-normalized large CNN vector; one frame only',
        'B_positions':'every eligible V2 backbone position on training diagnostic subset; all alphas share candidate positions/crops/charges',
        'oracle':'exact pooled timely F1 over finite choices, Dinkelbach; labels/outcomes diagnostic only',
        'expansion_A':'family/rule mean timely F1 gain >=0.001 versus first; >=2/3 seeds nonnegative (single heuristic positive); each mean/p95 <=850/1400 ms; request-count difference <=max(1,5% of first)',
        'expansion_B':'partial alpha family mean gain >=0.001 versus alpha=1 at first-crossing positions, >=2/3 seeds nonnegative, mean F1 >=actual no-request backbone, each mean/p95 <=850/1400; alpha=0/1 as controls only',
        'validation':'only selected family/rule or family/alpha, all its seeds; no threshold/score adjustment after validation',
        'bootstrap':{'samples':2000,'seed':2026,'unit':'source-video group'},
        'frozen_inputs':frozen['frozen_inputs'],'internal_protocol_sha256':sha(ROOT/'output/final_evaluation/protocol.json'),
        'public_and_internal_test':'not evaluated; only existing requested report and immutable hashes inspected'}
    protocol=json.loads(json.dumps(protocol))
    path=OUT/'protocol.json'
    if path.exists():assert read(path)==protocol
    else:
        write_json(path,protocol)
        write_json(OUT/'started.json',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'protocol_sha256':sha(path)})
    if not (OUT/'preserved_before.json').exists():
        from final_evaluation.protocol import preservation_manifest
        manifest=preservation_manifest()
        for folder in ('firmware','receiver','final_evaluation','public_controller_evaluation','streaming_integration','output/final_evaluation','output/public_controller_evaluation','output/hardware_integration'):
            for p in (ROOT/folder).rglob('*'):
                if p.is_file() and '__pycache__' not in p.parts:manifest[str(p.relative_to(ROOT.parent))]=sha(p)
        for name in ('P13-handoff.md','Project_Progress_feasibility-checkpoint_2026-12-03.md','Controller_Final_Evaluation.md','Controller_Public_Evaluation.md'):
            p=ROOT.parent/name
            if p.exists():manifest[name]=sha(p)
        write_json(OUT/'preserved_before.json',manifest)
    return protocol


def preserve():
    old=read(OUT/'preserved_before.json')
    for p,h in old.items():assert sha(ROOT.parent/p)==h,p
    write_json(OUT/'preservation_audit.json',{'status':'pass','previous_files':len(old)})


def save_gzip(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    with gzip.open(temp,'wt') as f:json.dump(data,f,allow_nan=False)
    temp.replace(path)


def load_gzip(path):
    with gzip.open(path,'rt') as f:return json.load(f)
