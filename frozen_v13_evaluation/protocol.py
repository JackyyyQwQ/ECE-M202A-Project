"""Development-only parity checks, then a separate immutable evaluation seal."""
import datetime
import json
import platform
import subprocess

import numpy as np
import torch

from .core import *
from learned_controller_v1_3.common import Policy as OriginalV13
from streaming_integration.policies import FrozenNetwork


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def specs_and_plan():
    plan_path = ROOT / 'output/physical_test_review/final_evaluation_plan.json'
    assert sha(plan_path) == plan_path.with_suffix('.sha256').read_text().strip()
    plan = read(plan_path)
    old_path = ROOT / plan['legacy_protocol_path']
    assert sha(old_path) == plan['legacy_protocol_sha256']
    old = read(old_path)
    assert old == plan['legacy_protocol']
    for path, digest in old['frozen_inputs'].items():
        assert sha(ROOT / path) == digest, path
    specs = list(old['policies'])
    charges = dict(old['validation_overhead_p95_ms'])
    for added in plan['additional_policies']:
        assert verify_artifact(added['checkpoint']) == added['checkpoint_sha256']
        specs.append({**added, 'kind': 'v13'})
        charges[added['id']] = added['validation_overhead_p95_ms']
    return specs, plan, charges


def frozen():
    path = OUT / 'protocol.json'
    protocol = read(path)
    assert sha(path) == path.with_suffix('.sha256').read_text().strip()
    for p, digest in protocol['frozen_inputs'].items():
        assert sha(ROOT / p) == digest, ('Sealed input changed', p)
    assert sha(OUT / 'preflight.json') == protocol['preflight_sha256']
    return protocol


def preflight_and_seal():
    if (OUT / 'protocol.json').exists():
        return frozen()
    assert not (OUT / 'internal/access.json').exists() and not (OUT / 'public/access.json').exists()
    specs, plan, charges = specs_and_plan()
    records = read(ROOT / 'output/controller_v1/splits.json')['partitions']['validation']
    assert len(records) == 137
    runtime = Runtime(records, OUT / 'development_cache')
    assert runtime.timing == plan['timing'] if 'timing' in plan else runtime.timing == plan['legacy_protocol']['timing']
    saved = {s: read(ROOT / f'output/controller_v1_3/round1/full/{s}/epoch_1_validation.json') for s in SEEDS}
    byname = {r['filename']: r for r in records}
    chosen = {records[0]['filename'], records[1]['filename'], 'Y-8ju6V8B5Oc_40.000_50.000.wav',
              'YzY_7jujh3t4_300.000_310.000.wav'}
    for seed in SEEDS:
        chosen.add(next(r['filename'] for r in saved[seed]['clips'] if r['requests']))
        chosen.add(next(r['filename'] for r in saved[seed]['clips'] if not r['requests']))
    diagnostic = [byname[name] for name in sorted(chosen)]
    counters = {'full_validation_recordings_reproduced': 0, 'equivalent_state_action_checks': 0,
                'streaming_score_checks': 0, 'deterministic_repeat_checks': 0,
                'disabled_rollout_checks': 0, 'event_sed_eval_checks': 0,
                'legacy_policy_rollout_checks': 0, 'public_adapter_development_checks': 0,
                'post_refinement_states': 0, 'refine_unavailable_states': 0}
    import sed_eval
    for spec in [s for s in specs if s['kind'] == 'v13']:
        seed = spec['seed']; reference = {r['filename']: r for r in saved[seed]['clips']}
        original_model, _ = load_policy(ROOT / spec['checkpoint'])
        original = OriginalV13(original_model.model)
        streaming = FrozenNetwork('V1.3', seed)
        clips = []
        for j, record in enumerate(records):
            row, decisions = replay_one(runtime, record, spec)
            same(row, reference[record['filename']])
            counters['full_validation_recordings_reproduced'] += 1
            clips.append(row)
            for d in decisions:
                x = np.array(d['observation61'], np.float32); mask = np.array(d['mask'], bool)
                # The inference adapter is given only the causal vector and mask.
                class View:
                    def observation(self): return x.copy()
                    def mask(self): return mask.copy()
                    def __getattr__(self, name): raise AssertionError('Noncausal policy field: '+name)
                assert original(View()) == d['selected_action']
                assert streaming.select(x, mask) == d['selected_action']
                assert np.array_equal(streaming.last_scores, np.array(d['scores'], np.float32))
                counters['equivalent_state_action_checks'] += 1
                counters['streaming_score_checks'] += 1
                counters['post_refinement_states'] += d['refined'] >= 0
                counters['refine_unavailable_states'] += not mask[2]
            if record in diagnostic:
                repeat, _ = replay_one(runtime, record, spec); same(row, repeat)
                counters['deterministic_repeat_checks'] += 1
                off, ds = replay_one(runtime, record, spec, False)
                old = legacy.replay_one(runtime, record, OriginalV13(original_model.model, False))
                same(off, old)
                assert not off['requests'] and all(not d['mask'][2] for d in ds)
                counters['disabled_rollout_checks'] += 1
                event, pred, ref = legacy.event_counts(row['events'], runtime.labels[record['filename']], row['coverage_samples'])
                m = sed_eval.sound_event.EventBasedMetrics(list(legacy.CLASSES), t_collar=.2, percentage_of_length=.2)
                def entries(values):
                    return [dict(event_label=a,event_onset=b,event_offset=c) for a,b,c in values]
                m.evaluate(reference_event_list=entries(ref), estimated_event_list=entries(pred))
                assert [event[k] for k in ('tp','fp','fn')] == [sum(c[k] for c in m.class_wise.values()) for k in ('Ntp','Nfp','Nfn')]
                counters['event_sed_eval_checks'] += 1
            if (j+1) % 25 == 0:
                print('Development parity', seed, j+1, '/ 137', flush=True)
        write(OUT / 'development' / spec['id'] / 'nominal/result.json',
              {'policy': spec, 'summary': legacy.summarize(clips), 'clips': clips})
    for spec in [s for s in specs if s['kind'] != 'v13']:
        saved_old = read(ROOT / 'output/final_evaluation/validation_preflight' / spec['id'] / 'nominal/result.json')
        old_by_name = {r['filename']: r for r in saved_old['clips']}
        for record in records[:2]:
            row, _ = replay_one(runtime, record, spec)
            same(row, old_by_name[record['filename']]); counters['legacy_policy_rollout_checks'] += 1
    # Test the data-root/signature adapter on development audio, not public audio.
    from public_controller_evaluation.run import Runtime as PriorPublicRuntime
    mock = Runtime(diagnostic[:2], OUT/'public_adapter_development_cache', raw=data.RAW,
                   labels={r['filename']:runtime.labels[r['filename']] for r in diagnostic[:2]})
    for spec in [s for s in specs if s['kind'] == 'v13']:
        for record in diagnostic[:2]:
            a, _ = replay_one(mock, record, spec)
            b = next(r for r in saved[spec['seed']]['clips'] if r['filename'] == record['filename'])
            same(a, b); counters['public_adapter_development_checks'] += 1
    check = {'status': 'pass', 'completed_utc': now(), 'public_audio_accessed': False,
             'internal_test_accessed': False, 'diagnostic_records': diagnostic, **counters,
             'all_three_saved_validation_runs_exactly_reproduced': True,
             'thresholds_or_checkpoint_selection_changed': False}
    assert counters['post_refinement_states'] and counters['refine_unavailable_states']
    write(OUT/'preflight.json', check)
    # Freeze implementations and dependencies independently of historical seals.
    inputs = dict(plan['legacy_protocol']['frozen_inputs'])
    for p,h in read(ROOT/'output/controller_v1/provenance.json')['frozen_files'].items():
        assert sha(ROOT/p)==h;inputs[p]=h
    extra = [ROOT/'output/physical_test_review/final_evaluation_plan.json', ROOT.parent/'FINAL_EVALUATION_PLAN.md',
             ROOT.parent/'FINAL_DESIGN_FREEZE.json', ROOT.parent/'FINAL_DESIGN_FREEZE.sha256']
    extra += [ROOT/s['checkpoint'] for s in specs if 'checkpoint' in s]
    for name in ('frozen_v13_evaluation','learned_controller_v1','learned_controller_v1_3',
                 'learned_controller_v2','learned_controller_v5','learned_controller_v6',
                 'public_controller_evaluation'):
        extra += list((ROOT/name).glob('*.py'))
    extra += [ROOT/'streaming_integration/policies.py', ROOT/'scripts/fetch_public_eval.py']
    import os
    inputs.update({os.path.relpath(p,ROOT):sha(p) for p in extra})
    protocol = {**plan['legacy_protocol'], 'primary_learned_candidate': 'V1.3-R1-2026',
                'primary_contrasts': plan['primary_comparisons'],
                'primary_contrast': 'V1.3-R1-2026 versus V1-2000 REFINE-disabled; V1.3-R1-2026 on/off',
                'historical_protocol_sha256': plan['legacy_protocol_sha256'],
                'policies': specs, 'validation_overhead_p95_ms': charges,
                'public': {'primary':692,'sensitivity':688,'excluded_files':plan['public']['exclude']},
                'frozen_at_utc': now(), 'frozen_inputs':inputs, 'preflight_sha256':sha(OUT/'preflight.json'),
                'new_training':False, 'test_based_selection':False,
                'environment':{'python':platform.python_version(),'platform':platform.platform(),
                               'torch':torch.__version__,'numpy':np.__version__},
                'git_revision':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()}
    protocol['bootstrap'] = {**protocol['bootstrap'], 'secondary_multiplicity':
        'two predeclared seed-2026 contrasts; other policy/seed-family contrasts are secondary descriptive intervals, unadjusted'}
    write(OUT/'protocol.json',protocol)
    (OUT/'protocol.sha256').write_text(sha(OUT/'protocol.json')+'\n')
    print('SEALED BEFORE PROTECTED POPULATION ACCESS',protocol['frozen_at_utc'],flush=True)
    return frozen()
