"""Adapters around the unchanged replay and frozen controller implementations."""
import json
import shutil
import time
from collections import Counter, defaultdict

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from . import ROOT, OUT
from learned_controller_v1 import data as audio_data
from learned_controller_v1.core import Environment, baseline_action
from learned_controller_v1.evaluate import clip_result, aggregate
from learned_controller_v1.train import load_policy
from learned_controller_v2.config import CHECKPOINT
from learned_controller_v2.policy import Backbone
from learned_controller_v5.common import Model as V5Model, Policy as V5Policy
from learned_controller_v6.features import Gate as V6Gate
from learned_controller_v6.train import load_model as load_v6
from usb_detect import CLASSES

DEADLINE = 2000
SEEDS = [2026, 2027, 2028]
read = lambda p: json.loads(p.read_text())
write = audio_data.write_json
sha = audio_data.sha


class IsolatedRuntime(audio_data.FrozenRuntime):
    """Copy-on-write inference caches; all old cached trajectories stay untouched."""
    def clip(self, record):
        source = ROOT / 'cache/controller_v1' / (record['filename'] + '.pkl')
        destination = OUT / 'cache' / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists() and source.exists():
            shutil.copy2(source, destination)
        original = audio_data.CACHE
        try:
            audio_data.CACHE = destination.parent
            return audio_data.Clip(self, record)
        finally:
            audio_data.CACHE = original


def policy_specs():
    rows = [
        {'id': 'REPORT', 'kind': 'report'},
        {'id': 'Fixed-WAIT', 'kind': 'lookahead-one-batch'},
        {'id': 'Guarded-no-PCM', 'kind': 'guarded'},
        {'id': 'Uncertainty-REFINE', 'kind': 'uncertainty', 'threshold': .15},
        {'id': 'V1-2000', 'kind': 'v1', 'checkpoint': str(CHECKPOINT.relative_to(ROOT))},
    ]
    for seed in SEEDS:
        path = ROOT / f'output/controller_v5/accuracy/{seed}/best_constrained.pt'
        saved = torch.load(path, map_location='cpu', weights_only=False)
        rows.append({'id': f'V5-{seed}', 'kind': 'v5', 'seed': seed,
                     'checkpoint': str(path.relative_to(ROOT)), 'epoch': saved['epoch'],
                     'threshold': saved['threshold'], 'selection': 'original V5 constrained validation selector'})
    for seed in SEEDS:
        folder = ROOT / f'output/controller_v6/V6-3/{seed}'
        saved = read(folder / 'controller_results.json')
        rows.append({'id': f'V6-3-{seed}', 'kind': 'v6', 'seed': seed,
                     'checkpoint': str((folder / 'best.pt').relative_to(ROOT)),
                     'epoch': saved['selected_epoch'], 'threshold': saved['traffic']['0.25']['threshold'],
                     'selection': 'existing V6-3 25% validation traffic operating point'})
    for row in rows:
        if 'checkpoint' in row:
            row['checkpoint_sha256'] = sha(ROOT / row['checkpoint'])
    return rows


def make_policy(spec, allow_refine=True):
    kind = spec['kind']
    if kind in ('report', 'lookahead-one-batch', 'guarded'):
        return lambda env: baseline_action(env, 'adaptive-no-pcm' if kind == 'guarded' else kind,
                                          guard=200 if kind == 'guarded' else 0)
    if kind == 'v1':
        original, _ = load_policy(ROOT / spec['checkpoint'])
        def v1(env):
            mask = env.mask()
            if not allow_refine:
                mask[2] = False
            return original(env.observation(), mask)
        return v1
    backbone = Backbone()
    if kind == 'uncertainty':
        return V5Policy(backbone, threshold=spec['threshold'], kind='uncertainty', allow_refine=allow_refine)
    if kind == 'v5':
        saved = torch.load(ROOT / spec['checkpoint'], map_location='cpu', weights_only=False)
        model = V5Model()
        model.load_state_dict(saved['model'])
        return V5Policy(backbone, model, spec['threshold'], allow_refine=allow_refine)
    if kind == 'v6':
        model, _ = load_v6((ROOT / spec['checkpoint']).parent)
        return V6Gate('V6-3', model, spec['threshold'] if allow_refine else None, backbone)
    raise ValueError(kind)


def event_counts(events, labels, coverage):
    """Supplementary offline event score on the observed, clipped interval.

    Closing an active interval at coverage end is for this score only. It adds
    no online offset boundary and does not change boundary/deadline scoring.
    """
    start, end = np.asarray(coverage) / 16000
    predicted, opened = [], {}
    for event in events:
        label, stamp = event['event'], event['audio_sample'] / 16000
        if event['boundary'] == 'onset':
            assert label not in opened
            opened[label] = max(start, stamp)
        else:
            assert label in opened
            onset = opened.pop(label)
            if stamp > onset:
                predicted.append((label, onset, min(end, stamp)))
    for label, onset in opened.items():
        if end > onset:
            predicted.append((label, onset, end))
    reference = [(label, max(start, onset), min(end, offset))
                 for label, onset, offset in labels if onset < end and offset > start]
    per_class = {}
    for label in CLASSES:
        p = [x[1:] for x in predicted if x[0] == label]
        r = [x[1:] for x in reference if x[0] == label]
        invalid = len(p) + len(r) + 1
        cost = np.full((len(p), len(r)), float(invalid))
        for i, (on, off) in enumerate(p):
            for j, (ron, roff) in enumerate(r):
                if abs(on - ron) <= .2 and abs(off - roff) <= max(.2, .2 * (roff - ron)):
                    cost[i, j] = 0.
        i, j = linear_sum_assignment(cost)
        tp = int((cost[i, j] < invalid).sum())
        per_class[label] = {'tp': tp, 'fp': len(p) - tp, 'fn': len(r) - tp}
    counts = {k: sum(x[k] for x in per_class.values()) for k in ('tp', 'fp', 'fn')}
    return {**counts, 'micro_f1': f1(counts), 'per_class': per_class,
            'coverage_end_closed_predictions': len(opened)}, predicted, reference


def f1(counts):
    if isinstance(counts, dict):
        counts = [counts[k] for k in ('tp', 'fp', 'fn')]
    tp, fp, fn = np.asarray(counts, dtype=float)
    return float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.


def communication(clip, requests, timing):
    n = len(clip.batches)
    payload = 640 * n
    # Exact feature headers are not retained by replay. Use the existing
    # calibrated schedule and continuous capture estimate for ASCII lengths.
    header = 0
    for b in range(n):
        ready = round(timing['first_arrival_ms'] - 6 + b * timing['batch_interval_ms'])
        captured = min(len(clip.pcm), int(ready * 16))
        header += len(f'FEAT {4096 + b * 5120} {captured} {ready} 640\n')
    control = len('PCM STREAM\n') + len('PCM STREAM_END PASS\n')
    return {'compact_payload_bytes': payload, 'compact_header_bytes_estimate': header,
            'stream_control_bytes': control, 'compact_stream_wire_bytes_estimate': payload + header + control,
            'pcm_payload_bytes': 8192 * len(requests)}


def summarize(clips):
    result = aggregate(clips, DEADLINE)
    counts = {k: sum(r['metrics']['event'][k] for r in clips) for k in ('tp', 'fp', 'fn')}
    by_class = {c: {k: sum(r['metrics']['event']['per_class'][c][k] for r in clips)
                    for k in ('tp', 'fp', 'fn')} for c in CLASSES}
    result['event'] = {**counts, 'micro_f1': f1(counts),
                       'macro_f1': float(np.mean([f1(c) for c in by_class.values()])), 'per_class': by_class}
    for key in ('compact_payload_bytes', 'compact_header_bytes_estimate', 'stream_control_bytes',
                'compact_stream_wire_bytes_estimate', 'pcm_payload_bytes', 'total_wire_bytes_estimate'):
        result[key] = sum(r[key] for r in clips)
    result['requests'] = sum(len(r['requests']) for r in clips)
    result['request_fraction'] = result['requests'] / len(clips)
    result['latency_feasible'] = result['mean_frame_delay_ms'] <= 850 and result['p95_frame_delay_ms'] <= 1400
    return result


def replay_one(runtime, record, policy, overhead=0.):
    with runtime.clip(record) as clip:
        env = Environment(clip, runtime.labels[record['filename']], runtime.timing, DEADLINE, rewards=False)
        actions, durations = [], []
        while not env.done:
            tick = time.perf_counter_ns()
            action = policy(env)
            durations.append((time.perf_counter_ns() - tick) / 1e6)
            assert env.mask()[action], (record['filename'], env.frame, action)
            env.step(action, overhead_ms=overhead)
            actions.append(action)
        row = clip_result(record, env.trace(), env.delays, env.actions, env.bytes, env.labels,
                          DEADLINE, durations, env.invalid_requests)
        row.update(finalization_ms=env.times, action_sequence=actions)
        row['metrics']['event'], _, _ = event_counts(env.events, env.labels, row['coverage_samples'])
        row.update(communication(clip, env.requests, runtime.timing))
        row['total_wire_bytes_estimate'] = row['compact_stream_wire_bytes_estimate'] + env.bytes
        assert len(env.requests) <= 1 and env.bytes <= 9000
        assert np.all(np.diff(env.times) >= 0)
        return row


def run_policy(runtime, records, spec, split, allow_refine=True, overhead=0.):
    mode = 'nominal' if allow_refine else 'no_refine'
    if overhead:
        mode += '_overhead'
    folder = OUT / split / spec['id'] / mode
    policy = make_policy(spec, allow_refine)
    clips = []
    for i, record in enumerate(records):
        path = folder / 'clips' / (record['filename'] + '.json')
        if path.exists():
            row = read(path)
        else:
            row = replay_one(runtime, record, policy, overhead)
            write(path, row)
        clips.append(row)
        if (i + 1) % 50 == 0:
            print(time.strftime('%H:%M:%S'), split, spec['id'], mode, i + 1, '/', len(records), flush=True)
    result = {'policy': spec, 'allow_refine': allow_refine, 'charged_controller_ms': overhead,
              'summary': summarize(clips), 'clips': clips}
    write(folder / 'result.json', result)
    return result
