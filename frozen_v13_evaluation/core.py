"""Inference-only extension using the unchanged calibrated environment and scorers."""
import contextlib
import csv
import gzip
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from . import ROOT, OUT
from final_evaluation import core as legacy
from learned_controller_v1 import data
from learned_controller_v1.core import Environment
from learned_controller_v1.train import load_policy
from learned_controller_v1.evaluate import clip_result
from streaming_integration.policies import verify_artifact

read, write, sha = legacy.read, legacy.write, legacy.sha
SEEDS = [2026, 2027, 2028]
OPTIONAL = ('v1', 'v5', 'v6', 'uncertainty', 'v13')


def labels_for(records):
    allowed = {r['filename'] for r in records}
    labels = {n: [] for n in allowed}
    with (data.RAW / 'validation.tsv').open() as f:
        for row in csv.DictReader(f, delimiter='\t'):
            if row['filename'] in allowed and row['event_label']:
                labels[row['filename']].append((row['event_label'], float(row['onset']), float(row['offset'])))
    return labels


class Runtime(data.FrozenRuntime):
    """Allowed-record enforcement and copy-on-write caches in the new output root."""
    def __init__(self, records, cache, raw=None, labels=None):
        self.allowed = {r['filename']: r for r in records}
        selected = labels_for(records) if labels is None else labels
        old = data.annotations
        try:
            data.annotations = lambda: selected
            super().__init__()
        finally:
            data.annotations = old
        self.raw = Path(raw) if raw is not None else data.RAW
        self.cache = Path(cache)
        self.public = raw is not None
        if self.public:
            import hashlib
            # Match the existing public adapter's cache identity exactly.
            self.signature = hashlib.sha256((self.signature + str(self.raw.resolve())).encode()).hexdigest()

    def clip(self, record):
        assert record == self.allowed.get(record['filename']), 'Record outside declared population'
        destination = self.cache / (record['filename'] + '.pkl')
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists() and not self.public:
            for folder in ['output/controller_v1_3/cache', 'output/final_evaluation/cache', 'cache/controller_v1']:
                source = ROOT / folder / destination.name
                if source.exists():
                    shutil.copy2(source, destination)
                    break
        previous_raw, previous_cache = data.RAW, data.CACHE
        try:
            data.RAW, data.CACHE = self.raw, self.cache
            return data.Clip(self, record)
        finally:
            data.RAW, data.CACHE = previous_raw, previous_cache


class V13Policy:
    """Exactly the existing frozen online network and masked argmax."""
    def __init__(self, spec, allow_refine=True):
        assert verify_artifact(spec['checkpoint']) == spec['checkpoint_sha256']
        self.original, saved = load_policy(ROOT / spec['checkpoint'])
        assert saved['seed'] == spec['seed'] and saved['epoch'] == 1
        assert saved['config']['network'] == [61, 128, 128, 3]
        self.original.model.requires_grad_(False)
        self.allow_refine = allow_refine

    def __call__(self, env):
        x, mask = env.observation(), env.mask()
        if not self.allow_refine:
            mask[2] = False
        return self.original(x, mask)


def make_policy(spec, allow_refine=True):
    if spec['kind'] == 'v13':
        return V13Policy(spec, allow_refine)
    return legacy.make_policy(spec, allow_refine)


def modes(spec, protocol):
    yield 'nominal', True, 0.
    yield 'nominal_overhead', True, protocol['validation_overhead_p95_ms'][spec['id']]
    if spec['kind'] in OPTIONAL:
        yield 'no_refine', False, 0.


def replay_one(runtime, record, spec, allow_refine=True, overhead=0., decision_path=None):
    policy = make_policy(spec, allow_refine)
    with runtime.clip(record) as clip:
        env = Environment(clip, runtime.labels[record['filename']], runtime.timing, 2000, rewards=False)
        decisions, durations, actions = [], [], []
        while not env.done:
            tick = time.perf_counter_ns()
            action = policy(env)
            durations.append((time.perf_counter_ns() - tick) / 1e6)
            # Diagnostic copies below are outside measured policy CPU. They do not
            # consume modeled time or change state. Only the predeclared charge does.
            x, mask = env.observation(), env.mask()
            if not allow_refine:
                mask[2] = False
            assert mask[action]
            q = None
            if spec['kind'] == 'v13':
                with torch.inference_mode():
                    q = policy.original.model(torch.from_numpy(x)).numpy().tolist()
            decision = {'frame': env.frame, 'now_ms': env.now, 'arrived': env.arrived,
                        'refined': env.refined, 'pcm_bytes_before': env.bytes,
                        'observation61': x.tolist(), 'mask': mask.tolist(), 'scores': q,
                        'selected_action': action}
            _, _, _, _, info = env.step(action, overhead_ms=overhead)
            decision.update(executed_action=info['actual_action'], finalization_ms=info['finalization_ms'],
                            pcm_charge=info['pcm_charge'])
            decisions.append(decision); actions.append(action)
        row = clip_result(record, env.trace(), env.delays, env.actions, env.bytes, env.labels,
                          2000, durations, env.invalid_requests)
        row.update(finalization_ms=env.times, action_sequence=actions)
        row['metrics']['event'], _, _ = legacy.event_counts(env.events, env.labels, row['coverage_samples'])
        row.update(legacy.communication(clip, env.requests, runtime.timing))
        row['total_wire_bytes_estimate'] = row['compact_stream_wire_bytes_estimate'] + env.bytes
        assert len(env.requests) <= 1 and env.bytes <= 9000 and np.all(np.diff(env.times) >= 0)
        if decision_path is not None:
            decision_path.parent.mkdir(parents=True, exist_ok=True)
            assert not decision_path.exists()
            with gzip.open(decision_path, 'wt') as f:
                json.dump(decisions, f, allow_nan=False)
            row['decision_trace'] = str(decision_path.relative_to(ROOT))
            row['decision_trace_sha256'] = sha(decision_path)
        return row, decisions


def same(a, b):
    for key in ('filename', 'events', 'requests', 'action_sequence', 'finalization_ms', 'delays_ms', 'pcm_bytes'):
        assert json.dumps(a[key], sort_keys=True) == json.dumps(b[key], sort_keys=True), (a['filename'], key)
    for metric in ('boundary', 'timely_boundary'):
        for key in ('tp', 'fp', 'fn'):
            assert a['metrics'][metric][key] == b['metrics'][metric][key]


def run_policy(runtime, records, spec, population, mode, allow_refine, overhead):
    folder = OUT / population / 'replays' / spec['id'] / mode
    complete = folder / 'result.json'
    if complete.exists():
        value = read(complete)
        assert value['policy'] == spec and value['charged_controller_ms'] == overhead
        assert value['allow_refine'] == allow_refine
        assert [r['filename'] for r in value['clips']] == [r['filename'] for r in records]
        return value
    clips = []
    for i, record in enumerate(records):
        path = folder / 'clips' / (record['filename'] + '.json')
        decision_path = folder / 'decisions' / (record['filename'] + '.json.gz')
        if path.exists():
            row = read(path)
            assert sha(ROOT / row['decision_trace']) == row['decision_trace_sha256']
        else:
            row, _ = replay_one(runtime, record, spec, allow_refine, overhead, decision_path)
            write(path, row)
        clips.append(row)
        if (i+1) % 25 == 0:
            print(time.strftime('%H:%M:%S'), population, spec['id'], mode, i+1, '/', len(records), flush=True)
    result = {'policy': spec, 'allow_refine': allow_refine, 'charged_controller_ms': overhead,
              'summary': legacy.summarize(clips), 'clips': clips}
    write(complete, result)
    return result
