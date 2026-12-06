"""Exact one-request complete-rollout tables; no test recordings are accepted."""
import gzip
import json
import time
from pathlib import Path
import numpy as np
from learned_controller_v1.core import Environment, utility
from learned_controller_v1.data import sha, write_json
from learned_controller_v1.evaluate import clip_result, aggregate
from score_usb_traces import score
from replay_controller_eval import usb_bytes, PCM_COUNT
from .config import CONFIG, DEADLINE, RHO, OUT, read, log, partitions


def finish_result(env, record, action_sequence, controller_times=()):
    result = clip_result(record, env.trace(), env.delays, env.actions, env.bytes,
                         env.labels, DEADLINE, controller_times, env.invalid_requests, env.reward_sum)
    counts = result['metrics']['timely_boundary']
    extra = float(sum(max(0., t - env.report_time(i)) for i, t in enumerate(env.times)))
    boundary = utility(counts, RHO) - env.initial_utility
    full_return = boundary - .02 * extra / 320 - .05 * env.bytes / 9000
    assert np.isclose(full_return, env.reward_sum, rtol=0, atol=1e-8)
    assert np.isclose(boundary, env.boundary_sum, rtol=0, atol=1e-8)
    assert dict(score(env.trace(), env.labels, DEADLINE)['timely_boundary'][0]) == dict(env.counts)
    assert len(env.requests) <= 1 and env.bytes <= 9000 and env.invalid_requests == 0
    assert np.all(np.diff(env.times) >= 0)
    result.update(return_value=float(full_return), initial_utility=env.initial_utility,
                  boundary_return=float(boundary), extra_delay_sum_ms=extra,
                  delay_cost=.02 * extra / 320, byte_cost=.05 * env.bytes / 9000,
                  finalization_ms=list(env.times), action_sequence=action_sequence)
    return result


def replay(runtime, records, policy, overhead_ms=0.):
    clips = []
    for record in records:
        with runtime.clip(record) as clip:
            env = Environment(clip, runtime.labels[record['filename']], runtime.timing, DEADLINE, RHO)
            actions, durations = [], []
            while not env.done:
                start = time.perf_counter_ns()
                action = policy(env.observation(), env.mask())
                durations.append((time.perf_counter_ns() - start) / 1e6)
                env.step(action, overhead_ms=overhead_ms)
                actions.append(action)
            clips.append(finish_result(env, record, actions, durations))
    return {'summary': aggregate(clips, DEADLINE), 'clips': clips,
            'charged_observation_selection_ms': overhead_ms}


def generate_one(runtime, record, backbone):
    start = time.monotonic()
    states, masks, histories, snapshots, actions, clocks, prefixes, intervals = [], [], [], [], [], [], [], []
    durations = []
    with runtime.clip(record) as clip:
        env = Environment(clip, runtime.labels[record['filename']], runtime.timing, DEADLINE, RHO)
        # Payload alone is already too large for two requests; eligibility also needs 9000 remaining.
        assert 2 * (2 * PCM_COUNT) > 9000
        while not env.done:
            tick = time.perf_counter_ns()
            state, mask = env.observation(), env.mask()
            action = backbone(state, mask)
            durations.append((time.perf_counter_ns() - tick) / 1e6)
            assert action in (0, 1) and mask[action]
            states.append(state); masks.append(mask); histories.append(env.history_id())
            snapshots.append(env.snapshot() if mask[2] else None)
            clocks.append(env.now); prefixes.append([env.arrived, env.refined]); intervals.append(env.interval())
            actions.append(action)
            env.step(action)
        baseline = finish_result(env, record, actions, durations)
        outcomes = []
        candidates = np.flatnonzero(np.asarray(masks)[:, 2])
        changed = 0
        for frame in candidates:
            env.restore(snapshots[frame])
            assert env.history_id() == histories[frame]
            assert np.array_equal(env.observation(), states[frame])
            assert env.mask()[2]
            first, available, _ = env.interval()
            charge = usb_bytes(int(frame), first)
            assert available and 8192 <= charge <= 9000
            branch_actions = list(actions[:frame]) + [2]
            env.step(2)
            assert env.bytes == charge and not env.mask()[2]
            while not env.done:
                action = backbone(env.observation(), env.mask())
                branch_actions.append(action)
                env.step(action)
                assert not env.mask()[2]
            result = finish_result(env, record, branch_actions)
            assert result['finalization_ms'][:frame] == baseline['finalization_ms'][:frame]
            result['candidate_frame'] = int(frame)
            result['g'] = result['return_value'] - baseline['return_value']
            result['boundary_gain'] = result['boundary_return'] - baseline['boundary_return']
            result['incremental_delay_cost'] = result['delay_cost'] - baseline['delay_cost']
            different = sum(a != b for a, b in zip(actions[frame+1:], branch_actions[frame+1:]))
            result['changed_later_backbone_actions'] = different
            changed += different > 0
            outcomes.append(result)
    arrays = {'state': np.asarray(states, np.float32), 'mask': np.asarray(masks, bool),
              'history': np.asarray(histories, np.uint64), 'base_action': np.asarray(actions, np.int32),
              'frame': np.arange(len(states), dtype=np.int32), 'before_ms': np.asarray(clocks),
              'prefix': np.asarray(prefixes, np.int32), 'budget_before': np.full(len(states), 9000, np.int32),
              'pcm_first': np.asarray([x[0] for x in intervals], np.int32),
              'pcm_available': np.asarray([x[1] for x in intervals], bool),
              'pcm_lifetime_ms': np.asarray([x[2] for x in intervals]),
              'candidate_frame': candidates.astype(np.int32),
              'g': np.asarray([r['g'] for r in outcomes], np.float64)}
    table = {'record': record, 'baseline': baseline, 'outcomes': outcomes,
             'seconds': time.monotonic() - start, 'candidates': len(outcomes),
             'branches_changing_later_backbone_actions': changed}
    return arrays, table


def table_paths(partition, record):
    assert partition in ('train', 'validation')
    folder = OUT / 'tables' / partition
    return folder / (record['filename'] + '.npz'), folder / (record['filename'] + '.json.gz')


def load_table(partition, record):
    npz, path = table_paths(partition, record)
    with np.load(npz) as data:
        arrays = {k: data[k] for k in data.files}
    with gzip.open(path, 'rt') as f:
        table = json.load(f)
    assert table['arrays_sha256'] == sha(npz)
    assert table['record'] == record
    assert table['protocol_sha256'] == sha(OUT / 'protocol.json')
    return arrays, table


def generate(runtime, records, backbone, partition):
    allowed = {r['filename']: r for r in partitions()[partition]}
    assert all(allowed.get(r['filename']) == r for r in records)
    total = 0; seconds = 0.
    for j, record in enumerate(records):
        npz, path = table_paths(partition, record)
        if npz.exists() and path.exists():
            _, table = load_table(partition, record)
        else:
            arrays, table = generate_one(runtime, record, backbone)
            npz.parent.mkdir(parents=True, exist_ok=True)
            temp = npz.with_suffix('.tmp.npz')
            np.savez_compressed(temp, **arrays); temp.replace(npz)
            table.update(arrays_sha256=sha(npz), protocol_sha256=sha(OUT / 'protocol.json'))
            temp = path.with_suffix('.tmp')
            with gzip.open(temp, 'wt') as f:
                json.dump(table, f, allow_nan=False)
            temp.replace(path)
        total += table['candidates']; seconds += table['seconds']
        if (j+1) % 5 == 0 or j+1 == len(records):
            log(f'tables {partition}: {j+1}/{len(records)}, {total} candidates, cumulative generation {seconds:.1f}s')
    return {'recordings': len(records), 'candidates': total, 'generation_seconds': seconds}


def load_tables(partition, records):
    return [load_table(partition, record) for record in records]


def select_outcome(arrays, table, scores=None, threshold=None):
    if threshold is None:
        return table['baseline'], None
    chosen = np.flatnonzero(np.asarray(scores) > threshold)
    if not len(chosen):
        return table['baseline'], None
    row = int(chosen[0])
    return table['outcomes'][row], row


def evaluate_lookup(tables, score_list=None, threshold=None):
    clips, choices = [], []
    for index, (arrays, table) in enumerate(tables):
        outcome, row = select_outcome(arrays, table, None if score_list is None else score_list[index], threshold)
        clips.append(outcome)
        choices.append({'filename': table['record']['filename'], 'row': row,
                        'frame': None if row is None else int(arrays['candidate_frame'][row]),
                        'gain': 0. if row is None else float(arrays['g'][row])})
    return {'summary': aggregate(clips, DEADLINE), 'clips': clips, 'choices': choices}
