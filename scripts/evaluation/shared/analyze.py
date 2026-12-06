"""Predeclared paired source-group statistics and retrospective request diagnostics."""
import csv
import datetime

from .core import *

METRICS = ['timely_f1', 'boundary_f1', 'event_f1', 'mean_delay_ms', 'p95_delay_ms',
           'pcm_bytes_per_recording', 'total_wire_bytes_per_recording']


def group_bootstrap(result, groups, multiplicity):
    """Pooled counts and exact pooled-frame quantiles in each group draw."""
    gindex = {g: i for i, g in enumerate(groups)}
    g = len(groups)
    clips = result['clips']
    count = np.zeros(g)
    frames = np.zeros(g)
    delay_sum = np.zeros(g)
    pcm = np.zeros(g)
    wire = np.zeros(g)
    counts = {m: np.zeros((g, 3)) for m in ('timely_boundary', 'boundary', 'event')}
    values = np.unique(np.concatenate([r['delays_ms'] for r in clips]))
    histogram = np.zeros((g, len(values)), dtype=np.float64)
    for row in clips:
        i = gindex[row['source_id']]
        count[i] += 1
        frames[i] += len(row['delays_ms'])
        delay_sum[i] += sum(row['delays_ms'])
        pcm[i] += row['pcm_bytes']
        wire[i] += row['total_wire_bytes_estimate']
        histogram[i] += np.bincount(np.searchsorted(values, row['delays_ms']), minlength=len(values))
        for m in counts:
            counts[m][i] += [row['metrics'][m][k] for k in ('tp', 'fp', 'fn')]
    # Include the original population as the first row, then bootstrap draws.
    w = np.vstack((np.ones(g), multiplicity))
    output = np.zeros((len(w), len(METRICS)))
    for j, m in enumerate(counts):
        t, p, n = (w @ counts[m]).T
        output[:, j] = np.divide(2*t, 2*t+p+n, out=np.zeros_like(t), where=2*t+p+n > 0)
    output[:, 3] = (w @ delay_sum) / (w @ frames)
    output[:, 5] = (w @ pcm) / (w @ count)
    output[:, 6] = (w @ wire) / (w @ count)
    for lo in range(0, len(w), 128):
        weights = w[lo:lo+128]
        cumulative = np.cumsum(weights @ histogram, axis=1)
        rank = .95 * (weights @ frames - 1)
        left, right = np.floor(rank), np.ceil(rank)
        il = np.argmax(cumulative > left[:, None], axis=1)
        ir = np.argmax(cumulative > right[:, None], axis=1)
        output[lo:lo+len(weights), 4] = values[il] + (rank-left) * (values[ir]-values[il])
    s = result['summary']
    assert np.isclose(output[0, 0], s['timely_boundary']['micro_f1'])
    assert np.isclose(output[0, 3], s['mean_frame_delay_ms'])
    assert np.isclose(output[0, 4], s['p95_frame_delay_ms'])
    return output


def intervals(values):
    return {metric: {'point': float(values[0, j]), 'low': float(np.quantile(values[1:, j], .025)),
                     'high': float(np.quantile(values[1:, j], .975))} for j, metric in enumerate(METRICS)}


def useful_requests(on, off):
    totals = np.array([on['summary']['timely_boundary'][k] for k in ('tp', 'fp', 'fn')])
    train = np.array(read(ROOT / 'output/controller_v6/label_reference.json')['counts'])
    rows = []
    for a, b in zip(on['clips'], off['clips']):
        assert a['filename'] == b['filename']
        assert not b['requests']
        if not a['requests']:
            continue
        delta = np.array([a['metrics']['timely_boundary'][k] - b['metrics']['timely_boundary'][k]
                          for k in ('tp', 'fp', 'fn')])
        gain = f1(totals) - f1(totals-delta)
        train_gain = f1(train+delta) - f1(train)
        rows.append({'filename': a['filename'], 'request': a['requests'][0], 'delta_counts': delta.tolist(),
                     'pooled_test_f1_gain': gain, 'useful': gain > 1e-12,
                     'training_reference_f1_gain': train_gain, 'positive_training_reference': train_gain > 1e-12})
    n = len(rows)
    return {'requests': n, 'useful': sum(r['useful'] for r in rows),
            'harmful': sum(r['pooled_test_f1_gain'] < -1e-12 for r in rows),
            'neutral': sum(abs(r['pooled_test_f1_gain']) <= 1e-12 for r in rows),
            'precision': sum(r['useful'] for r in rows)/n if n else None,
            'training_reference_precision': sum(r['positive_training_reference'] for r in rows)/n if n else None,
            'rows': rows}


def main():
    protocol = read(OUT / 'protocol.json')
    assert (OUT / 'replays_complete.json').exists()
    specs = protocol['policies']
    results, overhead, disabled = {}, {}, {}
    for spec in specs:
        name = spec['id']
        results[name] = read(OUT / 'test' / name / 'nominal/result.json')
        overhead[name] = read(OUT / 'test' / name / 'nominal_overhead/result.json')
        if spec['kind'] in ('v1', 'v5', 'v6', 'uncertainty'):
            disabled[name] = read(OUT / 'test' / name / 'no_refine/result.json')
    names = [r['filename'] for r in results['REPORT']['clips']]
    groups = sorted({r['source_id'] for r in results['REPORT']['clips']})
    rng = np.random.default_rng(2026)
    draws = rng.integers(len(groups), size=(2000, len(groups)))
    multiplicity = np.array([np.bincount(d, minlength=len(groups)) for d in draws], dtype=float)
    np.savez_compressed(OUT / 'bootstrap_draws.npz', groups=groups, draws=draws)
    samples, diagnostics, summary = {}, {}, {}
    for name, result in results.items():
        assert [r['filename'] for r in result['clips']] == names
        samples[name] = group_bootstrap(result, groups, multiplicity)
        row = {'summary': result['summary'], 'confidence_intervals': intervals(samples[name]),
               'overhead': overhead[name]['summary'], 'charged_controller_ms': protocol['validation_overhead_p95_ms'][name]}
        if name in disabled:
            off = disabled[name]
            sample_off = group_bootstrap(off, groups, multiplicity)
            row['no_refine'] = off['summary']
            row['refine_on_minus_off'] = intervals(samples[name] - sample_off)
            row['useful_requests'] = useful_requests(result, off)
            write(OUT / 'request_diagnostics' / f'{name}.json', row['useful_requests'])
            # The gates' ablations must equal the masked V1 backbone exactly.
            if name != 'V1-2000':
                for a, b in zip(off['clips'], disabled['V1-2000']['clips']):
                    for key in ('events', 'requests', 'action_sequence', 'finalization_ms', 'pcm_bytes'):
                        assert a[key] == b[key], (name, a['filename'], key)
            if name == 'V1-2000':
                samples['Backbone-no-REFINE'] = sample_off
        summary[name] = row
        print('Analyzed', name, flush=True)
    for family, ids in [('V5-mean', [f'V5-{s}' for s in SEEDS]), ('V6-3-mean', [f'V6-3-{s}' for s in SEEDS])]:
        samples[family] = np.mean([samples[name] for name in ids], axis=0)
        summary[family] = {'seeds': ids, 'confidence_intervals': intervals(samples[family]),
                           'seed_sample_sd': {m: float(np.std([samples[n][0,j] for n in ids], ddof=1)) for j,m in enumerate(METRICS)},
                           'definition': 'equal-weight mean of individual policy metrics, not an ensemble'}
    contrasts = {}
    for name in [*results, 'V5-mean', 'V6-3-mean']:
        contrasts[name] = {base: intervals(samples[name]-samples[base])
                           for base in ['REPORT', 'Guarded-no-PCM', 'Backbone-no-REFINE', 'Uncertainty-REFINE']}
    contrasts['V6-3-mean']['V5-mean'] = intervals(samples['V6-3-mean']-samples['V5-mean'])
    np.savez_compressed(OUT / 'bootstrap_statistics.npz', **samples)
    write(OUT / 'comparison.json', {'policies': summary, 'paired_contrasts': contrasts,
                                  'primary_contrast': contrasts['V6-3-mean']['Backbone-no-REFINE'],
                                  'groups': len(groups), 'recordings': len(names), 'samples': 2000, 'seed': 2026})
    rows = []
    for name, row in summary.items():
        if 'summary' not in row:
            continue
        s = row['summary']
        rows.append({'policy': name, 'timely_f1': s['timely_boundary']['micro_f1'],
                     'boundary_f1': s['boundary']['micro_f1'], 'event_micro_f1': s['event']['micro_f1'],
                     'event_macro_f1': s['event']['macro_f1'], 'mean_delay_ms': s['mean_frame_delay_ms'],
                     'p95_delay_ms': s['p95_frame_delay_ms'], 'late_frames': s['late_frames'],
                     'late_frame_rate': s['late_frame_rate'], 'deadline_lost_tp': s['boundary_matches_lost_to_deadline'],
                     'pcm_wire_bytes': s['pcm_bytes'], 'compact_payload_bytes': s['compact_payload_bytes'],
                     'compact_stream_wire_bytes_estimate': s['compact_stream_wire_bytes_estimate'],
                     'total_wire_bytes_estimate': s['total_wire_bytes_estimate'], 'requests': s['requests'],
                     'request_fraction': s['request_fraction'], 'useful_request_precision': row.get('useful_requests', {}).get('precision'),
                     'controller_mean_ms': s['controller_mean_ms'], 'controller_p95_ms': s['controller_p95_ms'],
                     'validation_overhead_charge_ms': row['charged_controller_ms'], 'latency_feasible': s['latency_feasible']})
    with (OUT / 'comparison.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    print('Analysis complete; primary contrast:', contrasts['V6-3-mean']['Backbone-no-REFINE']['timely_f1'], flush=True)


if __name__ == '__main__':
    main()
