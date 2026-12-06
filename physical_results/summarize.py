"""Render existing hardware audit evidence; never run a controller or open a corpus."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = read(ROOT/'output/physical_test_review/audit/summary.json')['runs']
    rows.sort(key=lambda r: (r['fixture'] != 'short', r['run']))
    good = [r for r in rows if r['audit_status'] == 'pass']
    software = read(ROOT/'output/physical_integration/fixture_smoke/summary.json')['runs']
    flat = []
    for r in rows:
        item = {k: r[k] for k in ('run', 'fixture', 'policy', 'refine_enabled', 'saved_status', 'batches', 'frames')}
        for key in ('mean', 'p95', 'max'):
            item['delay_'+key+'_ms'] = r['latency'][key] if r['latency'] else None
        item.update(r['communication'])
        for key in ('REPORT', 'LOOKAHEAD', 'REFINE'):
            item[key] = r.get('actions', {}).get(key, 0)
        item['late_frames'] = r.get('late_frames')
        item['dropped_batches'] = r.get('dropped_batches')
        flat.append(item)
    with (args.output/'runs.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader(); writer.writerows(flat)
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(11, 6.5), layout='constrained')
    positions = np.arange(len(good))
    for key, marker, color in [('mean', 'o', '#176b9b'), ('p95', 's', '#b86510'), ('max', '|', '#943b68')]:
        ax.scatter([r['latency'][key] for r in good], positions, label=key, marker=marker, color=color)
    ax.axvline(850, color='#176b9b', linestyle=':', label='proposed mean limit: 850 ms')
    ax.axvline(1400, color='#b86510', linestyle=':', label='proposed p95 limit: 1400 ms')
    ax.set_yticks(positions, [r['run'] for r in good]); ax.invert_yaxis()
    ax.set_xlabel('Actual frame reporting delay (ms; stream-origin alignment)')
    ax.set_title('Saved physical Nano sessions: 13 completed; one no-data failure excluded from latency')
    ax.legend(loc='lower right', fontsize=8); ax.grid(axis='x', alpha=.2)
    fig.savefig(args.output/'physical_delays.png', dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    for fixture, ax in zip(('short', 'long'), axes):
        for policy, color in [('REPORT', '#176b9b'), ('forced-REFINE', '#b86510'), ('V1.3', '#528044')]:
            r = next(r for r in good if r['fixture'] == fixture and r['policy'] == policy and r['refine_enabled'])
            ax.plot(np.arange(2, r['batches']+1), r['arrival_intervals'], '.-', color=color, label=policy)
        ax.axhline(320, linestyle=':', color='gray'); ax.set_ylim(300, 395)
        ax.set_title(f'{fixture}: observed feature arrival gaps')
        ax.set_xlabel('Arriving batch number'); ax.set_ylabel('Gap (ms)'); ax.legend()
    fig.savefig(args.output/'feature_arrival_gaps.png', dpi=180); plt.close(fig)
    compared = []
    for r in good:
        s = next(x for x in software if (x['fixture'], x['policy'], x['seed'], x['refine_enabled']) ==
                 (r['fixture'], r['policy'], r['seed'], r['refine_enabled']))
        compared.append({'run': r['run'], 'physical_mean_ms': r['latency']['mean'],
                         'software_mean_ms': s['mean_frame_delay_ms'],
                         'physical_p95_ms': r['latency']['p95'], 'software_p95_ms': s['p95_frame_delay_ms'],
                         'actions_identical': r['actions'] == s['actions']})
    (args.output/'software_comparison.json').write_text(json.dumps(compared, indent=2)+'\n')
    fig, ax = plt.subplots(figsize=(11, 6.5), layout='constrained')
    ax.barh(positions, [r['physical_mean_ms']-r['software_mean_ms'] for r in compared], color='#176b9b')
    ax.set_yticks(positions, [r['run'] for r in compared]); ax.invert_yaxis()
    ax.set_xlabel('Physical mean delay minus earlier simulated-packet smoke test (ms)')
    ax.set_title('Different timing mechanisms; this is not a new accuracy evaluation')
    fig.savefig(args.output/'physical_vs_software.png', dpi=180); plt.close(fig)
    tables = []
    tables += ['| Run | Policy | Batches / frames | Mean / p95 / max delay (ms) | REPORT / WAIT / REFINE | PCM bytes | Total app bytes |',
               '|---|---|---:|---:|---:|---:|---:|']
    for r in rows:
        policy = r['policy'] + (' off' if not r['refine_enabled'] else '')
        d = r['latency']; delay = ' / '.join(f'{d[k]:.2f}' for k in ('mean', 'p95', 'max')) if d else 'FAILED; no samples'
        actions = ' / '.join(str(r.get('actions', {}).get(k, 0)) for k in ('REPORT', 'LOOKAHEAD', 'REFINE'))
        tables.append(f"| `{r['run']}` | {policy} | {r['batches']} / {r['frames']} | {delay} | {actions} | {r['communication']['pcm_protocol']:,} | {r['communication']['total_application']:,} |")
    tables += ['', '| Run | Generation gap mean / min–max (ms) | Arrival gap mean / min–max (ms) | Host queue HWM | Max feature queue residence (ms) | Controller mean / p95 (ms) |',
               '|---|---:|---:|---:|---:|---:|']
    for r in good:
        def span(key):
            s = r[key]; return f"{s['mean']:.3f} / {s['min']:.3f}–{s['max']:.3f}"
        c = r['controller_ms']
        tables.append(f"| `{r['run']}` | {span('ready_intervals_ms')} | {span('arrival_intervals_ms')} | {r['queue_high_water']} | {r['queue_delay_ms']['max']:.3f} | {c['mean']:.3f} / {c['p95']:.3f} |")
    tables += ['', '| Run | Software mean / p95 (ms) | Physical mean / p95 (ms) | Mean difference (ms) |', '|---|---:|---:|---:|']
    for r in compared:
        tables.append(f"| `{r['run']}` | {r['software_mean_ms']:.2f} / {r['software_p95_ms']:.2f} | {r['physical_mean_ms']:.2f} / {r['physical_p95_ms']:.2f} | {r['physical_mean_ms']-r['software_mean_ms']:+.2f} |")
    (args.output/'tables.md').write_text('\n'.join(tables)+'\n')
    (args.output/'inputs.json').write_text(json.dumps({str(p.relative_to(ROOT)): sha(p) for p in [
        ROOT/'output/physical_test_review/audit/summary.json',
        ROOT/'output/physical_integration/fixture_smoke/summary.json']}, indent=2)+'\n')
    print('Rendered', len(rows), 'attempts;', len(good), 'completed. All corresponding software action counts match:',
          all(r['actions_identical'] for r in compared))


if __name__ == '__main__':
    main()
