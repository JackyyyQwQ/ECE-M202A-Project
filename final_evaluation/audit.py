"""Independent final-result recount and immutable-artifact checks."""
import datetime

from .core import *
from .protocol import check_preservation
from .analyze import group_bootstrap
from score_usb_traces import score
from replay_controller_eval import usb_bytes


def main():
    frozen = read(OUT / 'protocol.json')
    accessed = read(OUT / 'test_access.json')
    assert sha(OUT / 'protocol.json') == accessed['frozen_protocol_sha256']
    assert datetime.datetime.fromisoformat(frozen['frozen_at_utc']) < datetime.datetime.fromisoformat(accessed['started_utc'])
    split = read(ROOT / 'output/controller_v1/splits.json')['partitions']
    groups = {p: {r['source_id'] for r in rows} for p, rows in split.items()}
    for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
        assert groups[a].isdisjoint(groups[b])
    records = split['test'];names = [r['filename'] for r in records]
    assert names == [r['filename'] for r in accessed['records']]
    labels = audio_data.annotations()
    assert sha(audio_data.RAW / 'validation.tsv') == read(ROOT / 'output/controller_v1/splits.json')['annotation_sha256']
    for r in records:
        assert sha(audio_data.RAW / 'wav' / r['filename']) == r['sha256']
    checked = 0
    reference = read(OUT / 'test/REPORT/nominal/result.json')['clips']
    for path in sorted((OUT / 'test').glob('*/*/result.json')):
        result = read(path)
        assert [r['filename'] for r in result['clips']] == names
        for row, base in zip(result['clips'], reference):
            assert row['coverage_samples'] == base['coverage_samples']
            assert len(row['delays_ms']) == len(row['action_sequence'])
            assert row['compact_payload_bytes'] == 128 * len(row['delays_ms'])
            assert len(row['requests']) <= 1 and row['pcm_bytes'] <= 9000
            assert row['pcm_bytes'] == sum(usb_bytes(*request) for request in row['requests'])
            assert row['invalid_requests'] == 0
            assert np.all(np.diff(row['finalization_ms']) >= 0)
            assert np.allclose(row['delays_ms'], np.array(row['finalization_ms'])-(4096+(np.arange(len(row['delays_ms']))+1)*1024)/16, rtol=0, atol=1e-9)
            trace = {'sample_rate_hz': 16000, 'coverage_samples': row['coverage_samples'], 'events': row['events']}
            rescored = score(trace, labels[row['filename']], 2000)
            for metric in ('timely_boundary', 'boundary'):
                assert [rescored[metric][0].get(k, 0) for k in ('tp', 'fp', 'fn')] == [row['metrics'][metric][k] for k in ('tp', 'fp', 'fn')]
            event, _, _ = event_counts(row['events'], labels[row['filename']], row['coverage_samples'])
            assert event == row['metrics']['event']
            checked += 1
        assert summarize(result['clips']) == result['summary']
    # Check exact grouped quantiles/counts against explicit duplicated clips.
    ordered = sorted(groups['test']);rng = np.random.default_rng(2026)
    draws = rng.integers(len(ordered), size=(5, len(ordered)))
    multiplicity = np.array([np.bincount(d, minlength=len(ordered)) for d in draws], dtype=float)
    for name in ['REPORT', 'V6-3-2026', 'V5-2028']:
        result = read(OUT / 'test' / name / 'nominal/result.json')
        samples = group_bootstrap(result, ordered, multiplicity)
        for i, draw in enumerate(draws):
            clips = [r for index in draw for r in result['clips'] if r['source_id'] == ordered[index]]
            s = summarize(clips)
            assert np.isclose(samples[i+1, 0], s['timely_boundary']['micro_f1'])
            assert np.isclose(samples[i+1, 3], s['mean_frame_delay_ms'])
            assert np.isclose(samples[i+1, 4], s['p95_frame_delay_ms'])
    check_preservation()
    write(OUT / 'acceptance_audit.json', {'status': 'pass', 'recording_policy_runs_recounted': checked,
          'source_group_partition_separation': True, 'frozen_before_test': True,
          'all_test_audio_hashes_verified': True, 'same_coverage_every_policy': True,
          'all_pcm_charges_reconstructed': True, 'group_bootstrap_explicit_recount_checks': 15,
          'validation_sed_eval_recording_checks': frozen['event_metric_sed_eval_checks'],
          'public_audio_evaluated': False})
    print('FINAL EVALUATION AUDIT PASS', checked, 'complete recording-policy runs')


if __name__ == '__main__':
    main()
