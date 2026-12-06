import numpy as np
from learned_controller_v1.evaluate import aggregate, paired_bootstrap
from .config import DEADLINE


def distribution(values):
    v = np.asarray(values, float)
    return {'n': len(v), 'mean': float(v.mean()) if len(v) else None,
            'quantile_levels': [0,.01,.1,.25,.5,.75,.9,.99,1],
            'quantiles': np.quantile(v, [0,.01,.1,.25,.5,.75,.9,.99,1]).tolist() if len(v) else [],
            'positive': int((v > 1e-10).sum()), 'zero': int((np.abs(v) <= 1e-10).sum()),
            'negative': int((v < -1e-10).sum())}


def headroom(tables):
    base, net, raw = [], [], []
    gains, boundary, delay, byte = [], [], [], []
    selected = []; npositive = 0; changed = 0; per_clip = []
    for arrays, table in tables:
        b = table['baseline']; outcomes = table['outcomes']
        base.append(b)
        ng = max([b] + outcomes, key=lambda r:(r['return_value'], -np.mean(r['delays_ms']), -r['pcm_bytes']))
        rg = max([b] + outcomes, key=lambda r:(r['boundary_return'], -np.mean(r['delays_ms']), -r['pcm_bytes']))
        # Net oracle explicitly abstains when the best gain is <=0.
        if ng['return_value'] <= b['return_value']:
            ng = b
        net.append(ng); raw.append(rg)
        selected.append({'filename': table['record']['filename'],
                         'net_frame': ng.get('candidate_frame'), 'boundary_only_frame': rg.get('candidate_frame'),
                         'net_gain': ng['return_value'] - b['return_value']})
        npositive += bool(np.any(arrays['g'] > 1e-10))
        per_clip.append(len(outcomes))
        gains.extend(arrays['g']); boundary.extend(r['boundary_gain'] for r in outcomes)
        delay.extend(r['incremental_delay_cost'] for r in outcomes); byte.extend(r['byte_cost'] for r in outcomes)
        changed += table['branches_changing_later_backbone_actions']
    g, u, dc, bc = map(np.asarray, (gains, boundary, delay, byte))
    assert np.allclose(g, u-dc-bc, rtol=0, atol=1e-8)
    baseline = {'clips': base, 'summary': aggregate(base, DEADLINE)}
    return {'recordings': len(tables), 'candidates': len(g), 'candidate_count_per_clip': distribution(per_clip),
            'fraction_clips_with_positive_net_option': npositive/len(tables),
            'net_gain': distribution(g), 'raw_boundary_gain': distribution(u),
            'incremental_delay_cost': distribution(dc), 'byte_cost': distribution(bc),
            'raw_positive_but_net_nonpositive': int(((u > 1e-10) & (g <= 1e-10)).sum()),
            'raw_nonpositive_but_net_positive': int(((u <= 1e-10) & (g > 1e-10)).sum()),
            'branches_changing_later_backbone_actions': changed,
            'baseline': baseline['summary'],
            'net_oracle': aggregate(net, DEADLINE), 'boundary_only_oracle': aggregate(raw, DEADLINE),
            'net_paired_vs_backbone': paired_bootstrap(baseline, {'clips': net}),
            'boundary_only_paired_vs_backbone': paired_bootstrap(baseline, {'clips': raw}),
            'selections': selected,
            'oracle_definition': 'per-recording max complete return or max timely boundary utility; real timing, at most one request; not globally optimized pooled F1'}
