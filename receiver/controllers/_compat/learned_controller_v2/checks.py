import copy
import numpy as np
import torch
from learned_controller_v1.core import Environment
from learned_controller_v1.train import masked_argmax
from .config import DEADLINE, RHO, OUT, write_json
from .policy import Gate, UncertaintyGate
from .tables import replay, evaluate_lookup
from .training import defer_targets


def same_outcome(a, b):
    for key in ('events','requests','actions','pcm_bytes','coverage_samples','action_sequence'):
        # JSON round-trip turns request tuples into lists.
        import json
        assert json.dumps(a[key]) == json.dumps(b[key]), key
    for metric in a['metrics']:
        for key, value in a['metrics'][metric].items():
            other = b['metrics'][metric][key]
            if key == 'mae_ms' and value is not None:
                # Scorer iterates label sets; summation order differs across Python processes.
                assert np.isclose(value, other, rtol=0, atol=1e-9), (metric, key)
            else:
                assert value == other, (metric, key)
    for key in ('delays_ms','finalization_ms','return_value','extra_delay_sum_ms','boundary_return'):
        assert np.allclose(a[key], b[key], rtol=0, atol=1e-8), key


def run(runtime, records, backbone, tables):
    checks = []
    assert int(masked_argmax(torch.zeros(3), torch.tensor([True,True,False]))) == 0
    # Strict threshold ties abstain; no eligible candidates and terminal fallback are well defined.
    zero = torch.nn.Linear(61,1)
    with torch.no_grad():
        zero.weight.zero_(); zero.bias.zero_()
    gate = Gate(backbone, zero, 'A', 0.)
    assert not gate.select_refine(np.zeros(61, np.float32), np.ones(3, bool))
    dummy = {'g': np.array([2.,-1.,4.,3.])}
    targets, nxt, chosen = defer_targets(dummy, np.array([1.,0.,1.,1.]), .5)
    assert np.array_equal(nxt, [2,2,3,-1])
    assert np.array_equal(targets[:,1], [4,4,3,0])
    assert not defer_targets(dummy, np.ones(4), None)[1].max() >= 0
    empty_a, empty_t = copy.deepcopy(tables[0])
    empty_a['candidate_frame'] = np.zeros(0, np.int32); empty_a['g'] = np.zeros(0)
    empty_t['outcomes'] = []
    assert evaluate_lookup([(empty_a,empty_t)], [np.zeros(0)], 0.)['choices'][0]['row'] is None
    checks += ['REPORT Q tie, gate threshold tie, no eligible positions, strict later continuation and never fallback']
    for record, (arrays, table) in zip(records, tables):
        with runtime.clip(record) as clip:
            env = Environment(clip, runtime.labels[record['filename']], runtime.timing, DEADLINE, RHO)
            state = env.observation(); mask = env.mask(); snap = env.snapshot()
            original = backbone(state, mask)
            labels = env.labels; env.labels = [('Dog',0.,100.)]
            assert np.array_equal(state, env.observation()) and original == backbone(env.observation(), env.mask())
            env.labels = labels
            old = clip.batches[-1]; clip.batches[-1] = old + 123
            key = (env.arrived,-1); cached = clip.predictions.pop(key)
            assert np.array_equal(clip.predict(env.arrived,-1), env.scores)
            clip.predictions[key] = cached; clip.batches[-1] = old
            pcm = clip.pcm[-100:].copy(); clip.pcm[-100:] = 32767
            assert np.array_equal(state, env.observation()); clip.pcm[-100:] = pcm
            for action in np.flatnonzero(mask):
                env.step(int(action)); env.restore(snap)
                assert np.array_equal(state, env.observation()) and env.history_id() == arrays['history'][0]
            env.now += 3000
            assert not env.mask()[1] and not env.mask()[2]
            try:
                env.step(2)
            except ValueError:
                pass
            else:
                raise AssertionError('illegal REFINE accepted')
            env.restore(snap); env.bytes = 9000
            assert not env.mask()[2]
            env.restore(snap)
            while not env.done:
                if env.eof:
                    assert not env.mask()[1] and env.observation()[52] == 0
                env.step(backbone(env.observation(), env.mask()))
            assert not env.mask().any() and not env.observation().any()
        base = replay(runtime, [record], Gate(backbone))['clips'][0]
        same_outcome(base, table['baseline'])
        # First and last legal candidate, plus a causal uncertainty gate.
        candidates = arrays['candidate_frame']
        for row in sorted(set([0, len(candidates)-1])) if len(candidates) else []:
            frame = int(candidates[row])
            class AtFrame:
                def __init__(self): self.frame = 0
                def __call__(self, state, mask):
                    current = self.frame; self.frame += 1
                    return 2 if current == frame and mask[2] else backbone(state, mask)
            actual = replay(runtime, [record], AtFrame())['clips'][0]
            same_outcome(actual, table['outcomes'][row])
        score = (np.abs(arrays['state'][candidates,20:30]).min(axis=1) < .15).astype(float)
        lookup = evaluate_lookup([(arrays,table)], [score], .5)['clips'][0]
        actual = replay(runtime, [record], UncertaintyGate(backbone))['clips'][0]
        same_outcome(actual, lookup)
        checks.append('causality/snapshot/expiry/budget/EOF/lookup first-last-uncertainty/' + record['filename'])
    changed = sum(t['branches_changing_later_backbone_actions'] for _,t in tables)
    assert changed > 0, 'pilot must demonstrate branches that change continuation B actions'
    result = {'status': 'pass', 'checks': checks, 'branches_changing_later_backbone_actions': changed,
              'single_request_invariant': 'one PCM payload is 8192 bytes; two exceed cap before framing; masks require 9000 remaining',
              'reward_and_scoring': 'every generated complete branch checks reward sum, full return, exact scorer, one request, chronological times'}
    write_json(OUT / 'acceptance_checks.json', result)
    return result
