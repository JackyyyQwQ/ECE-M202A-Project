"""Supervised MSE training with exact full-recording validation selection."""
import time
import json
import numpy as np
import torch
from scipy.stats import spearmanr
from .config import CONFIG, OUT, read, log, write_json, sha
from .policy import network, predictions
from .tables import evaluate_lookup


def table_scores(model, tables, kind):
    outputs, benefits = [], []
    for arrays, _ in tables:
        output, score = predictions(model, arrays['state'][arrays['candidate_frame']], kind)
        outputs.append(output); benefits.append(score)
    return outputs, benefits


def defer_targets(arrays, scores, threshold):
    n = len(arrays['g'])
    chosen = np.zeros(n, bool) if threshold is None else np.asarray(scores) > threshold
    nxt = np.full(n, -1, np.int32)
    next_row = -1
    for i in range(n-1, -1, -1):
        nxt[i] = next_row
        if chosen[i]:
            next_row = i
    later = np.zeros(n, np.float64)
    valid = nxt >= 0
    assert np.all(nxt[valid] > np.arange(n)[valid])
    later[valid] = arrays['g'][nxt[valid]]
    targets = np.column_stack((arrays['g'], later)).astype(np.float32)
    return targets, nxt, chosen


def save_defer_targets(tables, partition, continuation, checkpoint):
    folder = OUT / 'targets_B' / partition
    folder.mkdir(parents=True, exist_ok=True)
    meta = {'continuation_checkpoint_sha256': sha(checkpoint), 'kind': continuation.kind,
            'threshold': continuation.threshold, 'source_partition': partition,
            'target': 'g_now, realized g of first strictly later P request or zero; no oracle maximum',
            'protocol_sha256': sha(OUT / 'protocol.json')}
    if (folder / 'metadata.json').exists():
        assert read(folder / 'metadata.json') == meta
    else:
        write_json(folder / 'metadata.json', meta)
    result = []
    for arrays, table in tables:
        _, score = predictions(continuation.model, arrays['state'][arrays['candidate_frame']], continuation.kind)
        target, nxt, chosen = defer_targets(arrays, score, continuation.threshold)
        frame = np.full(len(nxt), -1, np.int32)
        frame[nxt >= 0] = arrays['candidate_frame'][nxt[nxt >= 0]]
        path = folder / (table['record']['filename'] + '.npz')
        np.savez_compressed(path, targets=target, next_candidate_row=nxt, next_frame=frame,
                            continuation_selected=chosen, continuation_score=score,
                            candidate_frame=arrays['candidate_frame'])
        result.append(target)
    return result


def regression_metrics(target, output):
    target, output = np.asarray(target), np.asarray(output)
    truth = target[:, 0] if target.shape[1] == 1 else target[:, 0] - target[:, 1]
    estimate = output[:, 0] if output.shape[1] == 1 else output[:, 0] - output[:, 1]
    positive = estimate > 0
    actual = truth > 1e-10
    rank = spearmanr(truth, estimate).statistic if np.ptp(truth) > 0 and np.ptp(estimate) > 0 else None
    bins = []
    for rows in np.array_split(np.argsort(estimate), 10):
        if len(rows):
            bins.append({'n': len(rows), 'predicted': float(estimate[rows].mean()),
                         'realized': float(truth[rows].mean()), 'positive_fraction': float(actual[rows].mean())})
    return {'mse': float(np.mean((output-target)**2)), 'mae': float(np.mean(np.abs(output-target))),
            'per_output_mse': np.mean((output-target)**2, axis=0).tolist(),
            'positive_precision': float(actual[positive].mean()) if positive.any() else None,
            'positive_recall': float(positive[actual].mean()) if actual.any() else None,
            'sign_accuracy': float(np.mean(positive == actual)),
            'spearman': None if rank is None or not np.isfinite(rank) else float(rank),
            'calibration_deciles': bins,
            'target_quantiles': np.quantile(target, [0,.01,.1,.25,.5,.75,.9,.99,1], axis=0).tolist()}


def choice_diagnostics(result, tables):
    selected = [r['gain'] for r in result['choices'] if r['row'] is not None]
    missed = 0; available = 0
    ranks = []
    for choice, (arrays, _) in zip(result['choices'], tables):
        gains = arrays['g']
        any_positive = bool(np.any(gains > 1e-10))
        available += any_positive
        missed += any_positive and (choice['row'] is None or choice['gain'] <= 1e-10)
        if choice['row'] is not None:
            ranks.append(float(np.mean(gains <= choice['gain'])))
    return {'requests': len(selected), 'fraction_clips_requesting': len(selected)/len(tables),
            'positive_net_requests': sum(g > 1e-10 for g in selected),
            'negative_net_requests': sum(g < -1e-10 for g in selected),
            'neutral_net_requests': sum(abs(g) <= 1e-10 for g in selected),
            'clips_with_positive_option': available, 'clips_missing_positive_request': missed,
            'selected_total_net_gain': float(sum(selected)),
            'mean_selected_gain_rank_within_clip': float(np.mean(ranks)) if ranks else None,
            'selected_frames': [r['frame'] for r in result['choices'] if r['frame'] is not None]}


def fit(kind, seed, train_tables, validation_tables, folder, train_targets=None, validation_targets=None, epochs=None):
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'complete.json').exists():
        return read(folder / 'complete.json')
    if train_targets is None:
        train_targets = [a['g'][:, None].astype(np.float32) for a, _ in train_tables]
        validation_targets = [a['g'][:, None].astype(np.float32) for a, _ in validation_tables]
    settings = {**CONFIG, 'kind': kind, 'seed': seed, 'epochs_limit': epochs or CONFIG['max_epochs'],
                'train_recordings': [t['record']['filename'] for _, t in train_tables],
                'validation_recordings': [t['record']['filename'] for _, t in validation_tables],
                'protocol_sha256': sha(OUT / 'protocol.json')}
    write_json(folder / 'config.json', settings)
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(1)
    model = network(kind)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['lr'])
    x = torch.from_numpy(np.concatenate([a['state'][a['candidate_frame']] for a, _ in train_tables]))
    y = torch.from_numpy(np.concatenate(train_targets).astype(np.float32))
    vy = np.concatenate(validation_targets)
    generator = torch.Generator().manual_seed(seed)
    best_key = (-float('inf'),)*4
    best_primary = -float('inf'); stale = 0; history = []; start = time.monotonic()
    for epoch in range(1, settings['epochs_limit']+1):
        epoch_start = time.monotonic(); model.train(); total = 0.
        order = torch.randperm(len(x), generator=generator)
        for offset in range(0, len(x), CONFIG['batch_size']):
            ids = order[offset:offset+CONFIG['batch_size']]
            output = model(x[ids]); loss = torch.nn.functional.mse_loss(output, y[ids])
            assert torch.isfinite(loss) and torch.isfinite(output).all()
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            total += float(loss.detach()) * len(ids)
        model.eval()
        outputs, scores = table_scores(model, validation_tables, kind)
        candidates = []
        for ti, threshold in enumerate(CONFIG['thresholds']):
            result = evaluate_lookup(validation_tables, scores, threshold)
            s = result['summary']
            key = (s['timely_boundary']['micro_f1'] or 0., -s['mean_frame_delay_ms'], -s['pcm_bytes'], ti)
            candidates.append((key, threshold, result))
        key, threshold, validation = max(candidates, key=lambda r:r[0])
        row = {'epoch': epoch, 'train_mse': total/len(x),
               'validation_regression': regression_metrics(vy, np.concatenate(outputs)),
               'selected_threshold': threshold, 'validation': validation['summary'],
               'selected': key > best_key, 'seconds': time.monotonic()-epoch_start,
               'grid': [{'threshold': t, 'summary': r['summary']} for _, t, r in candidates]}
        history.append(row)
        with (folder / 'training.jsonl').open('a') as f:
            f.write(json.dumps(row, allow_nan=False)+'\n')
        saved = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'kind': kind,
                 'threshold': threshold, 'epoch': epoch, 'seed': seed, 'config': settings,
                 'validation': validation['summary'], 'torch_rng': torch.get_rng_state(),
                 'shuffle_rng': generator.get_state()}
        torch.save(saved, folder / 'last.pt')
        if key > best_key:
            best_key = key
            torch.save(saved, folder / 'best.pt')
            write_json(folder / 'best_validation.json', validation)
            write_json(folder / 'selected_diagnostics.json', {
                'regression': row['validation_regression'], 'decisions': choice_diagnostics(validation, validation_tables)})
        if key[0] > best_primary:
            best_primary = key[0]; stale = 0
        else:
            stale += 1
        log(f'{kind} seed {seed} {folder.parent.name}: epoch {epoch}, MSE {row["train_mse"]:.5f}, validation F1 {key[0]:.5f}, threshold {threshold}, selected {row["selected"]}, stale {stale}')
        if stale >= CONFIG['patience']:
            break
    result = {'kind': kind, 'seed': seed, 'epochs': len(history), 'candidates': len(x),
              'seconds': time.monotonic()-start, 'best_key': list(best_key),
              'best_checkpoint_sha256': sha(folder / 'best.pt'), 'history': history}
    write_json(folder / 'complete.json', result)
    return result
