"""Compare the live USB controller with fixed policies using measured replay timing."""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from controller import BUFFER_SAMPLES, REFINE_BUDGET_BYTES, UNCERTAINTY_MARGIN, choose_action
from pcm_usb_probe import ROOT
from score_usb_traces import score, summarize

sys.path.append(str(ROOT / "scripts"))

POLICIES = ("report", "lookahead-one-batch", "uncertainty-refine", "adaptive-no-pcm", "adaptive")
SPAN_POLICIES = ("report", "uncertainty-refine", "uncertainty-refine-span")
CONTEXT_POLICIES = ("refine-context256", "refine-context448")
LONG_PCM_COUNT = 7 * 1024
RATE = 16000
STRIDE = 1024
FIRST = 4096
BATCH = 5
WINDOW = 56
ADVANCE = 20
STFT_HALF = 1024
PCM_COUNT = 4096


def usb_bytes(frame, first, count=PCM_COUNT):
    request_id = frame + 1
    headers = [f"READ {request_id} {first} {count}\n", f"PCM END {request_id} OK\n"]
    headers += [f"PCM DATA {request_id} {offset} 256\n" for offset in range(0, count, 256)]
    return 2 * count + sum(map(len, headers))


def timings(root):
    results = root / "results/distill"
    prefix = "ds_w0125_window2_"
    def read(name):
        return json.loads((results / f"{prefix}{name}.json").read_text())
    idle = read("pcm_usb_stream_no_request")["batches"]
    busy = read("pcm_usb_stream")["batches"]
    refine = read("usb_detect_refine")["refine"]
    return {
        "first_arrival_ms": idle[0]["ready_ms"] + 6,
        "batch_interval_ms": 320,
        "next_batch_contention_ms": busy[1]["host_gap_ms"] - idle[1]["host_gap_ms"],
        "refine_ms": refine["rtt_ms"] + refine["compute_ms"],
        "head_first_ms": 14,
        "head_batch_ms": 2,
    }


def evaluate_clip(pcm, batches, model, mel, policy, deadline_ms, byte_budget, timing, cache,
                  guard_ms=0, *, candidate_margins=None, refine_frame=None):
    import numpy as np
    from usb_detect import EventReporter, encode_pcm_features, predict, CLASSES

    batches = [batch.clone() for batch in batches]
    reporter = EventReporter(CLASSES)
    events = []
    delays = []
    counts = Counter()
    wire_bytes = 0
    arrived = 0
    frame = 0
    waited = False
    now = 0.0
    schedule = [timing["first_arrival_ms"] + block * timing["batch_interval_ms"]
                for block in range(len(batches))]
    scores = None
    refined = []
    requests = []

    def predict_prefix():
        key = arrived, tuple(refined)
        if key not in cache:
            cache[key] = predict(model, batches[:arrived])
        return cache[key]

    while frame < len(batches) * BATCH:
        if frame >= arrived * BATCH or waited:
            if arrived < len(batches):
                now = max(now, schedule[arrived])
                now += timing["head_first_ms"] if arrived == 0 else timing["head_batch_ms"]
                arrived += 1
                scores = predict_prefix()
        sample = FIRST + frame * STRIDE
        frame_end_ms = (sample + STRIDE) / 16
        slack = deadline_ms + frame_end_ms - now
        margin = float(np.abs(scores[frame] - np.where(reporter.active, 0.3, 0.5)).min())
        first = max(0, sample - 2 * STRIDE)
        # The guard mirrors live replay: require the interval already captured,
        # and leave a margin for time spent waiting or transferring.
        captured = min(len(pcm), int(now * 16))
        oldest = min(len(pcm), int((now + 100) * 16)) - BUFFER_SAMPLES
        available = first >= oldest and first + PCM_COUNT <= captured
        remaining = byte_budget - wire_bytes
        if candidate_margins is not None and available and usb_bytes(frame, first) <= remaining:
            candidate_margins[frame] = margin
        action = "REPORT"
        if policy == "refine-at-frame":
            if frame == refine_frame and available and usb_bytes(frame, first) <= remaining:
                action = "REFINE"
        elif policy == "lookahead-one-batch":
            if not waited and frame // BATCH + 1 == arrived:
                action = "LOOKAHEAD"
        elif policy in ("adaptive", "adaptive-no-pcm"):
            budget = remaining if policy == "adaptive" else 0
            action, _ = choose_action(margin, slack - guard_ms, available, budget, waited)
        elif policy in CONTEXT_POLICIES:
            long_start = max(0, sample - 3 * STRIDE)
            long_available = long_start >= oldest and long_start + LONG_PCM_COUNT <= captured
            if (not requests and margin < UNCERTAINTY_MARGIN and long_available
                    and remaining >= usb_bytes(frame, long_start, LONG_PCM_COUNT)):
                action = "REFINE"
        elif policy in SPAN_POLICIES[1:]:
            if margin < UNCERTAINTY_MARGIN and available and remaining >= REFINE_BUDGET_BYTES:
                action = "REFINE"

        if action == "LOOKAHEAD" and arrived < len(batches):
            counts[action] += 1
            waited = True
            # One arrival releases the frames of the previous batch. Frames
            # from that previous batch now already have their fixed lookahead.
            continue
        if action == "REFINE":
            counts[action] += 1
            count = PCM_COUNT
            if policy == "refine-context448":
                first, count = long_start, LONG_PCM_COUNT
            wire_bytes += usb_bytes(frame, first, count)
            requests.append((frame, first))
            if policy not in (*CONTEXT_POLICIES, "refine-at-frame"):
                now += timing["refine_ms"]
                # Conservatively carry the observed next-batch penalty forward.
                for block in range(arrived, len(schedule)):
                    schedule[block] += timing["next_batch_contention_ms"]
            encoded = encode_pcm_features(model, mel, pcm[first:first + count].tobytes())
            start_frame = (first - FIRST) // STRIDE
            if policy == "uncertainty-refine-span":
                # Replace all aligned features in the fetched interval that have
                # arrived. Earlier reports remain fixed.
                targets = range(max(0, start_frame), min(arrived * BATCH, start_frame + len(encoded)))
            else:
                targets = (frame,)
            for target in targets:
                block, index = divmod(target, BATCH)
                batches[block][index] = encoded[target - start_frame]
            refined.append((frame, count, tuple(targets)))
            counts["REPLACED_FEATURES"] += len(targets)
            scores = predict_prefix()
        counts["REPORT"] += action != "REFINE"
        delays.append(now - frame_end_ms)
        for event in reporter.accept(scores[frame], sample):
            event["host_report_ms"] = now
            events.append(event)
        waited = False
        frame += 1
    return {"sample_rate_hz": RATE, "coverage_samples": [FIRST, FIRST + frame * STRIDE],
            "events": events, "requests": requests}, delays, counts, wire_bytes


def encode_clip(path, mel, interpreter):
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    from distill_cnn import db_mel, normalise

    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    audio = torch.from_numpy(samples.mean(axis=1))
    if rate != RATE:
        audio = torchaudio.functional.resample(audio, rate, RATE)
    pcm = np.clip(np.rint(audio.numpy() * 32768), -32768, 32767).astype("<i2")
    count = 1 + (len(pcm) - STFT_HALF) // 256
    if count < WINDOW:
        return pcm, []
    db = db_mel(torch.from_numpy(pcm.astype(np.float32) / 32768)[None], mel)[0].numpy()[:, :count]
    features = normalise(db, "window", 2).T
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    scale, zero = inp["quantization"]
    q = np.clip(np.rint(features / scale + zero), -128, 127).astype(np.int8)
    batches = []
    for start in range(0, len(q) - WINDOW + 1, ADVANCE):
        interpreter.set_tensor(inp["index"], q[start:start + WINDOW][None, ..., None])
        interpreter.invoke()
        selected = interpreter.get_tensor(out["index"])[0, 4:9, 0].astype(np.float32)
        scale_out, zero_out = out["quantization"]
        batches.append(torch.from_numpy((selected - zero_out) * scale_out))
    return pcm, batches


def paired_f1_delta(baseline, comparison, samples, rng):
    """Resample the same recordings for both policies and recompute pooled F1."""
    import numpy as np
    def pooled(counts):
        tp, fp, fn = np.moveaxis(counts, -1, 0)
        denominator = 2 * tp + fp + fn
        return np.divide(2 * tp, denominator, out=np.zeros_like(denominator, dtype=float),
                         where=denominator != 0)
    a, b = np.asarray(baseline), np.asarray(comparison)
    if len(a) < 2:
        return None
    pairs = rng.integers(len(a), size=(samples, len(a)))
    delta = pooled(b[pairs].sum(axis=1)) - pooled(a[pairs].sum(axis=1))
    return {
        "point": float(pooled(b.sum(axis=0)) - pooled(a.sum(axis=0))),
        "low": float(np.quantile(delta, 0.025)),
        "high": float(np.quantile(delta, 0.975)),
    }


def evaluate_request_positions(paths, labels, model, mel, interpreter, timing, args):
    """Score feasible request locations with the same context and no request delay."""
    import numpy as np

    policy_counts = defaultdict(Counter)
    policy_errors = defaultdict(list)
    paired = defaultdict(list)
    bytes_sent = Counter()
    requests = Counter()
    evaluated = []
    candidates_tested = 0
    requestable_clips = 0
    improved_clips = 0
    matched_improved_clips = 0

    def rank(result):
        counts, _, wire_bytes = result
        tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
        denominator = 2 * tp + fp + fn
        return (2 * tp / denominator if denominator else 0, tp, -fp, -wire_bytes)

    for path in paths:
        pcm, batches = encode_clip(path, mel, interpreter)
        if not batches:
            continue
        cache = {}
        margins = {}
        baseline, _, _, _ = evaluate_clip(
            pcm, batches, model, mel, "report", 0, args.pcm_budget_bytes, timing, cache,
            candidate_margins=margins,
        )
        annotations = labels[path.name]
        baseline_counts, baseline_errors = score(baseline, annotations, 0)["boundary"]
        baseline_result = baseline_counts, baseline_errors, 0
        trials = {None: baseline_result}
        uncertainty_frame = next((frame for frame in margins if margins[frame] < UNCERTAINTY_MARGIN), None)
        if margins:
            requestable_clips += 1
            # Include the current policy's request and spread the remaining trials over the recording.
            positions = list(margins)
            if uncertainty_frame is not None:
                positions.remove(uncertainty_frame)
            slots = min(len(positions), args.position_oracle - int(uncertainty_frame is not None))
            candidates = [positions[i] for i in np.linspace(0, len(positions) - 1, slots, dtype=int)]
            if uncertainty_frame is not None:
                candidates.insert(0, uncertainty_frame)
            for frame in candidates:
                trace, _, _, wire_bytes = evaluate_clip(
                    pcm, batches, model, mel, "refine-at-frame", 0, args.pcm_budget_bytes,
                    timing, cache, refine_frame=frame,
                )
                if [target for target, _ in trace["requests"]] != [frame]:
                    raise RuntimeError(f"Eligible frame {frame} was not refined in {path.name}")
                counts, errors = score(trace, annotations, 0)["boundary"]
                trials[frame] = counts, errors, wire_bytes
            candidates_tested += len(candidates)

        uncertainty = trials[uncertainty_frame]
        matched_oracle = (baseline_result if uncertainty_frame is None else
                          max((result for frame, result in trials.items() if frame is not None), key=rank))
        oracle = max(trials.values(), key=rank)
        improved_clips += rank(oracle)[0] > rank(uncertainty)[0]
        matched_improved_clips += rank(matched_oracle)[0] > rank(uncertainty)[0]
        for policy, (counts, errors, wire_bytes) in (
            ("report", baseline_result), ("uncertainty-refine", uncertainty),
            ("position-oracle-matched-requests", matched_oracle), ("position-oracle", oracle)
        ):
            policy_counts[policy].update(counts)
            policy_errors[policy].extend(errors)
            paired[policy].append([counts[key] for key in ("tp", "fp", "fn")])
            bytes_sent[policy] += wire_bytes
            requests[policy] += wire_bytes > 0
        evaluated.append(path.name)
        if len(evaluated) % 25 == 0:
            print(f"Scored request positions on {len(evaluated)}/{len(paths)} recordings", flush=True)

    rows = [
        {"policy": policy, "requests": requests[policy], "pcm_wire_bytes": bytes_sent[policy],
         "boundary": summarize(counts, policy_errors[policy]),
         "boundary_f1_delta_vs_report_ci95": paired_f1_delta(
             paired["report"], paired[policy], 2000, np.random.default_rng(args.seed))}
        for policy, counts in policy_counts.items()
    ]
    return {
        "mode": "offline request-position oracle without report deadlines or transfer delay",
        "pcm_budget_bytes_per_clip": args.pcm_budget_bytes,
        "pcm_samples_per_request": PCM_COUNT,
        "positions_per_clip_max": args.position_oracle,
        "positions_tested": candidates_tested,
        "requestable_clips": requestable_clips,
        "oracle_higher_clip_f1_than_uncertainty": improved_clips,
        "matched_oracle_higher_clip_f1_than_uncertainty": matched_improved_clips,
        "matched_oracle_delta_vs_uncertainty_ci95": paired_f1_delta(
            paired["uncertainty-refine"], paired["position-oracle-matched-requests"],
            2000, np.random.default_rng(args.seed)),
        "oracle_delta_vs_uncertainty_ci95": paired_f1_delta(
            paired["uncertainty-refine"], paired["position-oracle"], 2000, np.random.default_rng(args.seed)),
        "timing": timing, "seed": args.seed, "recordings": evaluated, "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="number of clips to sample")
    parser.add_argument("--clip", help="evaluate a single exact WAV filename")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--deadlines", type=int, nargs="+", default=[1000, 1200])
    parser.add_argument("--pcm-budget-bytes", type=int, default=9000)
    parser.add_argument("--adaptive-guard-ms", type=float, default=0, help="reserve time for boundary alignment")
    parser.add_argument("--position-oracle", type=int, metavar="N",
                        help="try up to N single-frame request positions per clip, ignoring report deadlines")
    parser.add_argument("--policies", choices=(*POLICIES, "uncertainty-refine-span", *CONTEXT_POLICIES), nargs="+", default=POLICIES)
    parser.add_argument("--output", type=Path, default=ROOT / "output/controller/usb_replay.json")
    args = parser.parse_args()
    if ((args.limit is not None and args.limit < 1) or min(args.deadlines) <= 0
            or args.pcm_budget_bytes < 0 or args.adaptive_guard_ms < 0):
        parser.error("Use a positive limit and deadlines, and a nonnegative PCM budget and guard")

    if "report" not in args.policies or len(set(args.policies)) != len(args.policies):
        parser.error("--policies must include report and only list each policy once")
    if args.position_oracle is not None and args.position_oracle < 2:
        parser.error("--position-oracle requires at least two candidate positions")

    print("Loading the released models and labeled validation audio…", flush=True)
    import numpy as np
    import tensorflow as tf
    import torch
    from usb_detect import MODEL, CHECKPOINT, load_detector

    torch.set_num_threads(1)
    model, mel, _ = load_detector(ROOT / "cache/DESED_task", CHECKPOINT)
    interpreter = tf.lite.Interpreter(model_path=str(MODEL), experimental_preserve_all_tensors=True)
    interpreter.allocate_tensors()
    root = ROOT / "data/raw/dcase2019_validation_youtube"
    labels = defaultdict(list)
    with (root / "validation.tsv").open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            label = row["event_label"]
            items = labels[row["filename"]]
            if label:
                items.append((label, float(row["onset"]), float(row["offset"])))
    paths = sorted(p for p in (root / "wav").glob("*.wav") if p.name in labels)
    if args.clip:
        paths = [path for path in paths if path.name == args.clip]
    if args.limit is not None and args.limit < len(paths):
        indexes = np.random.default_rng(args.seed).choice(len(paths), args.limit, replace=False)
        paths = [paths[i] for i in sorted(indexes)]
    timing = timings(ROOT)
    if args.position_oracle is not None:
        with torch.inference_mode():
            result = evaluate_request_positions(paths, labels, model, mel, interpreter, timing, args)
        if not result["recordings"]:
            parser.error("No eligible validation recordings")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(f"Saved {args.output} ({len(result['recordings'])} recordings)", flush=True)
        return
    totals = defaultdict(Counter)
    errors = defaultdict(list)
    latency = defaultdict(list)
    paired = defaultdict(list)
    actions = defaultdict(Counter)
    bytes_sent = Counter()
    evaluated = []
    with torch.inference_mode():
        for path in paths:
            pcm, batches = encode_clip(path, mel, interpreter)
            if not batches:
                continue
            evaluated.append(path.name)
            cache = {}
            for deadline in args.deadlines:
                request_controls = {}
                for policy in args.policies:
                    key = deadline, policy
                    trace, delays, counts, wire_bytes = evaluate_clip(
                        pcm, batches, model, mel, policy, deadline, args.pcm_budget_bytes, timing, cache, args.adaptive_guard_ms
                    )
                    if policy in (*SPAN_POLICIES[1:], *CONTEXT_POLICIES):
                        request_controls[policy] = trace["requests"]
                    for metric, (count, offsets) in score(trace, labels[path.name], deadline).items():
                        totals[key, metric].update(count)
                        errors[key, metric].extend(offsets)
                        paired[key, metric].append([count[k] for k in ("tp", "fp", "fn")])
                    latency[key].extend(delays)
                    actions[key].update(counts)
                    bytes_sent[key] += wire_bytes
                if all(p in request_controls for p in SPAN_POLICIES[1:]) and args.pcm_budget_bytes < 2 * REFINE_BUDGET_BYTES - 500:
                    # Under the default one-request budget, only replacement
                    # width may differ between the paired REFINE policies.
                    assert request_controls[SPAN_POLICIES[1]] == request_controls[SPAN_POLICIES[2]], path.name
                if all(p in request_controls for p in CONTEXT_POLICIES):
                    assert [frame for frame, _ in request_controls[CONTEXT_POLICIES[0]]] == [
                        frame for frame, _ in request_controls[CONTEXT_POLICIES[1]]
                    ], path.name
            if len(evaluated) % 25 == 0:
                print(f"Scored {len(evaluated)} recordings", flush=True)

    if not evaluated:
        parser.error("No eligible validation recordings")
    rows = []
    for key, delays in latency.items():
        deadline, policy = key
        rows.append({"deadline_ms": deadline, "policy": policy,
                     "pcm_wire_bytes": bytes_sent[key], "actions": dict(actions[key]),
                     "mean_frame_delay_ms": float(np.mean(delays)),
                     "late_frame_rate": float(np.mean(np.array(delays) > deadline)),
                     "boundary_f1_delta_vs_report_ci95": paired_f1_delta(
                         paired[(deadline, "report"), "boundary"], paired[key, "boundary"],
                         2000, np.random.default_rng(args.seed)),
                     "timely_f1_delta_vs_report_ci95": paired_f1_delta(
                         paired[(deadline, "report"), "timely_boundary"], paired[key, "timely_boundary"],
                         2000, np.random.default_rng(args.seed)),
                     **{metric: summarize(totals[key, metric], errors[key, metric])
                        for metric in ("boundary", "timely_boundary")}})
    if all(policy in args.policies for policy in SPAN_POLICIES):
        for row in rows:
            if row["policy"] == "uncertainty-refine-span":
                deadline = row["deadline_ms"]
                row["boundary_f1_delta_vs_single_refine_ci95"] = paired_f1_delta(
                    paired[(deadline, "uncertainty-refine"), "boundary"],
                    paired[(deadline, row["policy"]), "boundary"],
                    2000, np.random.default_rng(args.seed))
    if all(policy in args.policies for policy in CONTEXT_POLICIES):
        for row in rows:
            if row["policy"] == CONTEXT_POLICIES[1]:
                deadline = row["deadline_ms"]
                row["boundary_f1_delta_vs_context256_ci95"] = paired_f1_delta(
                    paired[(deadline, CONTEXT_POLICIES[0]), "boundary"],
                    paired[(deadline, row["policy"]), "boundary"],
                    2000, np.random.default_rng(args.seed))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"mode": "offline replay with measured timing", "timing": timing,
                                      "pcm_budget_bytes_per_clip": args.pcm_budget_bytes,
                                      "adaptive_guard_ms": args.adaptive_guard_ms,
                                      "context_comparison": "same frames, no request delay or contention" if any(
                                          p in CONTEXT_POLICIES for p in args.policies) else None,
                                      "seed": args.seed,
                                      "recordings": evaluated, "rows": rows},
                                     indent=2, allow_nan=False) + "\n")
    print(f"Saved {args.output} ({len(evaluated)} recordings)", flush=True)


if __name__ == "__main__":
    main()
