"""Compare policies on the same labeled USB replays using boundary F1."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def reference_boundaries(events, start, end):
    for label, onset, offset in events:
        for kind, timestamp, tolerance in (
            ("onset", onset, 0.2),
            ("offset", offset, max(0.2, 0.2 * (offset - onset))),
        ):
            if start <= timestamp < end:
                yield (label, kind), (timestamp, tolerance)


def score(trace, events, deadline_ms):
    rate = trace["sample_rate_hz"]
    start, end = (sample / rate for sample in trace["coverage_samples"])
    ref = defaultdict(list)
    pred = defaultdict(list)
    for key, boundary in reference_boundaries(events, start, end):
        ref[key].append(boundary)
    for row in trace["events"]:
        pred[row["event"], row["boundary"]].append(
            (row["audio_sample"] / rate, row["host_report_ms"])
        )
    results = {}
    for metric, limit in (("boundary", None), ("timely_boundary", deadline_ms)):
        counts = Counter()
        errors = []
        for key in ref.keys() | pred.keys():
            target = ref[key]
            reported = pred[key]
            # All invalid edges cost more than every possible valid assignment.
            # Valid costs minimize timing error after maximizing match count.
            invalid = len(reported) + len(target) + 1
            cost = np.full((len(reported), len(target)), float(invalid))
            for i, (timestamp, report_ms) in enumerate(reported):
                for j, (reference_s, tolerance) in enumerate(target):
                    error = abs(timestamp - reference_s)
                    if error <= tolerance and (limit is None or report_ms <= reference_s * 1000 + limit):
                        cost[i, j] = error / tolerance
            rows, cols = linear_sum_assignment(cost)
            matches = [(i, j) for i, j in zip(rows, cols) if cost[i, j] < invalid]
            counts.update(tp=len(matches), fp=len(reported) - len(matches), fn=len(target) - len(matches))
            errors.extend(abs(reported[i][0] - target[j][0]) * 1000 for i, j in matches)
        results[metric] = counts, errors
    return results


def summarize(counts, errors):
    tp, fp, fn = (counts.get(key, 0) for key in ("tp", "fp", "fn"))
    denom = 2 * tp + fp + fn
    return {"tp": tp, "fp": fp, "fn": fn, "micro_f1": 2 * tp / denom if denom else None,
            "mae_ms": sum(errors) / len(errors) if errors else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--deadline-ms", type=float, required=True, help="same scoring deadline for all policies")
    args = parser.parse_args()
    if args.deadline_ms <= 0:
        parser.error("Deadline must be positive")
    annotations = defaultdict(list)
    with args.annotations.open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            items = annotations[row["filename"]]
            if row["event_label"]:
                items.append((row["event_label"], float(row["onset"]), float(row["offset"])))

    groups = defaultdict(dict)
    for path in args.traces:
        trace = json.loads(path.read_text())
        clip = trace["clip"]
        if clip not in annotations:
            parser.error(f"No reference rows for {clip}")
        key = trace["policy"]
        if clip in groups[key]:
            parser.error(f"Duplicate trace for {key} on {clip}")
        if key == "adaptive" and trace["deadline_ms"] != args.deadline_ms:
            parser.error("Adaptive traces must use the requested deadline")
        groups[key][clip] = trace

    baseline = next(iter(groups.values()))
    for key, clips in groups.items():
        for clip, trace in clips.items():
            if clip not in baseline or any(trace[field] != baseline[clip][field]
                                          for field in ("coverage_samples", "sample_rate_hz", "model")):
                parser.error(f"Clip coverage or model differs for {key} on {clip}")
        if clips.keys() != baseline.keys():
            parser.error("Each policy must cover the same recordings")

        totals = defaultdict(Counter)
        errors = defaultdict(list)
        for clip, trace in clips.items():
            for metric, (counts, offsets) in score(trace, annotations[clip], args.deadline_ms).items():
                totals[metric].update(counts)
                errors[metric].extend(offsets)
        print(json.dumps({"policy": key, "clips": len(clips), "deadline_ms": args.deadline_ms,
                          "pcm_wire_bytes": sum(t["pcm_wire_bytes"] for t in clips.values()),
                          **{metric: summarize(counts, errors[metric]) for metric, counts in totals.items()}}))


if __name__ == "__main__":
    main()
