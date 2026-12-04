"""Run the frozen DCASE BiGRU on int8 features arriving from a Nano over USB."""

import argparse
import hashlib
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from controller import BUFFER_SAMPLES, choose_action
from pcm_usb_probe import ROOT, open_usb, read_features, request

sys.path.insert(0, str(ROOT))
from scripts.pretrained_sed import CHECKPOINT, CLASSES, load_detector, normalized_mel

MODEL = ROOT / "models/distill/ds_w0125_window2/student_int8_block5.tflite"


class EventReporter:
    def __init__(self, classes):
        self.classes = classes
        self.active = np.zeros(len(classes), dtype=bool)

    def accept(self, scores, audio_sample):
        active = scores >= np.where(self.active, 0.3, 0.5)
        for idx in np.flatnonzero(active != self.active):
            yield {
                "event": self.classes[idx],
                "boundary": "onset" if active[idx] else "offset",
                "audio_sample": audio_sample,
                "score": round(float(scores[idx]), 4),
            }
        self.active = active


def stream_metadata(reader, expected_model, timeout):
    deadline = time.monotonic() + timeout
    seen_model = None
    while True:
        line = reader.line(deadline)
        if line.startswith(b"P13 TFLM model="):
            seen_model = line.split()[2].split(b"=", 1)[1].decode("ascii")
        elif line == b"PCM STREAM\n":
            if seen_model != expected_model:
                raise ValueError(f"Expected board model {expected_model}, got {seen_model}. Reset and check the firmware.")
            return
        elif line.startswith((b"PCM READY ", b"P13 PCM FAIL", b"P13 TFLM FAIL")):
            raise ValueError(f"Expected feature stream firmware, received {line.decode().strip()}")


def predict(model, features):
    prefix = torch.cat(features).unsqueeze(0)
    context, _ = model.rnn.rnn(prefix)
    return torch.sigmoid(model.dense(context))[0].numpy()


def encode_pcm_features(model, mel, pcm):
    """Full-CNN features of an aligned chunk using chunk-local min/max."""
    wave = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    log_mel = normalized_mel(torch.from_numpy(wave)[None], mel)[:, :, :len(wave) // mel.hop_length]
    return model.cnn(log_mel.transpose(1, 2).unsqueeze(1))[0, :, :, 0].transpose(0, 1)



def refine_frame(reader, model, mel, features, scores, first, frame, label, stride,
                 timeout, on_feature):
    """Replace one chosen feature with the full CNN output from aligned PCM."""
    sample = first + frame * stride
    count = 4 * stride
    start = max(0, sample - 2 * stride)
    status, pcm, rtt_ms, wire_bytes = request(reader, frame + 1, start, count, timeout, on_feature)
    trace = {"action": "REFINE", "status": status, "audio_sample": int(sample),
             "class": CLASSES[label], "request_start_sample": int(start),
             "request_samples": count, "wire_bytes": wire_bytes, "rtt_ms": round(rtt_ms, 3),
             "score_before": round(float(scores[frame, label]), 4)}
    if status == "OK":
        begin = time.monotonic()
        replacement = encode_pcm_features(model, mel, pcm)[(sample - start) // stride]
        batch, index = divmod(frame, len(features[0]))
        features[batch][index] = replacement
        scores = predict(model, features)
        trace["compute_ms"] = round((time.monotonic() - begin) * 1000, 3)
        trace["score_after"] = round(float(scores[frame, label]), 4)
    print(json.dumps(trace), flush=True)
    return scores, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", help="the Nano USB CDC port")
    parser.add_argument("--timeout", type=float, default=10)
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--lookahead-batches", type=int, choices=[0, 1], default=0,
                        help="wait for one more feature batch before reporting")
    policy.add_argument("--refine-probe", action="store_true",
                        help="request one PCM segment and refine one frame before reporting")
    policy.add_argument("--adaptive", action="store_true", help="choose REPORT, LOOKAHEAD or REFINE online")
    parser.add_argument("--deadline-ms", type=float, default=1000)
    parser.add_argument("--pcm-budget-bytes", type=int, default=9000, help="total adaptive PCM request/response budget")
    parser.add_argument("--trace", type=Path, help="save a JSON report for scoring")
    parser.add_argument("--clip", help="exact WAV filename in the validation annotations")
    args = parser.parse_args()
    if args.trace and not args.clip:
        parser.error("--trace requires --clip")
    if args.deadline_ms <= 0 or args.pcm_budget_bytes < 0:
        parser.error("Deadline must be positive and byte budget must be nonnegative")

    config = json.loads(MODEL.with_suffix(".json").read_text())
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != config["model_sha256"]:
        raise ValueError("Model weights do not match the quantization metadata")
    scale = config["output_scale"]
    zero = config["output_zero_point"]
    stride = config["feature_stride_samples"]
    rate = config["sample_rate_hz"]
    dimensions = config["feature_dimensions"]

    print("Loading DCASE 2023 BiGRU on the Mac…", flush=True)
    model, mel, _ = load_detector(ROOT / "cache/DESED_task", CHECKPOINT)
    torch.set_num_threads(1)
    reporter = EventReporter(CLASSES)
    features = []
    frame_count = 0
    next_sample = None
    first_sample = None
    reported = 0
    scores = None
    pending = deque()
    waited = None
    pcm_bytes = 0
    late_frames = 0
    frame_reports = []
    boundary_reports = []
    decisions = []
    refinements = []

    def report_until(stop, ready_ms, terminal=False):
        nonlocal reported, late_frames
        report_ms = (time.monotonic() - host_start) * 1000
        for idx in range(reported, stop):
            sample = first_sample + idx * stride
            # The host stream header is an approximate replay start marker.
            nominal_delay_ms = report_ms - (sample + stride) * 1000 / rate
            late_frames += nominal_delay_ms > args.deadline_ms
            if args.trace:
                frame_reports.append({
                    "audio_sample": sample,
                    "host_report_ms": round(report_ms, 3),
                    "terminal_flush": terminal,
                    "scores": [round(float(value), 6) for value in scores[idx]],
                })
            for event in reporter.accept(scores[idx], sample):
                event["audio_s"] = sample / rate
                event["host_report_ms"] = round(report_ms, 3)
                event["board_context_ready_ms"] = ready_ms
                event["terminal_flush"] = terminal
                event["nominal_frame_end_delay_ms"] = round(nominal_delay_ms, 3)
                boundary_reports.append(event)
                print(json.dumps(event), flush=True)
        print(f"report_first={first_sample + reported * stride} frames={stop - reported} "
              f"board_context_ready_ms={ready_ms} host_report_ms={report_ms:.3f} "
              f"terminal_flush={int(terminal)}", flush=True)
        reported = stop
    with open_usb(args.port) as reader, torch.inference_mode():
        stream_metadata(reader, config["firmware_model"], args.timeout)
        host_start = time.monotonic()

        def on_feature(header, request_deadline):
            packet = read_features(reader, header, request_deadline)
            pending.append((*packet, time.monotonic()))

        while True:
            deadline = time.monotonic() + args.timeout
            if pending:
                first, captured, board_ready_ms, data, received = pending.popleft()
            else:
                line = reader.line(deadline)
                if line == b"PCM STREAM_END PASS\n":
                    break
                if line == b"PCM STREAM_END FAIL\n":
                    raise ValueError("Nano reported a paced replay check failure")
                first, captured, board_ready_ms, data = read_features(reader, line, deadline)
                received = time.monotonic()
            if next_sample is not None and first != next_sample:
                raise ValueError(f"Expected feature sample {next_sample}, got {first}")
            if first_sample is None:
                first_sample = first
            feature_batch = np.frombuffer(data, dtype=np.int8).reshape(-1, dimensions)
            next_sample = first + len(feature_batch) * stride
            features.append(torch.from_numpy((feature_batch.astype(np.float32) - zero) * scale))
            start = time.monotonic()
            # All features in this batch are available now. Previously reported
            # frames are never revised when a later batch arrives.
            scores = predict(model, features)
            latest = scores[-len(feature_batch):]
            report_time = time.monotonic()
            print(
                f"feature_first={first} frames={len(latest)} captured={captured} "
                f"board_ready_ms={board_ready_ms} host_receive_ms={(received - host_start) * 1000:.3f} "
                f"bigru_ms={(report_time - start) * 1000:.3f} "
                f"max_score={latest.max():.4f} top_class={CLASSES[latest.max(axis=0).argmax()]}",
                flush=True,
            )
            if args.refine_probe and frame_count == 0:
                frame, label = np.unravel_index(np.abs(scores - 0.5).argmin(), scores.shape)
                scores, refinement = refine_frame(reader, model, mel, features, scores,
                                            first_sample, int(frame), int(label), stride,
                                            args.timeout, on_feature)
                refinements.append(refinement)
                pcm_bytes += refinement["wire_bytes"]

            frame_count += len(feature_batch)
            if not args.adaptive:
                stop = frame_count - args.lookahead_batches * len(feature_batch)
                if stop > reported:
                    report_until(stop, board_ready_ms)
                continue

            while reported < frame_count:
                sample = first_sample + reported * stride
                now = time.monotonic()
                host_elapsed_ms = (now - host_start) * 1000
                elapsed_after_read = now - received
                slack_ms = args.deadline_ms + (sample + stride) * 1000 / rate - max(
                    host_elapsed_ms, board_ready_ms + elapsed_after_read * 1000
                )
                thresholds = np.where(reporter.active, 0.3, 0.5)
                margins = np.abs(scores[reported] - thresholds)
                label = int(margins.argmin())
                pcm_start = max(0, sample - 2 * stride)
                # Include a cushion for audio captured since this batch was read.
                oldest_estimate = captured + int((elapsed_after_read + 0.1) * rate) - BUFFER_SAMPLES
                pcm_available = pcm_start >= oldest_estimate and pcm_start + 4 * stride <= captured
                action, reason = choose_action(float(margins[label]), slack_ms, pcm_available,
                                               args.pcm_budget_bytes - pcm_bytes, waited == reported)
                decision = {"decision": action, "audio_sample": sample, "class": CLASSES[label],
                            "score": round(float(scores[reported, label]), 4),
                            "slack_ms": round(slack_ms, 3), "reason": reason}
                decisions.append(decision)
                print(json.dumps(decision), flush=True)
                if action == "LOOKAHEAD":
                    waited = reported
                    break
                if action == "REFINE":
                    scores, refinement = refine_frame(reader, model, mel, features, scores, first_sample,
                                                reported, label, stride, args.timeout, on_feature)
                    refinements.append(refinement)
                    pcm_bytes += refinement["wire_bytes"]
                report_until(reported + 1, board_ready_ms)

        if frame_count > reported:
            report_until(frame_count, board_ready_ms, terminal=True)

    if frame_count == 0:
        raise ValueError("Nano finished without sending any features")
    active = [label for label, is_active in zip(CLASSES, reporter.active) if is_active]
    if args.trace:
        policy_name = ("adaptive" if args.adaptive else "refine-probe" if args.refine_probe else
                       "lookahead-one-batch" if args.lookahead_batches else "report")
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        args.trace.write_text(json.dumps({
            "clip": args.clip, "policy": policy_name, "model": config["firmware_model"],
            "deadline_ms": args.deadline_ms, "pcm_budget_bytes": args.pcm_budget_bytes,
            "pcm_wire_bytes": pcm_bytes, "sample_rate_hz": rate, "feature_stride_samples": stride,
            "coverage_samples": [first_sample, next_sample], "classes": list(CLASSES),
            "host_time_origin": "receipt of stream header; approximate replay start",
            "frames": frame_reports, "events": boundary_reports, "decisions": decisions,
            "refinements": refinements,
        }, indent=2) + "\n")
        print(f"Saved {args.trace}")
    print(f"P13 USB DETECT PASS frames={frame_count} nominal_late_frames={late_frames} "
          f"pcm_wire_bytes={pcm_bytes} active_at_end={json.dumps(active)}")


if __name__ == "__main__":
    main()
