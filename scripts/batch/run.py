"""Paired physical REPORT and V1.3 replay on consecutive labeled WAVs."""
import argparse
import array
from contextlib import nullcontext
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import select
import sys
import termios
import time
import zlib
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from _layout import prepare

BLOCKS = 28
FRAMES = 56 + 20 * (BLOCKS - 1)
SAMPLES = (FRAMES - 1) * 256 + 1024


def fixture(path, mel, interpreter):
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio

    from distill_cnn import db_mel, normalise
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    wave = torch.from_numpy(audio.mean(axis=1))
    if rate != 16000:
        wave = torchaudio.functional.resample(wave, rate, 16000)
    if len(wave) < SAMPLES:
        raise ValueError(f"{path.name} needs at least {SAMPLES / 16000} seconds")
    pcm = np.clip(np.rint(wave[:SAMPLES].numpy() * 32768), -32768, 32767).astype("<i2")
    db = db_mel(torch.from_numpy(pcm.astype(np.float32) / 32768)[None], mel)[0].numpy()
    features = normalise(db[:, :FRAMES], "window", 2).T
    inp = interpreter.get_input_details()[0]
    scale, zero = inp["quantization"]
    quant = np.clip(np.rint(features / scale + zero), -128, 127).astype(np.int8)
    out = interpreter.get_output_details()[0]["index"]
    batches = []
    for start in range(0, FRAMES - 55, 20):
        interpreter.set_tensor(inp["index"], quant[start:start + 56][None, ..., None])
        interpreter.invoke()
        batches.append(interpreter.get_tensor(out)[0, 4:9, 0])
    expected = np.stack(batches).ravel()
    return pcm.tobytes() + quant.tobytes() + expected.tobytes(), pcm, expected


def write_all(fd, data):
    view = memoryview(data)
    while view:
        if not select.select([], [fd], [], 5)[1]:
            raise TimeoutError("USB upload stalled")
        try:
            sent = os.write(fd, view)
        except BlockingIOError:
            continue
        if sent <= 0:
            raise OSError("USB closed during upload")
        view = view[sent:]


def upload(reader, blob, link="usb"):
    deadline = time.monotonic() + 15
    while True:
        line = reader.line(deadline).strip()
        if line == f"P13 BATCH 1 {len(blob)}".encode():
            break
        if line.startswith((b"P13 BATCH", b"P13 TFLM")):
            raise ValueError("Wrong batch firmware or fixture size")
    prefix = "BLE " if link == "ble" else ""
    write_all(reader.fd, f"{prefix}LOAD {len(blob)} {zlib.crc32(blob):08x}\n".encode())
    offset = 0
    while True:
        line = reader.line(time.monotonic() + 30).strip()
        if line == b"LOADED" and offset in (0, len(blob)):
            return offset
        if line != f"SEND {offset}".encode() or offset >= len(blob):
            raise ValueError(f"Unexpected upload response {line!r}")
        chunk = blob[offset:offset + 512]
        write_all(reader.fd, chunk)
        offset += len(chunk)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--link", choices=("usb", "ble"), default="usb")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("wav", nargs="+", type=Path)
    args = parser.parse_args()
    labels = defaultdict(list)
    with args.annotations.open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            events = labels[row["filename"]]
            if row["event_label"]:
                events.append((row["event_label"], float(row["onset"]), float(row["offset"])))
    names = [p.name for p in args.wav]
    if len(set(names)) != len(names) or any(n not in labels for n in names):
        parser.error("Use distinct WAV filenames present in the annotation table")

    import torch

    runtime = prepare()
    sys.path.insert(0, str(runtime))
    sys.path[:0] = [str(runtime / "receiver"), str(runtime / "scripts")]
    from streaming_integration.engine import Engine, AudioModels
    from streaming_integration.transport import SerialTransport
    from streaming_integration.verify_wire import verify
    from pcm_usb_probe import open_usb
    from usb_detect import MODEL, CHECKPOINT, load_detector
    from tensorflow.lite.python.interpreter import Interpreter
    from score_usb_traces import score, summarize
    torch.set_num_threads(1)
    model, mel, _ = load_detector(runtime / "cache/DESED_task", CHECKPOINT)
    model.requires_grad_(False)
    audio = AudioModels(model, mel)
    audio.probabilities([torch.zeros(5, 128)], -1, None)
    config = json.loads(MODEL.with_suffix(".json").read_text())
    interpreter = Interpreter(model_path=str(MODEL), experimental_preserve_all_tensors=True)
    interpreter.allocate_tensors()
    args.out.mkdir(parents=True, exist_ok=False)
    totals = defaultdict(Counter)
    per_clip = []
    accepted = []
    errors_by_policy = defaultdict(list)
    for i, path in enumerate(args.wav):
        blob, pcm, expected = fixture(path, mel, interpreter)
        pair = {}
        for policy in (("REPORT", "V1.3") if i % 2 == 0 else ("V1.3", "REPORT")):
            prefix = args.out / f"{i:04d}-{policy}"
            wire = Path(str(prefix) + ".jsonl")
            print(f"{path.name} {policy}", flush=True)
            deadline = time.monotonic() + 10
            while not Path(args.port).exists() and time.monotonic() < deadline:
                time.sleep(.1)
            with open_usb(args.port) as reader, wire.open("x") as log:
                try:
                    setup_bytes = upload(reader, blob, args.link)
                    link_context = nullcontext((reader, {}))
                    if args.link == "ble":
                        from ble_link import open_ble
                        link_context = open_ble()
                    with link_context as (stream_reader, ble_counts):
                        transport = SerialTransport(stream_reader, 10, log)
                        engine = Engine(transport, audio, config, policy, 2026)
                        try:
                            engine.run()
                        except ValueError as error:
                            if str(error) != "Nano stream reported failure":
                                raise
                        finally:
                            trace = engine.trace()
                            trace.update(clip=path.name, transport_kind=args.link, ble_counts=dict(ble_counts),
                                         upload_payload_bytes=setup_bytes,
                                         pcm_sha256=hashlib.sha256(pcm.tobytes()).hexdigest())
                            Path(str(prefix) + ".json").write_text(json.dumps(trace))
                finally:
                    fcntl.ioctl(reader.fd, termios.TIOCMBIC, array.array("i", [termios.TIOCM_DTR]))
                    time.sleep(.15)
            rows = [json.loads(line) for line in wire.read_text().splitlines()]
            try:
                audit = verify(rows, expected, pcm)
            except AssertionError as error:
                audit = {"status": "failed", "error": str(error) or "Packet audit mismatch"}
            row = {"clip": path.name, "policy": policy, "wire_audit": audit,
                   "status": trace["status"], "error": trace["error"], "link": args.link,
                   "actions": trace["actions"], "refinements": trace["refinements"], **trace["summary"]}
            if trace["status"] == "pass" and audit["status"] == "pass" and len(trace["frames"]) == BLOCKS * 5:
                counts, errors = score(trace, labels[path.name], 2000)["timely_boundary"]
                row["timely_boundary"] = summarize(counts, errors)
                pair[policy] = counts, errors
            per_clip.append(row)
            print(row, flush=True)
            time.sleep(2)
        if len(pair) == 2:
            accepted.append(path.name)
            for policy, (counts, errors) in pair.items():
                totals[policy].update(counts)
                errors_by_policy[policy].extend(errors)
        result = {"transport": args.link, "deadline_ms": 2000, "planned_recordings": names, "attempted_pairs": i + 1,
                  "accepted_pairs": accepted, "runs": per_clip,
                  "pooled_timely_boundary": {p: summarize(c, errors_by_policy[p]) for p, c in totals.items()}}
        if accepted:
            scores = result["pooled_timely_boundary"]
            if all(scores[p]["micro_f1"] is not None for p in ("REPORT", "V1.3")):
                result["v13_minus_report_f1_percentage_points"] = 100 * (
                    scores["V1.3"]["micro_f1"] - scores["REPORT"]["micro_f1"])
        (args.out / "paired.json").write_text(json.dumps(result, indent=2))
    print(result["pooled_timely_boundary"])


if __name__ == "__main__":
    main()
