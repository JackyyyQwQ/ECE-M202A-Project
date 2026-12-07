"""Build a local Nano PCM fixture and Python references from a validation WAV."""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import tensorflow as tf
import torch
import torchaudio

from distill_cnn import OUT, RELEASED, ROOT, db_mel, normalise
from scripts.pretrained_sed import CHECKPOINT, load_detector


def c_array(name, c_type, values):
    flat = values.ravel()
    floating = c_type == "float"
    rows = [
        ", ".join(f"{value:.9e}f" if floating else str(int(value)) for value in flat[i:i + 12])
        for i in range(0, len(flat), 12)
    ]
    return f"static const {c_type} {name}[] = {{\n    " + ",\n    ".join(rows) + "\n};\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", help="a validation WAV of at least 2.224 seconds")
    parser.add_argument("--run", default="ds_w025_window2", help="student run to use for the five-frame reference")
    parser.add_argument("--blocks", type=int, default=5,
                        help="number of five-feature batches (5–28, each extra batch adds 320 ms)")
    parser.add_argument("--output", type=Path, help="write a fixture to a separate file")
    parser.add_argument("--upstream", type=Path, default=ROOT / "cache/DESED_task")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    if not 5 <= args.blocks <= 28:
        parser.error("--blocks must be between 5 and 28")
    audio, rate = sf.read(args.wav, dtype="float32", always_2d=True)
    audio = torch.from_numpy(audio.mean(axis=1))
    if rate != 16000:
        audio = torchaudio.functional.resample(audio, rate, 16000)

    window, blocks, advance = 56, args.blocks, 20
    frames = window + (blocks - 1) * advance
    samples = (frames - 1) * 256 + 1024
    if audio.numel() < samples:
        parser.error(f"need {samples} samples at 16 kHz")
    pcm = np.clip(np.rint(audio[:samples].numpy() * 32768), -32768, 32767).astype(np.int16)

    _, mel, _ = load_detector(args.upstream, args.checkpoint)
    if (mel.n_fft, mel.hop_length, mel.n_mels) != (2048, 256, 128):
        raise ValueError("The fixture requires the 2048-point, 128-band frontend")
    db = db_mel(torch.from_numpy(pcm.astype(np.float32) / 32768)[None], mel)[0].numpy()
    features = normalise(db[:, :frames], "window", 2).T

    model = OUT / f"{args.run}_block5" / "student_int8.tflite"
    if not model.is_file():
        model = RELEASED / args.run / "student_int8_block5.tflite"
    interpreter = tf.lite.Interpreter(model_path=str(model), experimental_preserve_all_tensors=True)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    if tuple(inp["shape"]) != (1, window, 128, 1) or inp["dtype"] != np.int8:
        raise ValueError("Expected the five-feature int8 model")
    scale, zero_point = inp["quantization"]
    quantized = np.clip(np.rint(features / scale + zero_point), -128, 127).astype(np.int8)
    outputs = []
    for block in range(blocks):
        start = block * advance
        interpreter.set_tensor(inp["index"], quantized[start:start + window][None, ..., None])
        interpreter.invoke()
        outputs.append(interpreter.get_tensor(out["index"])[0, 4:9, 0, :])

    # Store only the nonzero span of each mel filter.
    weights, first, offsets = [], [], [0]
    for band in mel.mel_scale.fb.numpy().T:
        active = np.flatnonzero(band)
        first.append(active[0])
        weights.extend(band[active[0]:active[-1] + 1])
        offsets.append(len(weights))

    arrays = [
        ("fixture_pcm", "int16_t", pcm),
        ("hamming", "float", mel.spectrogram.window.numpy()),
        ("mel_first", "uint16_t", np.array(first)),
        ("mel_offset", "uint16_t", np.array(offsets)),
        ("mel_weights", "float", np.array(weights)),
        ("expected_input", "int8_t", quantized),
        ("expected_output", "int8_t", np.stack(outputs)),
    ]
    probe_root = ROOT / "output/nano-probe"
    if args.run != "ds_w025_window2":
        probe_root = probe_root / "fixtures" / args.run
    dest = args.output or probe_root / "pcm_fixture.h"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("#pragma once\n#include <stdint.h>\n" + "".join(c_array(*entry) for entry in arrays))
    print(f"Saved {dest} ({samples} PCM samples, {blocks} reference blocks)")


if __name__ == "__main__":
    main()
