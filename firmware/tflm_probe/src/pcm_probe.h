#pragma once

namespace tflite {
class MicroInterpreter;
}

int run_pcm_probe(tflite::MicroInterpreter &interpreter);
