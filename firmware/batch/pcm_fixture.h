#pragma once
#include <stdint.h>
#include "mel_tables.h"

// Match the original window alignment. Uploads cover 28 batches (9.584 s).
constexpr int batch_count = 28;
constexpr int mel_frames = 56 + 20 * (batch_count - 1);
struct BatchFixture {
    int16_t pcm[(mel_frames - 1) * 256 + 1024];
    int8_t input[mel_frames * 128];
    int8_t output[batch_count * 640];
};
extern const BatchFixture *batch_fixture();
#define fixture_pcm (batch_fixture()->pcm)
#define expected_input (batch_fixture()->input)
#define expected_output (batch_fixture()->output)
