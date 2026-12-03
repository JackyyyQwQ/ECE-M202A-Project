#include "pcm_probe.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <dsp/transform_functions.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <zephyr/kernel.h>
#include <zephyr/sys/printk.h>

#include "pcm_fixture.h"
#ifdef P13_PACED_REPLAY
#include "pcm_replay.h"
#endif

namespace {
constexpr int fft_size = 2048;
constexpr int hop = 256;
constexpr int bands = 128;
constexpr int history = 125;  // 2 s at a 16 ms mel hop.
constexpr int window = 56;
constexpr int advance = 20;
constexpr int output_frames = 5;
constexpr int first_output = 4;
constexpr int frames = sizeof(expected_input) / bands;
constexpr int blocks = 1 + (frames - window) / advance;

static_assert(sizeof(fixture_pcm) / sizeof(fixture_pcm[0]) ==
	      (frames - 1) * hop + fft_size / 2);
static_assert(sizeof(expected_output) == blocks * output_frames * bands);

float fft_input[fft_size], fft_output[fft_size];
float mel_min[history], mel_max[history];
int8_t feature_window[window * bands];

struct FrontendCycles {
	uint32_t window_fft;
	uint32_t magnitude;
	uint32_t mel_db;
	uint32_t normalize;
};

void prepare_frame(arm_rfft_fast_instance_f32 &fft, const int16_t *pcm, int frame, int8_t *target,
		   float scale, int zero_point, FrontendCycles &cycles)
{
	uint32_t start = k_cycle_get_32();
	int left = frame * hop - fft_size / 2;
	int first = std::max(left, 0);
	for (int i = 0; i < fft_size; ++i) {
		// Match the centered STFT's reflection at the beginning of the clip.
		int sample = left + i;
		fft_input[i] = pcm[std::abs(sample) - first] * (1.0f / 32768) * hamming[i];
	}
	arm_rfft_fast_f32(&fft, fft_input, fft_output, 0);
	uint32_t boundary = k_cycle_get_32();
	cycles.window_fft += boundary - start;
	start = boundary;
	// CMSIS packs DC and Nyquist in the first two slots.
	fft_input[0] = std::fabs(fft_output[0]);
	fft_input[fft_size / 2] = std::fabs(fft_output[1]);
	for (int i = 1; i < fft_size / 2; ++i) {
		float real = fft_output[2 * i];
		float imag = fft_output[2 * i + 1];
		fft_input[i] = std::sqrt(real * real + imag * imag);
	}
	boundary = k_cycle_get_32();
	cycles.magnitude += boundary - start;
	start = boundary;
	float db[bands];
	for (int band = 0; band < bands; ++band) {
		float magnitude = 0;
		int bin = mel_first[band];
		for (int i = mel_offset[band]; i < mel_offset[band + 1]; ++i) {
			magnitude += fft_input[bin++] * mel_weights[i];
		}
		db[band] = std::clamp(20.0f * std::log10(std::max(magnitude, 1e-5f)), -50.0f, 80.0f);
	}
	boundary = k_cycle_get_32();
	cycles.mel_db += boundary - start;
	start = boundary;
	mel_min[frame % history] = *std::min_element(db, db + bands);
	mel_max[frame % history] = *std::max_element(db, db + bands);
	int count = std::min(frame + 1, history);
	float low = *std::min_element(mel_min, mel_min + count);
	float high = *std::max_element(mel_max, mel_max + count);
	for (int band = 0; band < bands; ++band) {
		float normalized = (db[band] - low) / (high - low + 1e-8f);
		int q = static_cast<int>(std::nearbyint(normalized / scale + zero_point));
		target[band] = static_cast<int8_t>(std::clamp(q, -128, 127));
	}
	cycles.normalize += k_cycle_get_32() - start;
}

int max_difference(const int8_t *actual, const int8_t *expected, int count)
{
	int error = 0;
	for (int i = 0; i < count; ++i) {
		error = std::max(error, std::abs(actual[i] - expected[i]));
	}
	return error;
}
} // namespace

int run_pcm_probe(tflite::MicroInterpreter &interpreter)
{
	arm_rfft_fast_instance_f32 fft;
	if (arm_rfft_fast_init_2048_f32(&fft) != ARM_MATH_SUCCESS) {
		printk("P13 PCM FAIL: FFT init\n");
		return 1;
	}
	TfLiteTensor *in = interpreter.input(0);
	const TfLiteTensor *out = interpreter.output(0);
	int mel_frame = 0;
	int max_input_error = 0;
	int max_output_error = 0;
#ifdef P13_PCM_STREAM
	if (!pcm_replay_start_stream()) {
		return 1;
	}
#endif
#ifdef P13_PACED_REPLAY
	static int16_t pcm_window[fft_size];
	int64_t replay_start_ms = k_uptime_get();
	pcm_replay_start(fixture_pcm, sizeof(fixture_pcm) / sizeof(fixture_pcm[0]));
#endif
	for (int block = 0; block < blocks; ++block) {
		uint32_t start = k_cycle_get_32();
		FrontendCycles stage{};
		uint32_t wait_cycles = 0;
		int keep = block == 0 ? 0 : window - advance;
		std::memmove(feature_window, feature_window + advance * bands, keep * bands);
		for (int i = keep; i < window; ++i) {
			int left = mel_frame * hop - fft_size / 2;
			int first = std::max(left, 0);
#ifdef P13_PACED_REPLAY
			int end = std::max(left + fft_size, 1 - left);
			uint32_t wait_start = k_cycle_get_32();
			if (!pcm_replay_read(first, end - first, pcm_window)) {
#ifdef P13_PCM_STREAM
				pcm_replay_end_stream(false);
#else
				printk("P13 PCM FAIL: ring read at mel frame %d\n", mel_frame);
#endif
				return 1;
			}
			wait_cycles += k_cycle_get_32() - wait_start;
			const int16_t *pcm = pcm_window;
#else
			const int16_t *pcm = fixture_pcm + first;
#endif
			prepare_frame(fft, pcm, mel_frame++, feature_window + i * bands,
				      in->params.scale, in->params.zero_point, stage);
		}
		std::memcpy(in->data.int8, feature_window, sizeof(feature_window));
		[[maybe_unused]] uint32_t frontend_cycles = k_cycle_get_32() - start - wait_cycles;
		int input_error = max_difference(in->data.int8, expected_input + block * advance * bands,
						 window * bands);
		start = k_cycle_get_32();
		TfLiteStatus status = interpreter.Invoke();
		[[maybe_unused]] uint32_t cnn_cycles = k_cycle_get_32() - start;
#ifdef P13_PACED_REPLAY
		uint32_t ready_ms = static_cast<uint32_t>(k_uptime_get() - replay_start_ms);
		uint32_t captured = pcm_replay_captured();
#ifndef P13_PCM_STREAM
		int needed = (mel_frame - 1) * hop + fft_size / 2;
		printk("pcm_paced=%d ready_ms=%u captured=%u needed=%d backlog_samples=%d read_wait_us=%u\n",
		       block, ready_ms, captured, needed, static_cast<int>(captured) - needed,
		       k_cyc_to_us_floor32(wait_cycles));
#endif
#endif
		if (status != kTfLiteOk) {
#ifdef P13_PCM_STREAM
			pcm_replay_end_stream(false);
#else
			printk("P13 PCM FAIL: Invoke\n");
#endif
			return 1;
		}
		int output_error = max_difference(out->data.int8 + first_output * bands,
						  expected_output + block * output_frames * bands,
						  output_frames * bands);
		max_input_error = std::max(max_input_error, input_error);
		max_output_error = std::max(max_output_error, output_error);
#ifdef P13_PCM_STREAM
		if (!pcm_replay_send_features((block * advance + 4 * first_output) * hop,
					      captured, ready_ms, out->data.int8 + first_output * bands)) {
			pcm_replay_end_stream(false);
			return 1;
		}
#else
		printk("pcm_block=%d first_feature_sample=%d frontend_us=%u cnn_us=%u input_max_lsb=%d output_max_lsb=%d\n",
		       block, (block * advance + 4 * first_output) * hop,
		       k_cyc_to_us_floor32(frontend_cycles), k_cyc_to_us_floor32(cnn_cycles),
		       input_error, output_error);
		printk("pcm_profile=%d window_fft_us=%u magnitude_us=%u mel_db_us=%u normalize_us=%u\n",
		       block, k_cyc_to_us_floor32(stage.window_fft), k_cyc_to_us_floor32(stage.magnitude),
		       k_cyc_to_us_floor32(stage.mel_db), k_cyc_to_us_floor32(stage.normalize));
#endif
	}
	bool pass = max_input_error <= 1 && max_output_error <= 1;
#ifdef P13_PACED_REPLAY
	pass = pcm_replay_verify() && pass;
#endif
#ifdef P13_PCM_STREAM
	pcm_replay_end_stream(pass);
#else
	printk("P13 PCM %s\n", pass ? "PASS" : "FAIL");
#ifdef P13_PCM_USB
	if (pass) {
		pcm_replay_serve_usb();
	}
#endif
#endif
	return pass ? 0 : 1;
}
