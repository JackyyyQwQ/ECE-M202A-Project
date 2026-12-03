#pragma once

#include <cstdint>

void pcm_replay_start(const int16_t *samples, uint32_t count);
bool pcm_replay_read(uint32_t first, uint32_t count, int16_t *out);
uint32_t pcm_replay_captured();
bool pcm_replay_verify();

void pcm_replay_serve_usb();

bool pcm_replay_start_stream();
bool pcm_replay_send_features(uint32_t first_sample, uint32_t captured, uint32_t ready_ms,
			      const int8_t *features);
void pcm_replay_end_stream(bool pass);
