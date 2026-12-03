#pragma once

#include <cstdint>

void pcm_replay_start(const int16_t *samples, uint32_t count);
bool pcm_replay_read(uint32_t first, uint32_t count, int16_t *out);
uint32_t pcm_replay_captured();
bool pcm_replay_verify();
