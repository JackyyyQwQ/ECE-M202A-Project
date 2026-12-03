#include "pcm_replay.h"

#include <algorithm>
#include <cstring>
#include <zephyr/kernel.h>
#include <zephyr/sys/printk.h>

extern "C" {
#include "pcm_ring.h"
}

namespace {
constexpr uint32_t chunk_samples = 256;  // 16 ms at 16 kHz.
constexpr uint32_t capacity = 32000;     // Two seconds of PCM history.
constexpr uint32_t request_samples = 4000;
int16_t storage[capacity];
pcm_ring ring;
const int16_t *recording;
uint32_t recording_count;
uint32_t missed_ticks;
k_thread producer;
K_THREAD_STACK_DEFINE(producer_stack, 1024);
K_MUTEX_DEFINE(history_lock);
K_SEM_DEFINE(samples_ready, 0, 1);
K_TIMER_DEFINE(replay_timer, nullptr, nullptr);

void replay(void *, void *, void *)
{
	uint32_t written = 0;
	while (written < recording_count) {
		uint32_t ticks = k_timer_status_sync(&replay_timer);
		missed_ticks += ticks - 1;
		for (uint32_t i = 0; i < ticks && written < recording_count; ++i) {
			uint32_t count = std::min(chunk_samples, recording_count - written);
			k_mutex_lock(&history_lock, K_FOREVER);
			pcm_ring_write(&ring, recording + written, count);
			k_mutex_unlock(&history_lock);
			written += count;
		}
		k_sem_give(&samples_ready);
	}
	k_timer_stop(&replay_timer);
}
} // namespace

void pcm_replay_start(const int16_t *samples, uint32_t count)
{
	recording = samples;
	recording_count = count;
	pcm_ring_init(&ring, storage, capacity);
	k_timer_start(&replay_timer, K_MSEC(16), K_MSEC(16));
	k_thread_create(&producer, producer_stack, K_THREAD_STACK_SIZEOF(producer_stack),
			replay, nullptr, nullptr, nullptr, K_PRIO_COOP(1), 0, K_NO_WAIT);
}

bool pcm_replay_read(uint32_t first, uint32_t count, int16_t *out)
{
	for (;;) {
		k_mutex_lock(&history_lock, K_FOREVER);
		pcm_status status = pcm_ring_read(&ring, first, count, out);
		k_mutex_unlock(&history_lock);
		if (status != PCM_NOT_YET_RECORDED) {
			return status == PCM_OK;
		}
		if (k_sem_take(&samples_ready, K_MSEC(500)) != 0) {
			return false;
		}
	}
}

uint32_t pcm_replay_captured()
{
	k_mutex_lock(&history_lock, K_FOREVER);
	uint32_t captured = static_cast<uint32_t>(ring.written);
	k_mutex_unlock(&history_lock);
	return captured;
}

bool pcm_replay_verify()
{
	if (k_thread_join(&producer, K_MSEC(500)) != 0) {
		printk("P13 PCM RING FAIL: producer did not finish\n");
		return false;
	}
	if (recording_count <= capacity || recording_count < request_samples) {
		return false;
	}
	// The 250 ms interval straddles the physical end of the ring on this fixture.
	uint32_t start = recording_count - request_samples;
	pcm_transfer transfer{};
	pcm_status status = pcm_transfer_begin(&transfer, &ring, 1, start, request_samples);
	int16_t chunk[chunk_samples];
	bool matches = status == PCM_OK;
	uint32_t received = 0;
	while (matches && transfer.active) {
		uint32_t offset, count;
		status = pcm_transfer_next(&transfer, &ring, chunk_samples, chunk, &offset, &count);
		matches = status == PCM_OK && offset == received &&
			  std::memcmp(chunk, recording + start + offset, count * sizeof(int16_t)) == 0;
		received += count;
	}
	bool expired = pcm_ring_check(&ring, 0, 1) == PCM_OVERWRITTEN;
	printk("pcm_ring captured=%u missed_ticks=%u request_start=%u request_samples=%u expired=%u\n",
	       pcm_replay_captured(), missed_ticks, start, received, (unsigned)expired);
	return matches && received == request_samples && expired && missed_ticks == 0;
}
