#include "pcm_replay.h"

#include <algorithm>
#include <cstring>
#ifdef P13_PCM_USB
#include <cstdio>
#include <zephyr/drivers/uart.h>
#endif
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
		#ifndef P13_PCM_STREAM
		printk("P13 PCM RING FAIL: producer did not finish\n");
#endif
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
#ifndef P13_PCM_STREAM
	printk("pcm_ring captured=%u missed_ticks=%u request_start=%u request_samples=%u expired=%u\n",
	       pcm_replay_captured(), missed_ticks, start, received, (unsigned)expired);
#endif
	return matches && received == request_samples && expired && missed_ticks == 0;
}

#ifdef P13_PCM_USB
namespace {
const device *const usb = DEVICE_DT_GET(DT_CHOSEN(zephyr_console));

void write_usb(const char *text)
{
	while (*text) {
		uart_poll_out(usb, static_cast<uint8_t>(*text++));
	}
}

#ifdef P13_PCM_STREAM
constexpr int feature_bytes = 5 * 128;
struct StreamPacket {
	uint32_t first_sample;
	uint32_t captured;
	uint32_t ready_ms;
	int result;  // 0 = feature batch, +1/-1 = stream pass/fail.
	int8_t features[feature_bytes];
};
K_MSGQ_DEFINE(stream_queue, sizeof(StreamPacket), 3, 4);
K_THREAD_STACK_DEFINE(usb_stack, 3072);
k_thread usb_thread;

bool send_stream_packet()
{
	StreamPacket packet;
	if (k_msgq_get(&stream_queue, &packet, K_NO_WAIT) != 0) {
		return false;
	}
	char header[80];
	if (packet.result != 0) {
		std::snprintf(header, sizeof(header), "PCM STREAM_END %s\n",
			      packet.result > 0 ? "PASS" : "FAIL");
		write_usb(header);
		return true;
	}
	std::snprintf(header, sizeof(header), "FEAT %u %u %u %u\n", packet.first_sample,
		      packet.captured, packet.ready_ms, (unsigned)feature_bytes);
	write_usb(header);
	for (auto value : packet.features) {
		uart_poll_out(usb, static_cast<uint8_t>(value));
	}
	return true;
}
#endif

const char *status_name(pcm_status status)
{
	switch (status) {
	case PCM_OK: return "OK";
	case PCM_OVERWRITTEN: return "OVERWRITTEN";
	case PCM_NOT_YET_RECORDED: return "FUTURE";
	default: return "INVALID";
	}
}

void serve_request(const char *line)
{
	unsigned id = 0, first = 0, count = 0;
	char extra;
	char header[72];
	pcm_status status = PCM_INVALID;
	if (std::sscanf(line, "READ %u %u %u %c", &id, &first, &count, &extra) == 3 &&
	    id > 0 && id <= UINT16_MAX && count <= 8000) {
		pcm_transfer transfer{};
		k_mutex_lock(&history_lock, K_FOREVER);
		status = pcm_transfer_begin(&transfer, &ring, id, first, count);
		k_mutex_unlock(&history_lock);
		int16_t samples[chunk_samples];
		while (status == PCM_OK && transfer.active) {
			uint32_t offset, length;
			k_mutex_lock(&history_lock, K_FOREVER);
			status = pcm_transfer_next(&transfer, &ring, chunk_samples, samples, &offset, &length);
			k_mutex_unlock(&history_lock);
			if (status != PCM_OK) {
				break;
			}
			std::snprintf(header, sizeof(header), "PCM DATA %u %u %u\n", id, offset, length);
			write_usb(header);
			for (uint32_t i = 0; i < length; ++i) {
				uint16_t sample = static_cast<uint16_t>(samples[i]);
				uart_poll_out(usb, static_cast<uint8_t>(sample));
				uart_poll_out(usb, static_cast<uint8_t>(sample >> 8));
			}
#ifdef P13_PCM_STREAM
			send_stream_packet();  // A ready feature batch can go between PCM chunks.
#endif
		}
	}
	std::snprintf(header, sizeof(header), "PCM END %u %s\n", id, status_name(status));
	write_usb(header);
}

bool configure_usb()
{
	// CDC poll_out waits for TX space only when driver flow control is enabled.
	uart_config config{};
	if (uart_config_get(usb, &config) != 0) {
		printk("P13 PCM FAIL: USB UART configuration unavailable\n");
		return false;
	}
	config.flow_ctrl = UART_CFG_FLOW_CTRL_RTS_CTS;
	if (uart_configure(usb, &config) != 0) {
		printk("P13 PCM FAIL: USB transmit backpressure unavailable\n");
		return false;
	}
	return true;
}

void usb_commands()
{
	char line[64];
	size_t length = 0;
	bool overflow = false;
	for (;;) {
#ifdef P13_PCM_STREAM
		while (send_stream_packet()) {}
#endif
		unsigned char byte;
		if (uart_poll_in(usb, &byte) != 0) {
			k_msleep(1);
		} else if (byte == '\n') {
			line[length] = '\0';
			if (overflow) {
				write_usb("PCM END 0 INVALID\n");
			} else {
				serve_request(line);
			}
			length = 0;
			overflow = false;
		} else if (length < sizeof(line) - 1) {
			line[length++] = static_cast<char>(byte);
		} else {
			overflow = true;
		}
	}
}

#ifdef P13_PCM_STREAM
void usb_stream(void *, void *, void *)
{
	write_usb("PCM STREAM\n");
	usb_commands();
}
#endif
} // namespace

void pcm_replay_serve_usb()
{
	if (configure_usb()) {
		char line[64];
		std::snprintf(line, sizeof(line), "PCM READY %u %u\n", pcm_replay_captured(), capacity);
		write_usb(line);
		usb_commands();
	}
}

#ifdef P13_PCM_STREAM
bool pcm_replay_start_stream()
{
	if (!configure_usb()) {
		return false;
	}
	// The USB worker must preempt inference to service requests during a CNN call.
	k_thread_priority_set(k_current_get(), K_PRIO_PREEMPT(2));
	k_thread_create(&usb_thread, usb_stack, K_THREAD_STACK_SIZEOF(usb_stack),
			usb_stream, nullptr, nullptr, nullptr, K_PRIO_PREEMPT(1), 0, K_NO_WAIT);
	return true;
}

bool pcm_replay_send_features(uint32_t first_sample, uint32_t captured, uint32_t ready_ms,
			      const int8_t *features)
{
	StreamPacket packet{};
	packet.first_sample = first_sample;
	packet.captured = captured;
	packet.ready_ms = ready_ms;
	std::memcpy(packet.features, features, sizeof(packet.features));
	return k_msgq_put(&stream_queue, &packet, K_NO_WAIT) == 0;
}

void pcm_replay_end_stream(bool pass)
{
	StreamPacket packet{};
	packet.result = pass ? 1 : -1;
	k_msgq_put(&stream_queue, &packet, K_MSEC(500));
}
#endif
#endif
