#include "pcm_fixture.h"
#include <cstdio>
#include <cstring>
#include <zephyr/drivers/flash.h>
#include <zephyr/drivers/uart.h>
#include <zephyr/kernel.h>
#include <zephyr/sys/reboot.h>

int p13_probe_main();
#ifdef P13_BLE
extern bool p13_wireless;
bool p13_ble_ready();
#endif
namespace {
constexpr size_t page = 4096;
constexpr size_t reserved = (sizeof(BatchFixture) + page - 1) / page * page;
// The linker owns these entire pages inside the application image.
alignas(page) const uint8_t slot[reserved] __attribute__((section(".rodata.p13_batch_slot"),used)) = {0xff};
const device *const usb = DEVICE_DT_GET(DT_CHOSEN(zephyr_console));
const device *const flash = DEVICE_DT_GET(DT_CHOSEN(zephyr_flash_controller));
constexpr uintptr_t flash_base = DT_REG_ADDR(DT_CHOSEN(zephyr_flash));
uint8_t buffer[512];

bool read_exact(uint8_t *out, size_t count) {
    auto deadline = k_uptime_get() + 5000;
    while (count) {
        if (!uart_poll_in(usb, out)) { ++out; --count; }
        else if (k_uptime_get() >= deadline) return false;
        else k_sleep(K_MSEC(1));
    }
    return true;
}

// IEEE CRC-32 over the upload, before timing begins (same polynomial as zlib).
uint32_t fixture_crc() {
    const uint8_t *data = reinterpret_cast<const uint8_t*>(batch_fixture());
    uint32_t crc = UINT32_MAX;
    for (size_t i = 0; i < sizeof(BatchFixture); ++i) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320u : 0);
        }
    }
    return ~crc;
}

bool receive_fixture() {
    char line[80] = {};
    size_t n = 0;
    do {
        if (n == sizeof(line)-1 || !read_exact(reinterpret_cast<uint8_t*>(&line[n]), 1)) return false;
    } while (line[n++] != '\n');
    unsigned long length, crc;
    char extra;
    const char *command = line;
#ifdef P13_BLE
    p13_wireless = strncmp(line, "BLE ", 4) == 0;
    if (p13_wireless) command += 4;
#endif
    if (sscanf(command, "LOAD %lu %lx %c", &length, &crc, &extra) != 2 || length != sizeof(BatchFixture)) return false;
    const off_t offset = reinterpret_cast<uintptr_t>(slot) - flash_base;
    if (offset % page || !device_is_ready(flash)) return false;
    if (fixture_crc() != crc) {
        if (flash_erase(flash, offset, reserved)) return false;
        for (size_t i=0; i<length; i+=sizeof(buffer)) {
            size_t size = MIN(sizeof(buffer), length-i);
            printk("SEND %u\n", unsigned(i));
            if (!read_exact(buffer, size) || flash_write(flash, offset+i, buffer, size)) return false;
        }
        if (fixture_crc() != crc) return false;
    }
    printk("LOADED\n");
    return true;
}
}
const BatchFixture *batch_fixture() {
    // Read memory-mapped flash after programming, including on a second run.
    uintptr_t addr = reinterpret_cast<uintptr_t>(slot);
    asm volatile("" : "+r"(addr));
    return reinterpret_cast<const BatchFixture*>(addr);
}
int main() {
    uint32_t dtr = 0;
    while (!dtr) { uart_line_ctrl_get(usb, UART_LINE_CTRL_DTR, &dtr); k_msleep(20); }
    printk("P13 BATCH 1 %u\n", unsigned(sizeof(BatchFixture)));
    bool ready = receive_fixture();
#ifdef P13_BLE
    if (ready) ready = p13_ble_ready();
#endif
    if (ready) p13_probe_main();
    else printk("BATCH ERROR\n");
    // Keep serving in-flight PCM requests until the host finishes and drops DTR.
    do { k_msleep(20); uart_line_ctrl_get(usb, UART_LINE_CTRL_DTR, &dtr); } while (dtr);
    sys_reboot(SYS_REBOOT_COLD);
    return 0;
}
