// Route the frozen packet encoder's UART operations to the selected transport.
// The loader, reset control and Zephyr console continue to use USB.
#include <zephyr/drivers/uart.h>
#include <zephyr/kernel.h>

bool p13_wireless;
static const device *const nus = DEVICE_DT_GET(DT_NODELABEL(p13_nus));
bool p13_ble_ready()
{
    if (!p13_wireless) return true;
    int64_t until = k_uptime_get() + 30000;
    while (k_uptime_get() < until) {
        unsigned char byte;
        if (uart_poll_in(nus, &byte) == 0 && byte == 'G') {
            for (const char *s = "P13 TFLM model=ds_w0125_window2_block5 kernels=cmsis-nn\n"; *s; ++s)
                uart_poll_out(nus, *s);
            return true;
        }
        k_msleep(1);
    }
    return false;
}

static const device *link_device(const device *usb) { return p13_wireless ? nus : usb; }
static int link_config_get(const device *usb, uart_config *cfg)
{
    return p13_wireless ? 0 : uart_config_get(usb, cfg);
}
static int link_configure(const device *usb, const uart_config *cfg)
{
    return p13_wireless ? 0 : uart_configure(usb, cfg);
}
#define uart_poll_out(dev, value) uart_poll_out(link_device(dev), value)
#define uart_poll_in(dev, value) uart_poll_in(link_device(dev), value)
#define uart_config_get link_config_get
#define uart_configure link_configure
#include "../tflm_probe/src/pcm_replay.cpp"
